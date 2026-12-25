"""Talking to Gemini and OpenRouter. Every call returns (answer, usage)."""
from __future__ import annotations

import json
import re
import time
from typing import Any

import pandas as pd
import requests

from .config import DEFAULT_LAYA_MODEL, GEMINI_API_KEY_ENV, LAYA_MODELS, require_api_key
from .schemas import usage_dict

PROVIDER_GEMINI = "Gemini"
PROVIDER_OPENROUTER = "OpenRouter"
PROVIDER_LAYA = "Fine-Tuned Laya (Local / Free)"
PROVIDERS = [PROVIDER_GEMINI, PROVIDER_OPENROUTER]
JUDGE_PROVIDERS = [PROVIDER_LAYA, PROVIDER_GEMINI, PROVIDER_OPENROUTER]

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"

GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]
POPULAR_OPENROUTER_MODELS = [
    "google/gemini-2.5-flash",
    "google/gemini-2.5-pro",
    "google/gemini-3.1-flash-lite",
    "google/gemini-3.5-flash",
    "google/gemini-2.0-flash-exp:free",
    "deepseek/deepseek-chat",
    "deepseek/deepseek-r1",
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
    "openai/o3-mini",
    "anthropic/claude-3.5-sonnet",
    "anthropic/claude-3.5-haiku",
    "anthropic/claude-3.7-sonnet",
    "qwen/qwen-2.5-72b-instruct",
    "qwen/qwen-2.5-32b-instruct",
    "meta-llama/llama-3.3-70b-instruct",
    "meta-llama/llama-3.3-70b-instruct:free",
    "typesafe/jev-1.13",
    "~typesafe/jev-latest",
]

_CACHED_OPENROUTER_MODELS: list[str] = []


def get_openrouter_models() -> list[str]:
    global _CACHED_OPENROUTER_MODELS
    if _CACHED_OPENROUTER_MODELS:
        return _CACHED_OPENROUTER_MODELS
    try:
        resp = requests.get("https://openrouter.ai/api/v1/models", timeout=3.5)
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            all_ids = [m["id"] for m in data if "id" in m]
            seen = set()
            ordered = []
            for m in POPULAR_OPENROUTER_MODELS:
                if m not in seen:
                    seen.add(m)
                    ordered.append(m)
            for m in sorted(all_ids):
                if m not in seen:
                    seen.add(m)
                    ordered.append(m)
            _CACHED_OPENROUTER_MODELS = ordered
            return _CACHED_OPENROUTER_MODELS
    except Exception:
        pass
    _CACHED_OPENROUTER_MODELS = list(POPULAR_OPENROUTER_MODELS)
    return _CACHED_OPENROUTER_MODELS


def models_for(provider: str) -> list[str]:
    if provider == PROVIDER_LAYA:
        return list(LAYA_MODELS)
    if provider == PROVIDER_GEMINI:
        return list(GEMINI_MODELS)
    return get_openrouter_models()


def default_model_for(provider: str) -> str:
    if provider == PROVIDER_LAYA:
        return DEFAULT_LAYA_MODEL
    if provider == PROVIDER_GEMINI:
        return GEMINI_MODELS[0]
    return "google/gemini-2.5-flash"


def is_jev_model(model: str) -> bool:
    m = (model or "").lower()
    return "jev" in m and ("typesafe" in m or m.startswith("~"))


def format_fatwas(candidates: pd.DataFrame, max_chars: int = 1500) -> str:
    """The fatwas as numbered text for a prompt."""
    blocks = []
    for i, row in enumerate(candidates.itertuples(index=False), 1):
        blocks.append(
            f"[{i}] Scholar: {row.source}\n"
            f"Title: {row.title}\n"
            f"Question: {str(row.question)[:400]}\n"
            f"Answer: {str(row.answer)[:max_chars]}\n"
        )
    return "\n".join(blocks)


# --- Gemini ---

_gemini_client: tuple[str, Any] | None = None  # (api key, client)


def gemini_client() -> Any:
    global _gemini_client
    key = require_api_key(GEMINI_API_KEY_ENV)
    cached = _gemini_client
    if cached is None or cached[0] != key:
        from google import genai
        cached = _gemini_client = (key, genai.Client(api_key=key))
    return cached[1]


def gemini_generate(model: str, prompt: str, schema: type | None = None, attempts: int = 3) -> tuple[str, dict[str, Any]]:
    """The model's text (JSON when a pydantic `schema` is given). A failed call is tried again after a pause."""
    client = gemini_client()
    kwargs: dict[str, Any] = {"model": model, "contents": prompt}
    if schema is not None:
        kwargs["config"] = {"response_mime_type": "application/json", "response_schema": schema.model_json_schema()}
    for attempt in range(1, attempts + 1):
        try:
            response = client.models.generate_content(**kwargs)
            break
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(1.5 * attempt)
    um = getattr(response, "usage_metadata", None)
    return response.text, usage_dict(
        getattr(um, "prompt_token_count", 0), getattr(um, "candidates_token_count", 0), getattr(um, "total_token_count", None)
    )


# --- OpenRouter ---


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def extract_json(text: str) -> Any:
    """The JSON object or list in a model's reply, with or without a code fence or words around it."""
    text = (text or "").strip()
    match = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", text, re.DOTALL)
    if match:
        text = match.group(1).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    for opening, closing in ("{}", "[]"):
        start, end = text.find(opening), text.rfind(closing)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except ValueError:
                continue
    raise ValueError(f"No JSON object found in response: {text[:200]}")


class OpenRouterError(RuntimeError):
    def __init__(self, status: int, text: str):
        super().__init__(f"OpenRouter HTTP {status}: {text[:500]}")
        # Asking again cannot fix a bad key, missing credit or a bad request; a timeout, rate limit or server error may pass.
        self.can_retry = status in (408, 429) or status >= 500


def openrouter_chat(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    expect_json: bool = True,
    timeout: int = 150,
) -> tuple[Any, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if expect_json:
        payload["response_format"] = {"type": "json_object"}

    last_err = None
    for attempt in range(2):
        try:
            resp = requests.post(OPENROUTER_CHAT_URL, headers=_headers(api_key), json=payload, timeout=timeout)
            if resp.status_code in (400, 404, 415, 422) and expect_json:
                # Some models on OpenRouter do not support response_format; retry without it and extract JSON from output
                payload_no_rf = dict(payload)
                del payload_no_rf["response_format"]
                resp = requests.post(OPENROUTER_CHAT_URL, headers=_headers(api_key), json=payload_no_rf, timeout=timeout)

            if resp.status_code >= 400:
                raise OpenRouterError(resp.status_code, resp.text)

            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            u = data.get("usage", {}) or {}
            usage = usage_dict(u.get("prompt_tokens"), u.get("completion_tokens"), u.get("total_tokens"), u.get("cost"))
            if expect_json:
                return extract_json(content), usage
            return (content or "").strip(), usage
        except Exception as e:
            last_err = e
            if isinstance(e, OpenRouterError) and not e.can_retry:
                raise
            if attempt == 0:
                time.sleep(1.5)
    raise last_err


def call_jev(api_key: str, model: str, state: dict[str, Any], questions: dict[str, Any], timeout: int = 150):
    payload = {"model": model, "state": state, "questions": questions}
    resp = requests.post(OPENROUTER_DECISIONS_URL, headers=_headers(api_key), json=payload, timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"JEV HTTP {resp.status_code}: {resp.text[:500]}")
    data = resp.json()
    u = data.get("usage", {}) or {}
    usage = usage_dict(u.get("input_tokens"), u.get("output_tokens"), None, u.get("cost"))
    return data.get("answers", {}) or {}, usage

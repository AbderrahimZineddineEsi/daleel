"""Optional: turn a question in any language or dialect into a clear Arabic search query."""
from __future__ import annotations

from typing import Any

from ..config import OPENROUTER_API_KEY_ENV, require_api_key
from ..llm import PROVIDER_GEMINI, gemini_generate, openrouter_chat
from ..schemas import QueryRewrite

REWRITE_SYSTEM = (
    "You preprocess a user's question for an Arabic Islamic-fatwa retrieval system. "
    "Detect the input language; if it is not Arabic, translate the intent into natural Modern "
    "Standard Arabic; if it is Arabic, reformulate it into a clear, concise search query while "
    "preserving the exact intent. Do NOT answer the question and do NOT introduce facts, names, "
    "rulings, or constraints that were not present. Respond with a single JSON object using keys "
    '"language", "improved_query", and "changed" (a boolean).'
)


def rewrite_query(provider: str, model: str, query: str) -> tuple[QueryRewrite, dict[str, Any]]:
    prompt = f'User question: "{query}"\nRespond ONLY with the JSON object.'
    if provider == PROVIDER_GEMINI:
        text, usage = gemini_generate(model, f"{REWRITE_SYSTEM}\n\n{prompt}", QueryRewrite)
        return QueryRewrite.model_validate_json(text), usage

    data, usage = openrouter_chat(require_api_key(OPENROUTER_API_KEY_ENV), model, REWRITE_SYSTEM, prompt)
    if not isinstance(data, dict):
        return QueryRewrite(language="Arabic", improved_query=query, changed=False), usage
    improved = data.get("improved_query") or data.get("improvedQuery") or data.get("query") or query
    return QueryRewrite(
        language=str(data.get("language") or "Arabic"), improved_query=str(improved), changed=bool(data.get("changed", True))
    ), usage

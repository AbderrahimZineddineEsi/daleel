"""Does each fatwa answer the question? Laya decides locally; Gemini, OpenRouter models and JEV are alternatives."""
from __future__ import annotations

from typing import Any

import pandas as pd

from ..config import DEFAULT_LAYA_MODEL, DEFAULT_LAYA_THRESHOLD, OPENROUTER_API_KEY_ENV, require_api_key
from ..llm import PROVIDER_GEMINI, PROVIDER_LAYA, call_jev, gemini_generate, is_jev_model, openrouter_chat
from ..schemas import FatwaJudgement, JudgeResponse, normalize_verdict, usage_dict

Judgements = dict[int, FatwaJudgement]  # by fatwa_id


def judge_candidates(
    provider: str, model: str, user_query: str, candidates: pd.DataFrame, max_chars: int,
    laya_threshold: float = DEFAULT_LAYA_THRESHOLD, device: str = "cpu",
) -> tuple[Judgements, dict[str, Any]]:
    """One judgement per candidate. A fatwa the judge could not rate gets the verdict "unknown"."""
    if provider == PROVIDER_LAYA:
        return _judge_laya(model, user_query, candidates, max_chars, laya_threshold, device)
    if provider == PROVIDER_GEMINI:
        return _judge_gemini(model, user_query, candidates, max_chars)
    if is_jev_model(model):
        return _judge_jev(model, user_query, candidates, max_chars)
    return _judge_openrouter_chat(model, user_query, candidates, max_chars)


# --- Laya (local) ---

LAYA_QUESTION_SCHEMA = {
    "relevance": {
        "type": "choice",
        "instructions": (
            "Determine whether the Islamic fatwa directly and specifically answers the user's question.\n"
            "- 'answers-it': The fatwa directly and specifically answers the question asked.\n"
            "- 'does-not-answer': The fatwa does NOT directly answer the question (touches on a related topic or is unrelated)."
        ),
        "criteria": {
            "answers-it": "The fatwa directly answers the specific question asked.",
            "does-not-answer": "The fatwa does not directly answer the question.",
        },
    }
}

_LAYA_AGENTS: dict[tuple[str, str], Any] = {}


def get_laya_agent(model_id: str = DEFAULT_LAYA_MODEL, device: str = "cpu") -> Any:
    key = (model_id, device)
    if key not in _LAYA_AGENTS:
        try:
            import laya
        except ImportError:
            raise RuntimeError(
                "The 'laya' package is required for local judging. Run 'pip install laya' or select Gemini / OpenRouter."
            )
        print(f"Loading Laya Agent '{model_id}' on device '{device}'...")
        _LAYA_AGENTS[key] = laya.load(model_id, device=device)
        print(f"✓ Laya Agent '{model_id}' ready on {device}.")
    return _LAYA_AGENTS[key]


def _judge_laya(
    model: str,
    user_query: str,
    candidates: pd.DataFrame,
    max_chars: int,
    cutoff: float,
    device: str,
) -> tuple[dict[int, FatwaJudgement], dict[str, Any]]:
    agent = get_laya_agent(model, device=device)
    out: dict[int, FatwaJudgement] = {}
    for row in candidates.itertuples(index=False):
        fid = int(row.fatwa_id)
        state = {
            "user_query": str(user_query or "").strip(),
            "scholar": str(row.source).strip(),
            "fatwa_title": str(row.title).strip(),
            "fatwa_answer": str(row.answer)[:max_chars].strip(),
        }
        try:
            res = agent.predict(state, LAYA_QUESTION_SCHEMA)
            ans = res.get("answers", {}).get("relevance", {})
            raw_choice = str(ans.get("choice", "unknown")).strip()
            probs = ans.get("probabilities", {}) or {}
            conf = ans.get("answer_confidence")
            if conf is None and probs and raw_choice in probs:
                conf = probs[raw_choice]
            elif conf is None:
                conf = ans.get("confidence")

            p_ans = (
                float(probs["answers-it"])
                if "answers-it" in probs
                else (
                    float(conf)
                    if raw_choice == "answers-it" and conf is not None
                    else (1.0 - float(conf) if conf is not None else 0.0)
                )
            )
            if "answers-it" in probs:
                choice = "answers-it" if p_ans >= cutoff else "does-not-answer"
                conf = p_ans if choice == "answers-it" else float(probs.get("does-not-answer", 1.0 - p_ans))
            else:
                choice = raw_choice
            p_ans_pct = f"{p_ans * 100:.1f}%"
            is_direct = choice == "answers-it"
            explanation = (
                f"Laya neural verdict: {'Direct Answer' if is_direct else 'Does Not Answer'} "
                f"(P(answers-it) = {p_ans_pct}, cutoff {cutoff:.2f})"
            )
            out[fid] = FatwaJudgement(
                verdict=choice,
                confidence=conf,
                answer="",
                explanation=explanation,
                probabilities=probs,
            )
        except Exception as e:
            out[fid] = FatwaJudgement(
                verdict="unknown",
                confidence=None,
                answer="",
                explanation=f"Laya error: {e}",
            )

    return out, usage_dict()


# --- Chat models ---

JUDGE_SYSTEM = (
    "You are a strict, objective Islamic fatwa evaluation judge. You are given a user question "
    "and a list of candidate fatwas with their title, question, and full answer. "
    "For EACH candidate decide: does it actually ANSWER the user's question? "
    "Classify each with verdict: 'answers-it' (directly answers), 'related-only' (on topic but does not answer), "
    "or 'unrelated'. Quote or ground a concise Arabic answer from the fatwa text."
)


def judge_prompt(user_query: str, candidates: pd.DataFrame, max_chars: int) -> str:
    lines = [f"User question: {user_query}\n\nCandidate fatwas:"]
    for idx, row in enumerate(candidates.itertuples(index=False)):
        # Only one number per candidate: with the fatwa_id here too, models could answer with either.
        lines.append(f"\n--- Candidate {idx} (Scholar: {row.source}) ---")
        lines.append(f"Title: {str(row.title)[:max_chars]}")
        lines.append(f"Question: {str(row.question)[:max_chars]}")
        lines.append(f"Answer: {str(row.answer)[:max_chars]}")
    lines.append(
        '\nReturn one JSON object: {"judgements": [{"candidate_id": <the candidate number above>, "verdict": ..., '
        '"confidence": "low" | "medium" | "high", "answer": ..., "explanation": ...}]}, with one entry per candidate.'
    )
    return "\n".join(lines)


def judgements_by_fatwa(by_number: dict[int, FatwaJudgement], candidates: pd.DataFrame) -> dict[int, FatwaJudgement]:
    """Turn the candidate numbers of judge_prompt into fatwa ids. A candidate the model left out is "unknown"."""
    left_out = FatwaJudgement(verdict="unknown", explanation="The judge gave no verdict for this fatwa.")
    return {int(fid): by_number.get(idx, left_out) for idx, fid in enumerate(candidates["fatwa_id"])}


def _judge_gemini(model, user_query, candidates, max_chars):
    text, usage = gemini_generate(
        model, f"{JUDGE_SYSTEM}\n\n{judge_prompt(user_query, candidates, max_chars)}", JudgeResponse, attempts=1
    )
    by_number = {
        int(j.candidate_id): FatwaJudgement(
            verdict=normalize_verdict(j.verdict), confidence=j.confidence, answer=j.answer, explanation=j.explanation
        )
        for j in JudgeResponse.model_validate_json(text).judgements
    }
    return judgements_by_fatwa(by_number, candidates), usage


def _judge_openrouter_chat(model, user_query, candidates, max_chars):
    data, usage = openrouter_chat(
        require_api_key(OPENROUTER_API_KEY_ENV), model, JUDGE_SYSTEM, judge_prompt(user_query, candidates, max_chars)
    )
    judgements_list = []
    if isinstance(data, list):
        judgements_list = data
    elif isinstance(data, dict):
        for k in ("judgements", "judgments", "candidates", "results"):
            if k in data and isinstance(data[k], list):
                judgements_list = data[k]
                break
        if not judgements_list and "candidate_id" in data:
            judgements_list = [data]

    by_number: dict[int, FatwaJudgement] = {}
    for j in judgements_list:
        if not isinstance(j, dict):
            continue
        cid = j.get("candidate_id")
        if cid is None:
            continue
        try:
            cid = int(cid)
        except (ValueError, TypeError):
            continue

        verdict = normalize_verdict(j.get("verdict"))
        conf = str(j.get("confidence", "medium")).lower()
        ans = str(j.get("answer", "")).strip()
        exp = str(j.get("explanation", "")).strip()
        by_number[cid] = FatwaJudgement(verdict=verdict, confidence=conf, answer=ans, explanation=exp)

    return judgements_by_fatwa(by_number, candidates), usage


# --- JEV (decision model on OpenRouter) ---

JEV_CRITERIA = {
    "answers-it": "The fatwa directly answers the user's question or gives the requested ruling/information.",
    "does-not-answer": "The fatwa does not directly answer the question.",
}


def _judge_jev(model, user_query, candidates, max_chars):
    state: dict[str, Any] = {"user_query": (user_query or "").strip(), "candidates": {}}
    questions: dict[str, Any] = {}
    ids: list[int] = []
    for idx, row in enumerate(candidates.itertuples(index=False)):
        qid = f"cand_{idx}"
        ids.append(int(row.fatwa_id))
        state["candidates"][qid] = {
            "scholar": str(row.source),
            "title": str(row.title)[:max_chars],
            "question": str(row.question)[:max_chars],
            "answer": str(row.answer)[:max_chars],
        }
        questions[qid] = {
            "type": "choice",
            "instructions": (
                f"Judge candidate `candidates.{qid}`. Decide whether its fatwa answers the "
                f"user's question in `user_query`. Pick exactly one option."
            ),
            "criteria": dict(JEV_CRITERIA),
        }

    answers, usage = call_jev(require_api_key(OPENROUTER_API_KEY_ENV), model, state, questions)
    out: dict[int, FatwaJudgement] = {}
    for idx, fatwa_id in enumerate(ids):
        answer = answers.get(f"cand_{idx}", {}) or {}
        choice = normalize_verdict(answer.get("choice"))
        confidence = answer.get("confidence")
        probabilities = answer.get("probabilities") or {}
        try:
            confidence = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            confidence = None
        probabilities = {
            str(k): float(v) for k, v in probabilities.items() if isinstance(v, (int, float))
        }
        out[fatwa_id] = FatwaJudgement(
            verdict=choice, confidence=confidence, probabilities=probabilities
        )
    return out, usage

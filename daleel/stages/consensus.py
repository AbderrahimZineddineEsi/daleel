"""Optional: do the scholars agree on the answer?"""
from __future__ import annotations

from typing import Any

import pandas as pd

from ..config import OPENROUTER_API_KEY_ENV, require_api_key
from ..llm import PROVIDER_GEMINI, call_jev, format_fatwas, gemini_generate, is_jev_model, openrouter_chat
from ..schemas import (
    CONSENSUS_AGREE, CONSENSUS_DISAGREE, CONSENSUS_PARTIAL, ConsensusClassificationModel, ConsensusVerdict,
    normalize_consensus, scholar_name,
)


def can_compare(fatwas: pd.DataFrame) -> bool:
    """Two fatwas of one scholar are not an agreement between scholars."""
    return len(fatwas) > 0 and fatwas["source"].map(scholar_name).nunique() > 1


def classify_consensus(
    provider: str, model: str, user_query: str, fatwas: pd.DataFrame
) -> tuple[ConsensusVerdict, dict[str, Any]]:
    if provider == PROVIDER_GEMINI:
        return _consensus_gemini(model, user_query, fatwas)
    if is_jev_model(model):
        return _consensus_jev(model, user_query, fatwas)
    return _consensus_openrouter_chat(model, user_query, fatwas)


def _consensus_gemini(model: str, user_query: str, candidates: pd.DataFrame):
    prompt = (
        f"User Question: {user_query}\n\n"
        f"Scholarly Fatwas:\n{format_fatwas(candidates)}\n\n"
        "Task: Compare the rulings and answers given by the scholars to this question. "
        "Classify their degree of consensus into one of three values:\n"
        "- 'agree': All scholars agree on the core ruling.\n"
        "- 'partially-agree': Scholars agree on the main principle but differ in conditions, details, or exceptions.\n"
        "- 'disagree': Scholars hold conflicting rulings (e.g. permissible vs prohibited, obligatory vs recommended).\n"
        "Provide a clear, respectful Arabic explanation of the agreement or divergence."
    )
    text, usage = gemini_generate(model, prompt, ConsensusClassificationModel)
    parsed = ConsensusClassificationModel.model_validate_json(text)
    return ConsensusVerdict(
        consensus=normalize_consensus(parsed.consensus), confidence=parsed.confidence, explanation=parsed.explanation
    ), usage


def _consensus_openrouter_chat(model: str, user_query: str, candidates: pd.DataFrame):
    sys_prompt = (
        "You are an Islamic jurisprudence scholar analysis assistant. "
        "Analyze the retrieved scholarly fatwas and determine their consensus level on the user question. "
        "Return a JSON object with keys:\n"
        "- 'consensus': exactly one of 'agree', 'partially-agree', 'disagree'\n"
        "- 'confidence': float between 0.0 and 1.0\n"
        "- 'explanation': concise Arabic explanation analyzing consensus or divergence."
    )
    user_prompt = f"Question: {user_query}\n\nFatwas:\n{format_fatwas(candidates)}"
    data, usage = openrouter_chat(require_api_key(OPENROUTER_API_KEY_ENV), model, sys_prompt, user_prompt)

    choice = "unknown"
    conf = 1.0
    exp = ""
    if isinstance(data, dict):
        choice = normalize_consensus(data.get("consensus"))

        try:
            conf = float(data.get("confidence", 1.0))
        except (ValueError, TypeError):
            conf = 1.0
        exp = str(data.get("explanation", "")).strip()

    return ConsensusVerdict(
        consensus=choice,
        confidence=conf,
        explanation=exp,
    ), usage


JEV_CONSENSUS_CRITERIA = {
    CONSENSUS_AGREE: "All scholars agree or harmonize on the ruling.",
    CONSENSUS_PARTIAL: "Scholars agree generally but diverge on conditions, details, or specific exceptions.",
    CONSENSUS_DISAGREE: "Scholars hold opposing or conflicting verdicts.",
}


def _consensus_jev(model: str, user_query: str, candidates: pd.DataFrame):
    state = {
        "user_query": (user_query or "").strip(),
        "scholars": list(candidates["source"].unique()),
        "fatwa_answers": [
            {"scholar": str(row.source), "title": str(row.title), "answer": str(row.answer)[:1000]}
            for row in candidates.itertuples(index=False)
        ],
    }
    questions = {
        "scholarly_consensus": {
            "type": "choice",
            "instructions": (
                "Based on the provided scholarly answers, analyze whether the scholars agree on the ruling for the user's question. "
                "Select 'agree' if their conclusions and rulings are identical or compatible. "
                "Select 'partially-agree' if they agree on the general principle but differ in conditions, details, or branches. "
                "Select 'disagree' if they express conflicting rulings (e.g. permissible vs prohibited)."
            ),
            "criteria": dict(JEV_CONSENSUS_CRITERIA),
        }
    }
    answers, usage = call_jev(require_api_key(OPENROUTER_API_KEY_ENV), model, state, questions)
    ans = answers.get("scholarly_consensus", {}) or {}
    choice = normalize_consensus(ans.get("choice"))
    confidence = ans.get("confidence")
    probabilities = ans.get("probabilities") or {}
    try:
        confidence = float(confidence) if confidence is not None else None
    except (TypeError, ValueError):
        confidence = None

    labels_ar = {
        CONSENSUS_AGREE: "اتفاق بين العلماء في أصل الحكم",
        CONSENSUS_PARTIAL: "اتفاق على أصل المسألة مع تفصيل وتنوع في الفروع أو الشروط",
        CONSENSUS_DISAGREE: "اختلاف في الحكم بين العلماء المذكورين",
    }
    explanation = labels_ar.get(choice, f"تصنيف التوافق بواسطة JEV: {choice}")
    return ConsensusVerdict(
        consensus=choice,
        confidence=confidence,
        explanation=explanation,
        probabilities={str(k): float(v) for k, v in probabilities.items() if isinstance(v, (int, float))},
    ), usage

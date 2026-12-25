"""The data passed between stages, and the only place that decides what a model's verdict means."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from pydantic import BaseModel, Field

# Verdicts for individual fatwas (binary relevance: answers-it or does-not-answer)
VERDICTS = ["answers-it", "does-not-answer"]

# Verdicts for consensus classification
CONSENSUS_AGREE = "agree"
CONSENSUS_PARTIAL = "partially-agree"
CONSENSUS_DISAGREE = "disagree"
CONSENSUS_VERDICTS = [CONSENSUS_AGREE, CONSENSUS_PARTIAL, CONSENSUS_DISAGREE]


def normalize_verdict(said: Any) -> str:
    """One of VERDICTS or "unknown", from whatever a model wrote. Negations are checked first, because "does not
    answer" also contains "answer". The LLM judges may say related-only / unrelated: neither answers the question."""
    text = str(said or "").strip().lower().replace("_", "-").replace("\u2019", "'")
    if text in VERDICTS:
        return text
    if re.search(r"\b(not|no|non|never|cannot|without)\b|n't\b|unanswer|related|irrelevant", text):
        return "does-not-answer"
    return "answers-it" if "answer" in text else "unknown"


def normalize_consensus(said: Any) -> str:
    """One of CONSENSUS_VERDICTS or "unknown". "disagree" contains "agree", so disagreement is checked first."""
    text = str(said or "").strip().lower().replace("_", "-").replace("\u2019", "'")
    if text in CONSENSUS_VERDICTS:
        return text
    if "part" in text and "agree" in text:
        return CONSENSUS_PARTIAL
    negated = re.search(r"\b(not|no|never|without)\b|n't\b", text)
    if re.search(r"disagree|differ|diverge|conflict", text):
        return CONSENSUS_AGREE if negated else CONSENSUS_DISAGREE
    if "agree" in text:
        return CONSENSUS_DISAGREE if negated else CONSENSUS_AGREE
    return "unknown"


def scholar_name(source: Any) -> str:
    """The scholar behind a `source`: "Saleh Al-Fawzan (YouTube)" is the same scholar as "Saleh Al-Fawzan"."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", str(source)).strip()


@dataclass
class FatwaJudgement:
    verdict: str
    confidence: str | float | None = None
    answer: str = ""
    explanation: str = ""
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass
class ConsensusVerdict:
    consensus: str
    confidence: float | None = None
    explanation: str = ""
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass
class Stat:
    label: str
    seconds: float = 0.0
    prompt: int = 0
    completion: int = 0
    total: int = 0
    cost: float = 0.0
    provider: str = ""
    model: str = ""
    note: str = ""


def usage_dict(prompt: Any = 0, completion: Any = 0, total: Any = None, cost: Any = 0.0) -> dict[str, Any]:
    prompt = int(prompt or 0)
    completion = int(completion or 0)
    return {
        "prompt": prompt,
        "completion": completion,
        "total": int(total) if total is not None else prompt + completion,
        "cost": float(cost or 0.0),
    }


# --- What the LLMs are asked to return ---


class QueryRewrite(BaseModel):
    language: str = Field(description="Detected input language, e.g. Arabic, English, French")
    improved_query: str = Field(description="A clear Arabic search query preserving the user's intent")
    changed: bool = Field(description="Whether translation or reformulation materially changed the query")


class FatwaJudgementModel(BaseModel):
    candidate_id: int
    verdict: str = Field(description="Exactly one of: answers-it, related-only, unrelated")
    confidence: str = Field(description="low, medium, or high")
    answer: str = Field(description="A concise Arabic answer grounded strictly in this fatwa")
    explanation: str = Field(description="Brief Arabic explanation of the classification")


class JudgeResponse(BaseModel):
    judgements: list[FatwaJudgementModel]


class ConsensusClassificationModel(BaseModel):
    consensus: str = Field(description="One of: 'agree', 'partially-agree', 'disagree'")
    confidence: float = Field(default=1.0, description="Confidence score between 0.0 and 1.0")
    explanation: str = Field(description="Concise Arabic explanation analyzing consensus or divergence")

"""Thumbs up / down votes, saved as labelled examples for retraining the judge."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

FEEDBACK_FILE_JSONL = "laya_user_feedback.jsonl"
FEEDBACK_FILE_CSV = "laya_user_feedback.csv"
FEEDBACK_FINETUNE_JSONL = "laya_user_annotations_finetune.jsonl"


def get_feedback_count(data_dir: Path | str) -> int:
    fb_path = Path(data_dir) / FEEDBACK_FILE_JSONL
    if not fb_path.exists():
        return 0
    try:
        with open(fb_path, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except Exception:
        return 0


def record_user_feedback(
    data_dir: Path | str,
    search_state: dict[str, Any],
    selected_fid: str | None,
    feedback_type: str,
    user_note: str = "",
) -> bool:
    """Log a thumbs-up/down vote as a labeled example for retraining the judge.

    ``feedback_type`` is the vote: "up" (the fatwa answers the question) or
    "down" (it does not). The legacy codes "TP"/"FN" are accepted as aliases.
    The vote is the ground-truth label; comparing it with the judge's verdict
    gives the outcome (TP / FP / FN / TN) used to measure the judge.
    """
    fb_dir = Path(data_dir)
    fb_dir.mkdir(parents=True, exist_ok=True)

    if not selected_fid or not search_state or not search_state.get("candidates"):
        return False

    try:
        fid = int(selected_fid)
    except (ValueError, TypeError):
        return False

    cand = search_state.get("candidates", {}).get(fid)
    if not cand:
        return False

    vote = {"TP": "up", "FN": "down"}.get(feedback_type, feedback_type)
    if vote not in ("up", "down"):
        return False
    user_label = "answers-it" if vote == "up" else "does-not-answer"
    laya_verdict = cand.get("laya_verdict")
    outcome = None  # unknown when the judge did not score this card
    if laya_verdict in ("answers-it", "does-not-answer"):
        predicted_pos = laya_verdict == "answers-it"
        actual_pos = user_label == "answers-it"
        outcome = {(True, True): "TP", (True, False): "FP", (False, True): "FN", (False, False): "TN"}[
            (predicted_pos, actual_pos)
        ]

    user_query = search_state.get("query", "")
    search_query = search_state.get("search_query", "")

    timestamp = datetime.now(timezone.utc).isoformat()
    entry = {
        "timestamp": timestamp,
        "query": user_query,
        "search_query": search_query,
        "fatwa_id": fid,
        "scholar": cand.get("source", ""),
        "title": cand.get("title", ""),
        "answer_snippet": str(cand.get("answer", ""))[:500],
        "vote": vote,  # "up" / "down" as clicked by the user
        "user_label": user_label,  # ground truth from the vote
        "laya_verdict": laya_verdict,  # judge prediction at the time of the vote
        "outcome": outcome,  # TP / FP / FN / TN of the judge vs the user label
        "laya_prob": cand.get("laya_prob"),
        "reranker_score": cand.get("reranker_score"),
        "user_note": (user_note or "").strip(),
    }

    # 1. JSONL log
    with open(fb_dir / FEEDBACK_FILE_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # 2. CSV log
    csv_path = fb_dir / FEEDBACK_FILE_CSV
    csv_exists = csv_path.exists()
    pd.DataFrame([entry]).to_csv(csv_path, mode="a", header=not csv_exists, index=False, encoding="utf-8")

    # 3. Laya retraining format: the user's label is the target
    target_choice = user_label
    laya_sample = {
        "state": {
            "user_query": user_query,
            "scholar": cand.get("source", ""),
            "fatwa_title": cand.get("title", ""),
            "fatwa_answer": str(cand.get("answer", ""))[:3000],
        },
        "questions": {
            "relevance": {
                "type": "choice",
                "choice": target_choice,
            }
        },
        "metadata": {
            "vote": vote,
            "laya_verdict": laya_verdict,
            "outcome": outcome,
            "user_note": (user_note or "").strip(),
            "timestamp": timestamp,
        }
    }
    with open(fb_dir / FEEDBACK_FINETUNE_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(laya_sample, ensure_ascii=False) + "\n")

    return True

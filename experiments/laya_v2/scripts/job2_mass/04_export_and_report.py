"""Step 4 of Job 2 mass datagen: merge all 10 labeled chunks, verify zero leakage,
export question-grouped Laya fine-tuning splits, prepare a 30-item blind spot-check
packet, and write summary_10k.json + report.md.
"""
from __future__ import annotations

import glob
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = OUT_DIR / "chunks"
SPLITS_DIR = OUT_DIR / "laya_splits"
DALEEL = Path(os.environ.get("DALEEL_ROOT", Path(__file__).resolve().parents[4]))
DATA_DIR = DALEEL / "data"

AR_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
NON_AR = re.compile(r"[^\u0621-\u064A0-9\s]+")


def norm_ar(text: str) -> str:
    s = AR_DIAC.sub("", str(text or ""))
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = NON_AR.sub(" ", s)
    return " ".join(s.split())


def to_laya_row(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "state": {
            "user_query": r["query"],
            "scholar": r["scholar"],
            "fatwa_title": r["title"],
            "fatwa_answer": (r.get("answer_text") or "")[:3000],
        },
        "questions": {
            "relevance": {
                "type": "choice",
                "choice": r["deepseek_verdict"],
            }
        },
        "meta": {
            "id": r["id"],
            "question_id": r["question_id"],
            "fatwa_id": r["fatwa_id"],
            "video_id": r.get("video_id", ""),
            "is_youtube": bool(r.get("is_youtube", False)),
            "reranker_score": r.get("reranker_score"),
            "embedding_score": r.get("embedding_score"),
            "confidence": r.get("deepseek_confidence"),
            "teacher": "deepseek-v4.1-flash-1017/think_on",
        },
    }


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def check_leakage(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    eval_qs = set()
    ev = pd.read_csv(DATA_DIR / "evaluation_candidates_100.csv")
    for q in ev["query"].dropna():
        eval_qs.add(norm_ar(q))

    yt_test_qs = set()
    yt_test_vids = set()
    for p in sorted(glob.glob(str(DATA_DIR / "youtube_fawzan_test_questions*.csv"))):
        df = pd.read_csv(p)
        for q in df["question"].dropna():
            yt_test_qs.add(norm_ar(q))
        if "expected_video_id" in df.columns:
            for v in df["expected_video_id"].dropna():
                yt_test_vids.add(str(v).strip())

    row_qs = {norm_ar(r["query"]) for r in rows}
    row_vids = {str(r.get("video_id", "")).strip() for r in rows if r.get("video_id")}
    return {
        "eval_100_query_overlap": len(row_qs & eval_qs),
        "yt_test_query_overlap": len(row_qs & yt_test_qs),
        "yt_test_video_id_overlap": len(row_vids & yt_test_vids),
    }


def build_balanced_pool(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep all positives + hard negatives (highest reranker_score per scholar) for ~50/50 balance."""
    pos = [r for r in rows if r["deepseek_verdict"] == "answers-it"]
    neg = [r for r in rows if r["deepseek_verdict"] == "does-not-answer"]
    if len(neg) <= len(pos):
        return pos + neg

    # Target ~1.0x negatives matched proportionally to scholar positive counts (or available negatives)
    target_neg = len(pos)
    neg_by_sch: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in neg:
        neg_by_sch[r["scholar"]].append(r)
    for sch in neg_by_sch:
        neg_by_sch[sch].sort(key=lambda x: -(x.get("reranker_score") or 0.0))

    pos_by_sch = Counter(r["scholar"] for r in pos)
    picked_neg: List[Dict[str, Any]] = []
    used_ids: Set[int] = set()

    # First pass: proportional quota per scholar using hardest negatives
    for sch, p_cnt in pos_by_sch.items():
        quota = min(p_cnt, len(neg_by_sch[sch]))
        for r in neg_by_sch[sch][:quota]:
            picked_neg.append(r)
            used_ids.add(r["id"])

    # Fill remainder with globally hardest unused negatives
    if len(picked_neg) < target_neg:
        rest = [r for r in neg if r["id"] not in used_ids]
        rest.sort(key=lambda x: -(x.get("reranker_score") or 0.0))
        picked_neg.extend(rest[: target_neg - len(picked_neg)])

    return pos + picked_neg


def main():
    chunk_summaries = []
    all_rows: List[Dict[str, Any]] = []
    seen_ids: Set[int] = set()

    for cnum in range(1, 11):
        sp = CHUNKS_DIR / f"chunk_{cnum:02d}_summary.json"
        lp = CHUNKS_DIR / f"chunk_{cnum:02d}_labeled.jsonl"
        if sp.exists():
            chunk_summaries.append(json.loads(sp.read_text(encoding="utf-8")))
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["id"] not in seen_ids:
                    seen_ids.add(r["id"])
                    all_rows.append(r)

    all_rows.sort(key=lambda r: r["id"])
    write_jsonl(OUT_DIR / "daleel_deepseek_10k_full.jsonl", all_rows)

    leakage = check_leakage(all_rows)

    # Question-grouped 85/15 split (strictly by question_id!)
    rng = random.Random(20261205)
    qids = sorted({r["question_id"] for r in all_rows})
    # Stratify split by question origin (written vs youtube)
    q_origin = {r["question_id"]: r["question_origin"] for r in all_rows}
    val_qids: Set[str] = set()
    for orig in ("written", "youtube"):
        sub = [q for q in qids if q_origin[q] == orig]
        rng.shuffle(sub)
        n_val = max(1, int(round(len(sub) * 0.15)))
        val_qids.update(sub[:n_val])

    all_train = [r for r in all_rows if r["question_id"] not in val_qids]
    all_val = [r for r in all_rows if r["question_id"] in val_qids]
    assert not ({r["question_id"] for r in all_train} & {r["question_id"] for r in all_val})

    # Balanced splits (built separately inside train and val to keep zero question overlap!)
    bal_train = build_balanced_pool(all_train)
    bal_val = build_balanced_pool(all_val)
    rng.shuffle(bal_train)
    rng.shuffle(bal_val)

    write_jsonl(SPLITS_DIR / "all_train.jsonl", [to_laya_row(r) for r in all_train])
    write_jsonl(SPLITS_DIR / "all_val.jsonl", [to_laya_row(r) for r in all_val])
    write_jsonl(SPLITS_DIR / "balanced_train.jsonl", [to_laya_row(r) for r in bal_train])
    write_jsonl(SPLITS_DIR / "balanced_val.jsonl", [to_laya_row(r) for r in bal_val])

    # Prepare 30-item blind spot-check packet (15 written + 15 YouTube, balanced pos/neg)
    sc_items = []
    for is_yt in (False, True):
        for verd, cnt in (("answers-it", 8), ("does-not-answer", 7)):
            pool = [r for r in all_rows if bool(r["is_youtube"]) == is_yt and r["deepseek_verdict"] == verd]
            rng.shuffle(pool)
            sc_items.extend(pool[:cnt])
    rng.shuffle(sc_items)
    blind_sc = [
        {
            "spot_id": f"S{i:02d}",
            "query": r["query"],
            "scholar": r["scholar"],
            "title": r["title"],
            "answer_text": (r.get("answer_text") or "")[:2400],
        }
        for i, r in enumerate(sc_items, 1)
    ]
    key_sc = {
        f"S{i:02d}": {
            "id": r["id"],
            "is_youtube": r["is_youtube"],
            "scholar": r["scholar"],
            "deepseek_verdict": r["deepseek_verdict"],
            "deepseek_explanation": r["deepseek_explanation"],
        }
        for i, r in enumerate(sc_items, 1)
    }
    (OUT_DIR / "spotcheck_30_blind.json").write_text(json.dumps(blind_sc, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "spotcheck_30_key.json").write_text(json.dumps(key_sc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Aggregate statistics
    pos_n = sum(1 for r in all_rows if r["deepseek_verdict"] == "answers-it")
    neg_n = len(all_rows) - pos_n
    by_sch = {}
    for sch in sorted({r["scholar"] for r in all_rows}):
        sub = [r for r in all_rows if r["scholar"] == sch]
        sp = sum(1 for r in sub if r["deepseek_verdict"] == "answers-it")
        by_sch[sch] = {"total": len(sub), "pos": sp, "neg": len(sub) - sp, "pos_pct": round(100 * sp / max(1, len(sub)), 1)}

    tot_in = sum(cs["telemetry"]["in_total"] for cs in chunk_summaries)
    tot_out = sum(cs["telemetry"]["out_total"] for cs in chunk_summaries)
    tot_cached = sum(cs["telemetry"]["cached_total"] for cs in chunk_summaries)
    tot_wall = round(sum(cs["telemetry"]["wall_s"] for cs in chunk_summaries), 1)
    tot_calls = sum(cs["telemetry"]["calls_saved"] for cs in chunk_summaries)
    tot_rl = sum(cs["telemetry"]["rate_limits"] for cs in chunk_summaries)

    summary = {
        "total_labeled": len(all_rows),
        "unique_questions": len(qids),
        "pos_n": pos_n,
        "neg_n": neg_n,
        "pos_pct": round(100 * pos_n / max(1, len(all_rows)), 1),
        "by_scholar": by_sch,
        "leakage_checks": leakage,
        "splits": {
            "all_train": {"n": len(all_train), "questions": len({r["question_id"] for r in all_train}), "pos": sum(1 for r in all_train if r["deepseek_verdict"] == "answers-it")},
            "all_val": {"n": len(all_val), "questions": len({r["question_id"] for r in all_val}), "pos": sum(1 for r in all_val if r["deepseek_verdict"] == "answers-it")},
            "balanced_train": {"n": len(bal_train), "questions": len({r["question_id"] for r in bal_train}), "pos": sum(1 for r in bal_train if r["deepseek_verdict"] == "answers-it")},
            "balanced_val": {"n": len(bal_val), "questions": len({r["question_id"] for r in bal_val}), "pos": sum(1 for r in bal_val if r["deepseek_verdict"] == "answers-it")},
        },
        "telemetry": {
            "chunks_completed": len(chunk_summaries),
            "total_calls": tot_calls,
            "total_wall_s": tot_wall,
            "total_wall_min": round(tot_wall / 60.0, 1),
            "total_wall_hr": round(tot_wall / 3600.0, 2),
            "in_total": tot_in,
            "out_total": tot_out,
            "cached_total": tot_cached,
            "in_per_item": round(tot_in / max(1, len(all_rows)), 1),
            "out_per_item": round(tot_out / max(1, len(all_rows)), 1),
            "total_429s": tot_rl,
            "items_per_min": round(len(all_rows) / max(tot_wall, 1.0) * 60.0, 2),
            "items_per_hour": int(len(all_rows) / max(tot_wall, 1.0) * 3600.0),
        },
        "chunks": [
            {
                "chunk": cs["chunk"],
                "labeled_n": cs["labeled_n"],
                "pos_pct": cs["pos_pct"],
                "yt_pos_pct": cs["youtube"]["pos_pct"],
                "wall_s": cs["telemetry"]["wall_s"],
                "items_per_min": cs["telemetry"]["items_per_min"],
                "rate_limits": cs["telemetry"]["rate_limits"],
            }
            for cs in chunk_summaries
        ],
    }
    (OUT_DIR / "summary_10k.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

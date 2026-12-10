"""Step 1: Prepare the 7,034 broken (empty-answer) rows from dataset_10k_multi_scholar.csv
with their full answers restored from multi_scholar_clean.csv, grouped into 7 whole-question chunks.
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = OUT_DIR / "chunks"
DALEEL = Path(os.environ.get("DALEEL_ROOT", Path(__file__).resolve().parents[4]))
DATA_DIR = DALEEL / "data"


def main():
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_csv(DATA_DIR / "multi_scholar_clean.csv", usecols=["fatwa_id", "source", "answer"])
    ans_map = dict(zip(zip(corpus["source"].astype(str), corpus["fatwa_id"].astype(str)), corpus["answer"].fillna("").astype(str)))

    g = pd.read_csv(DATA_DIR / "dataset_10k_multi_scholar.csv")
    broken = g[g["answer_text"].isna() | (g["answer_text"].fillna("").str.strip() == "")].copy()

    by_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    dropped_empty = 0
    for r in broken.itertuples(index=False):
        ans = ans_map.get((str(r.scholar), str(r.fatwa_id)), "").strip()
        if not ans:
            dropped_empty += 1
            continue
        qid = str(r.question_id)
        by_q[qid].append({
            "id": int(r.id),
            "question_id": qid,
            "category": str(r.category) if not pd.isna(r.category) else "",
            "query": str(r.question).strip(),
            "scholar": str(r.scholar).strip(),
            "fatwa_id": str(r.fatwa_id),
            "title": str(r.title).strip(),
            "answer_text": ans[:3000],
            "embedding_score": round(float(r.embedding_score), 4) if not pd.isna(r.embedding_score) else 0.0,
            "reranker_score": round(float(r.reranker_score), 4) if not pd.isna(r.reranker_score) else 0.0,
            "rank_in_scholar": int(r.rank_in_scholar) if not pd.isna(r.rank_in_scholar) else 0,
            "dataset_split": str(r.dataset_split),
            "old_gpt_verdict": str(r.gpt_verdict).strip(),
        })

    # Shuffle question order deterministically so every chunk has balanced new_6k + big3 mix
    qids = sorted(by_q.keys())
    random.Random(20261206).shuffle(qids)

    # Partition whole questions into 7 roughly equal chunks (~1,005 rows each)
    n_chunks = 7
    buckets: List[List[Dict[str, Any]]] = [[] for _ in range(n_chunks)]
    for qid in qids:
        # Put each whole question into the currently smallest bucket
        idx = min(range(n_chunks), key=lambda i: len(buckets[i]))
        buckets[idx].extend(by_q[qid])

    total_rows = 0
    for ci, b in enumerate(buckets, 1):
        p = CHUNKS_DIR / f"chunk_{ci:02d}_candidates.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for row in b:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        total_rows += len(b)
        qs_c = len({r["question_id"] for r in b})
        old_pos = sum(1 for r in b if r["old_gpt_verdict"] == "answers-it")
        print(f"  chunk_{ci:02d}: {len(b):4d} rows | {qs_c:3d} qs | old_gpt_pos={old_pos:3d} ({100*old_pos/len(b):.1f}%)")

    meta = {
        "total_rows": total_rows,
        "dropped_truly_empty": dropped_empty,
        "unique_questions": len(qids),
        "n_chunks": n_chunks,
        "chunk_sizes": [len(b) for b in buckets],
        "by_split": dict(Counter(r["dataset_split"] for b in buckets for r in b)),
    }
    (OUT_DIR / "prepare_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {total_rows} rows across {n_chunks} whole-question chunks (dropped {dropped_empty} truly empty).")


if __name__ == "__main__":
    main()

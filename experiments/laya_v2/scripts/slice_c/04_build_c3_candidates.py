"""Step 2 of Slice C3 (Aziz Farhan Al-Anazi YouTube):
Embed 60 unseen questions with Qwen3-0.6B, score against the precomputed Al-Anazi embeddings.pt,
Mizan-rerank top-10 per question (600 pairs), and select 5 candidates per question -> 300 C3 pairs
split into 3 labeling shards (20 Qs = 100 pairs each).

Run under: systemd-run --user --scope -p MemoryMax=6G
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

OUT_DIR = Path(__file__).resolve().parent
ANAZI_DIR = OUT_DIR / "c3_anazi_raw/daleel/extra/2026-12-08_0122_PLc1GC8q6KezH3lMcxGkPTBd8ZocfWFQ5"
DALEEL = Path(os.environ.get("DALEEL_ROOT", Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(DALEEL))
from daleel import config  # noqa: E402
import daleel.retrieval  # noqa: E402,F401  (turns off the compiled mode that fails on older GPUs)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def predict_halving(model, pairs: List[List[str]], batch: int = 8) -> np.ndarray:
    while True:
        try:
            return np.asarray(model.predict(pairs, batch_size=batch, show_progress_bar=False), dtype=np.float32)
        except torch.OutOfMemoryError:
            free_gpu()
            if batch <= 1:
                raise
            batch //= 2
            print(f"[rerank] CUDA OOM -> halving batch_size to {batch}", flush=True)


def main():
    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[slice_c3] device={device}", flush=True)

    questions = [json.loads(l) for l in (OUT_DIR / "questions_c3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[slice_c3] loaded {len(questions)} C3 questions ({Counter(q['style'] for q in questions)})", flush=True)

    df = pd.read_csv(ANAZI_DIR / "clean.csv")
    emb = torch.nn.functional.normalize(
        torch.load(ANAZI_DIR / "embeddings.pt", map_location="cpu", weights_only=True).float(),
        dim=1,
    )
    assert len(df) == len(emb), f"Row mismatch: csv={len(df)} emb={len(emb)}"
    df["vid"] = df["links"].fillna("").astype(str).str.extract(r"v=([\w-]{11})")[0].fillna("")
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["answer"] = df["answer"].fillna("").astype(str).str.strip()
    df["embed_text"] = df["embed_text"].fillna("").astype(str)

    valid_mask = (df["answer"].str.len() >= 80) & (~df.get("title_mismatch", False).fillna(False).astype(bool))
    df = df.loc[valid_mask].reset_index(drop=True)
    emb = emb[torch.as_tensor(valid_mask.to_numpy().copy())]
    print(f"[slice_c3] Al-Anazi pool ready: {len(df)} fatwas", flush=True)

    from sentence_transformers import CrossEncoder, SentenceTransformer

    t0 = time.time()
    embedder = SentenceTransformer(config.EMBEDDER_MODEL_NAME, device=device)
    embedder.max_seq_length = config.EMBEDDER_MAX_SEQ_LENGTH
    qv = embedder.encode(
        [q["question"] for q in questions],
        batch_size=32,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).cpu().float()
    del embedder
    free_gpu()
    print(f"[slice_c3] embedded {len(questions)} questions in {time.time() - t0:.1f}s", flush=True)

    sims = (qv @ emb.T).numpy()  # [Q, 101]

    # Top-10 dense per question -> Mizan rerank all 600 pairs
    pools = []
    all_pairs = []
    pair_meta = []
    for qi, q in enumerate(questions):
        s_row = sims[qi]
        top_idx = np.argsort(-s_row)[:10].tolist()
        pools.append((qi, top_idx))
        for rid in top_idx:
            all_pairs.append([q["question"], df.at[rid, "embed_text"][:1600]])
            pair_meta.append((qi, int(rid)))

    t0 = time.time()
    reranker = CrossEncoder(
        config.RERANKER_MODEL_NAME,
        max_length=1024,
        device=device,
        trust_remote_code=True,
        config_kwargs={"reference_compile": False},
    )
    scores_all = predict_halving(reranker, all_pairs, batch=8)
    del reranker
    free_gpu()
    print(f"[slice_c3] reranked {len(all_pairs)} pairs in {time.time() - t0:.1f}s", flush=True)

    rr_map: Dict[int, List[tuple[float, int]]] = {}
    for (qi, rid), sc in zip(pair_meta, scores_all):
        rr_map.setdefault(qi, []).append((float(sc), rid))
    for qi in rr_map:
        rr_map[qi].sort(key=lambda x: -x[0])

    # Select 5 candidates per question at ranks [1, 2, 3, 5, 8] (indices 0,1,2,4,7) -> 300 pairs (sc_0701..sc_1000)
    candidates: List[Dict[str, Any]] = []
    cid = 701
    for qi, q in enumerate(questions):
        lst = rr_map[qi]
        picks = [lst[idx] + (idx + 1,) for idx in (0, 1, 2, 4, 7) if idx < len(lst)]
        assert len(picks) == 5
        for rr_sc, rid, rank_in_sch in picks:
            candidates.append({
                "id": f"sc_{cid:04d}",
                "bucket": "C3_anazi_yt",
                "question_id": q["question_id"],
                "style": q["style"],
                "query": q["question"],
                "scholar": str(df.at[rid, "source"]),
                "is_youtube": True,
                "fatwa_id": str(df.at[rid, "fatwa_id"]),
                "video_id": str(df.at[rid, "vid"]),
                "title": str(df.at[rid, "title"]),
                "answer_text": str(df.at[rid, "answer"])[: config.DEFAULT_MAX_CANDIDATE_CHARS],
                "embedding_score": round(float(sims[qi, rid]), 4),
                "reranker_score": round(float(rr_sc), 4),
                "rank_in_scholar": rank_in_sch,
            })
            cid += 1

    cand_path = OUT_DIR / "candidates_c3_300.jsonl"
    with cand_path.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Write 3 labeling shards (shard_08..shard_10, 20 Qs = 100 pairs each)
    shards_dir = OUT_DIR / "label_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    by_q: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        by_q.setdefault(c["question_id"], []).append(c)
    q_ids = list(by_q.keys())
    for s_idx in range(0, len(q_ids), 20):
        shard_num = 8 + (s_idx // 20)
        shard_qs = []
        for qid in q_ids[s_idx : s_idx + 20]:
            items = by_q[qid]
            shard_qs.append({
                "question_id": qid,
                "bucket": "C3_anazi_yt",
                "style": items[0]["style"],
                "query": items[0]["query"],
                "candidates": [
                    {
                        "id": it["id"],
                        "scholar": it["scholar"],
                        "title": it["title"],
                        "answer_text": it["answer_text"][:1800],
                    }
                    for it in items
                ],
            })
        (shards_dir / f"shard_{shard_num:02d}.json").write_text(
            json.dumps(shard_qs, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    meta = {
        "total_pairs": len(candidates),
        "unique_questions": len(q_ids),
        "by_style": dict(Counter(c["style"] for c in candidates)),
        "by_scholar": dict(Counter(c["scholar"] for c in candidates)),
        "elapsed_s": round(time.time() - t_all, 1),
    }
    (OUT_DIR / "candidates_c3_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[slice_c3] DONE:", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""Step 2 of Slice C (C1+C2): retrieve & Mizan-rerank 700 candidate pairs
(C1: 80 written Qs x 5 = 400 written pairs; C2: 60 Fawzan YT Qs x 5 = 300 YT pairs).

Run under: systemd-run --user --scope -p MemoryMax=6G
"""
from __future__ import annotations

import gc
import glob
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd
import torch

OUT_DIR = Path(__file__).resolve().parent
DALEEL = Path(os.environ.get("DALEEL_ROOT", Path(__file__).resolve().parents[4]))
TADQEEQ = Path(os.environ.get("TADQEEQ_ROOT", DALEEL.parent / "Wahy-Transcriber"))
DATA_DIR = DALEEL / "data"
sys.path.insert(0, str(DALEEL))
from daleel import config, corpus  # noqa: E402
import daleel.retrieval  # noqa: E402,F401  (turns off the compiled mode that fails on older GPUs)

YT_SOURCE = "Saleh Al-Fawzan (YouTube)"
WRITTEN_SCHOLARS = ("Ibn Baz", "Ibn Uthaymeen", "Al-Lajnah Ad-Daimah", "Saleh Al-Fawzan")
TEST_DUPLICATE_TITLE_SUBSTRS = [
    "هل ينتقض وضوء الأم إذا مست عورة طفلها",
    "ما حكم الاستدلال بحديث «لا تشد الرحال»",
    "هل يشترط في العقيقة ما يشترط في الأضحية",
    "هل يجوز أن تقال البسملة عند الوضوء داخل دورات المياه",
    "هل الأضحية الواحدة تكفي عن أهل البيت الواحد",
]


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_test_video_ids() -> Set[str]:
    vids: Set[str] = set()
    for p in sorted(glob.glob(str(DATA_DIR / "youtube_fawzan_test_questions*.csv"))):
        df = pd.read_csv(p)
        if "expected_video_id" in df.columns:
            for v in df["expected_video_id"].dropna():
                vids.add(str(v).strip())
    return vids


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
    print(f"[slice_c] starting on device={device}", flush=True)

    q_path = OUT_DIR / "questions_c1_c2.jsonl"
    questions = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[slice_c] loaded {len(questions)} questions ({Counter(q['bucket'] for q in questions)})", flush=True)

    # Load corpus + embeddings
    test_vids = load_test_video_ids()
    df = pd.read_csv(
        DATA_DIR / "multi_scholar_clean.csv",
        usecols=["fatwa_id", "source", "title", "answer", "links", "embed_text"],
    )
    emb = torch.nn.functional.normalize(
        torch.load(DATA_DIR / "qwen3_06b_multi_scholar_embeddings.pt", map_location="cpu", weights_only=True).float(),
        dim=1,
    )
    df, emb, extra_scholars = corpus.append_extra_datasets(DATA_DIR, df, emb)
    keep = df["source"].isin([*config.INCLUDED_SCHOLARS, *extra_scholars]).to_numpy()
    df = df.loc[keep].reset_index(drop=True)
    emb = emb[torch.as_tensor(keep)]
    df["vid"] = df["links"].fillna("").astype(str).str.extract(r"v=([\w-]{11})")[0].fillna("")
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["answer"] = df["answer"].fillna("").astype(str).str.strip()
    df["embed_text"] = df["embed_text"].fillna("").astype(str)

    # Exclude all 55 YouTube test videos + known duplicates
    is_test_yt = df["vid"].isin(test_vids)
    for sub in TEST_DUPLICATE_TITLE_SUBSTRS:
        is_test_yt = is_test_yt | ((df["source"] == YT_SOURCE) & df["title"].str.contains(sub, regex=False))
    valid_mask = (~is_test_yt) & (df["answer"].str.len() >= 40)
    df = df.loc[valid_mask].reset_index(drop=True)
    emb = emb[torch.as_tensor(valid_mask.to_numpy())]
    scholar_idx = {s: df.index[df["source"] == s].to_numpy() for s in df["source"].unique()}
    print(f"[slice_c] corpus ready: {len(df):,} fatwas", flush=True)

    # Embed questions with Qwen3-0.6B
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
    print(f"[slice_c] embedded {len(questions)} questions in {time.time() - t0:.1f}s", flush=True)

    sims = (qv @ emb.T).numpy()

    pools: List[Dict[str, Any]] = []
    for qi, q in enumerate(questions):
        s_row = sims[qi]
        by_scholar: Dict[str, List[int]] = {}
        if q["bucket"] == "C1_written":
            spec = [(s, 3) for s in WRITTEN_SCHOLARS]
        else:
            spec = [(YT_SOURCE, 10)]
        for sch, k in spec:
            idxs = scholar_idx[sch]
            sub_s = s_row[idxs]
            kk = min(k, len(idxs))
            top_sub = np.argpartition(-sub_s, kk - 1)[:kk]
            top_sub = top_sub[np.argsort(-sub_s[top_sub])]
            by_scholar[sch] = [int(idxs[j]) for j in top_sub]
        pools.append({"qi": qi, "q": q, "by_scholar": by_scholar})

    # Rerank with Mizan
    t0 = time.time()
    reranker = CrossEncoder(
        config.RERANKER_MODEL_NAME,
        max_length=1024,
        device=device,
        trust_remote_code=True,
        config_kwargs={"reference_compile": False},
    )
    all_pairs: List[List[str]] = []
    pair_meta: List[tuple[int, str, int]] = []
    for p in pools:
        qtxt = p["q"]["question"]
        for sch, rids in p["by_scholar"].items():
            for rid in rids:
                all_pairs.append([qtxt, df.at[rid, "embed_text"][:1600]])
                pair_meta.append((p["qi"], sch, rid))

    print(f"[slice_c] reranking {len(all_pairs):,} pairs with {config.RERANKER_MODEL_NAME}...", flush=True)
    scores_all = predict_halving(reranker, all_pairs, batch=8)
    del reranker
    free_gpu()
    print(f"[slice_c] reranked in {time.time() - t0:.1f}s", flush=True)

    rr_map: Dict[tuple[int, str], List[tuple[float, int]]] = {}
    for (qi, sch, rid), sc in zip(pair_meta, scores_all):
        rr_map.setdefault((qi, sch), []).append((float(sc), rid))
    for k in rr_map:
        rr_map[k].sort(key=lambda x: -x[0])

    # Select exactly 5 candidates per question -> 400 C1 + 300 C2 = 700 pairs
    candidates: List[Dict[str, Any]] = []
    cid = 1
    for qi, q in enumerate(questions):
        picks: List[tuple[str, float, int, int]] = []
        used_fids: Set[str] = set()
        if q["bucket"] == "C1_written":
            for sch in WRITTEN_SCHOLARS:
                lst = rr_map[(qi, sch)]
                sc, rid = lst[0]
                picks.append((sch, sc, rid, 1))
                used_fids.add(f"{sch}::{df.at[rid, 'fatwa_id']}")
            # 5th candidate: hard negative (rank 3 of seed_scholar, fallback rank 2 or Ibn Baz)
            seed_sch = q["seed_scholar"]
            extra = None
            for cand_sch in (seed_sch, "Ibn Baz", "Ibn Uthaymeen"):
                lst = rr_map[(qi, cand_sch)]
                for r_idx in (2, 1):
                    if r_idx < len(lst):
                        sc, rid = lst[r_idx]
                        fk = f"{cand_sch}::{df.at[rid, 'fatwa_id']}"
                        if fk not in used_fids:
                            extra = (cand_sch, sc, rid, r_idx + 1)
                            used_fids.add(fk)
                            break
                if extra:
                    break
            assert extra is not None
            picks.append(extra)
        else:
            lst = rr_map[(qi, YT_SOURCE)]
            for idx in (0, 1, 2, 4, 7):
                if idx < len(lst):
                    sc, rid = lst[idx]
                    fk = f"{YT_SOURCE}::{df.at[rid, 'fatwa_id']}"
                    if fk not in used_fids:
                        picks.append((YT_SOURCE, sc, rid, idx + 1))
                        used_fids.add(fk)

        assert len(picks) == 5, f"Expected 5 picks for {q['question_id']}, got {len(picks)}"
        for sch, rr_sc, rid, rank_in_sch in picks:
            candidates.append({
                "id": f"sc_{cid:04d}",
                "bucket": q["bucket"],
                "question_id": q["question_id"],
                "query": q["question"],
                "scholar": sch,
                "is_youtube": sch == YT_SOURCE,
                "fatwa_id": str(df.at[rid, "fatwa_id"]),
                "video_id": str(df.at[rid, "vid"]),
                "title": str(df.at[rid, "title"]),
                "answer_text": str(df.at[rid, "answer"])[: config.DEFAULT_MAX_CANDIDATE_CHARS],
                "embedding_score": round(float(sims[qi, rid]), 4),
                "reranker_score": round(float(rr_sc), 4),
                "rank_in_scholar": rank_in_sch,
            })
            cid += 1

    cand_path = OUT_DIR / "candidates_c1_c2_700.jsonl"
    with cand_path.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Also write 7 labeling shards (20 questions = 100 pairs per shard, grouped strictly by question!)
    shards_dir = OUT_DIR / "label_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    by_q: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        by_q.setdefault(c["question_id"], []).append(c)
    q_ids = list(by_q.keys())
    for s_idx in range(0, len(q_ids), 20):
        shard_num = s_idx // 20 + 1
        shard_qs = []
        for qid in q_ids[s_idx : s_idx + 20]:
            items = by_q[qid]
            shard_qs.append({
                "question_id": qid,
                "bucket": items[0]["bucket"],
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
        "by_bucket": dict(Counter(c["bucket"] for c in candidates)),
        "by_scholar": dict(Counter(c["scholar"] for c in candidates)),
        "shards": (len(q_ids) + 19) // 20,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    (OUT_DIR / "candidates_c1_c2_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[slice_c] DONE:", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

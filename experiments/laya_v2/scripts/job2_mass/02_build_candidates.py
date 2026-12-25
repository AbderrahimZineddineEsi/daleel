"""Step 2 of Job 2 mass datagen: retrieve and Mizan-rerank 10,000 (question, fatwa)
candidate pairs across written scholars + YouTube Fawzan fatwas, with hard negatives
and zero test-set leakage.

Run under: systemd-run --user --scope -p MemoryMax=6G
"""
from __future__ import annotations

import gc
import glob
import json
import os
import random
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
DATA_DIR = DALEEL / "data"
sys.path.insert(0, str(DALEEL))
from daleel import config, corpus  # noqa: E402
import daleel.retrieval  # noqa: E402,F401  (turns off the compiled mode that fails on older GPUs)

YT_SOURCE = "Saleh Al-Fawzan (YouTube)"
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


def load_excluded_video_ids() -> Set[str]:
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
    print(f"[build] starting on device={device}", flush=True)

    # 1. Load questions
    q_path = OUT_DIR / "questions_1700.jsonl"
    questions = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[build] loaded {len(questions)} questions ({Counter(q['origin'] for q in questions)})", flush=True)

    # 2. Load corpus + precomputed embeddings (written + extra YouTube)
    excl_vids = load_excluded_video_ids()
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

    # Exclude all 55 YouTube test videos + known duplicates from the candidate pool
    is_test_yt = df["vid"].isin(excl_vids)
    for sub in TEST_DUPLICATE_TITLE_SUBSTRS:
        is_test_yt = is_test_yt | ((df["source"] == YT_SOURCE) & df["title"].str.contains(sub, regex=False))
    valid_mask = (~is_test_yt) & (df["answer"].str.len() >= 40)
    df = df.loc[valid_mask].reset_index(drop=True)
    emb = emb[torch.as_tensor(valid_mask.to_numpy())]
    print(f"[build] corpus ready: {len(df):,} fatwas ({df['source'].value_counts().to_dict()})", flush=True)

    scholar_idx = {s: df.index[df["source"] == s].to_numpy() for s in df["source"].unique()}

    # 3. Stage 1: Dense embed questions (GPU -> unload)
    from sentence_transformers import CrossEncoder, SentenceTransformer

    t0 = time.time()
    embedder = SentenceTransformer(config.EMBEDDER_MODEL_NAME, device=device)
    embedder.max_seq_length = config.EMBEDDER_MAX_SEQ_LENGTH
    q_texts = [q["question"] for q in questions]
    qv = embedder.encode(q_texts, batch_size=32, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False).cpu().float()
    del embedder
    free_gpu()
    print(f"[build] embedded {len(questions)} questions in {time.time() - t0:.1f}s", flush=True)

    sims = (qv @ emb.T).numpy()  # [Q, N]

    # Build per-question candidate pools (11 per question -> 18,700 pairs to rerank)
    pools: List[Dict[str, Any]] = []
    for qi, q in enumerate(questions):
        s_row = sims[qi]
        if q["origin"] == "youtube":
            spec = [
                (YT_SOURCE, 5),
                ("Ibn Baz", 2),
                ("Ibn Uthaymeen", 2),
                ("Al-Lajnah Ad-Daimah", 2),
            ]
        else:
            spec = [
                ("Ibn Baz", 3),
                ("Ibn Uthaymeen", 2),
                ("Al-Lajnah Ad-Daimah", 2),
                ("Saleh Al-Fawzan", 2),
                (YT_SOURCE, 2),
            ]
        by_scholar: Dict[str, List[int]] = {}
        for sch, k in spec:
            idxs = scholar_idx.get(sch)
            if idxs is None or len(idxs) == 0:
                continue
            sub_s = s_row[idxs]
            kk = min(k, len(idxs))
            top_sub = np.argpartition(-sub_s, kk - 1)[:kk]
            top_sub = top_sub[np.argsort(-sub_s[top_sub])]
            by_scholar[sch] = [int(idxs[j]) for j in top_sub]
        pools.append({"qi": qi, "q": q, "by_scholar": by_scholar})

    # 4. Stage 2: Mizan rerank all pooled pairs in large clean chunks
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
        for sch, row_ids in p["by_scholar"].items():
            for rid in row_ids:
                all_pairs.append([qtxt, df.at[rid, "embed_text"][:1600]])
                pair_meta.append((p["qi"], sch, rid))

    print(f"[build] reranking {len(all_pairs):,} candidate pairs with {config.RERANKER_MODEL_NAME}...", flush=True)
    scores_all = np.empty(len(all_pairs), dtype=np.float32)
    step = 2048
    for s_i in range(0, len(all_pairs), step):
        e_i = min(len(all_pairs), s_i + step)
        scores_all[s_i:e_i] = predict_halving(reranker, all_pairs[s_i:e_i], batch=8)
        if (s_i // step) % 2 == 0 or e_i == len(all_pairs):
            print(f"[build] reranked {e_i:,}/{len(all_pairs):,} in {time.time() - t0:.1f}s", flush=True)
    del reranker
    free_gpu()

    # Map rerank scores back
    rr_map: Dict[tuple[int, str], List[tuple[float, int]]] = {}
    for (qi, sch, rid), sc in zip(pair_meta, scores_all):
        rr_map.setdefault((qi, sch), []).append((float(sc), rid))
    for k in rr_map:
        rr_map[k].sort(key=lambda x: -x[0])

    # 5. Select 6 candidates per question -> ~10,200 -> trim cleanly by whole questions to exact 10,000
    rng = random.Random(20261205)
    # Shuffle question order so every chunk of 1,000 has balanced written + YouTube mix
    q_order = list(range(len(questions)))
    rng.shuffle(q_order)

    candidates: List[Dict[str, Any]] = []
    seen_pairs: Set[tuple[str, str]] = set()
    cid = 1

    for qi in q_order:
        if len(candidates) >= 10000:
            break
        q = questions[qi]
        q_cands: List[tuple[str, float, int, int]] = []
        if q["origin"] == "youtube":
            # Take YouTube rank 1, rank 2, and rank 4 (or last) as hard negative, plus top-1 of Big 3 written
            yt_list = rr_map.get((qi, YT_SOURCE), [])
            for pick_i in (0, 1, min(3, len(yt_list) - 1)):
                if 0 <= pick_i < len(yt_list):
                    sc, rid = yt_list[pick_i]
                    q_cands.append((YT_SOURCE, sc, rid, pick_i + 1))
            for sch in ("Ibn Baz", "Ibn Uthaymeen", "Al-Lajnah Ad-Daimah"):
                lst = rr_map.get((qi, sch), [])
                if lst:
                    q_cands.append((sch, lst[0][0], lst[0][1], 1))
        else:
            # Written question: top-1 + rank-2/3 of Ibn Baz, plus top-1 of Uthaymeen, Lajnah, Fawzan, and YouTube
            ib_list = rr_map.get((qi, "Ibn Baz"), [])
            if len(ib_list) >= 1:
                q_cands.append(("Ibn Baz", ib_list[0][0], ib_list[0][1], 1))
            if len(ib_list) >= 3:
                q_cands.append(("Ibn Baz", ib_list[2][0], ib_list[2][1], 3))
            elif len(ib_list) >= 2:
                q_cands.append(("Ibn Baz", ib_list[1][0], ib_list[1][1], 2))
            for sch in ("Ibn Uthaymeen", "Al-Lajnah Ad-Daimah", "Saleh Al-Fawzan", YT_SOURCE):
                lst = rr_map.get((qi, sch), [])
                if lst:
                    q_cands.append((sch, lst[0][0], lst[0][1], 1))

        # Deduplicate within question & respect exact 10,000 cap
        added_this_q = []
        for sch, rr_sc, rid, rank_in_sch in q_cands:
            fid = f"{sch}::{df.at[rid, 'fatwa_id']}"
            pkey = (q["question_id"], fid)
            if pkey in seen_pairs:
                continue
            seen_pairs.add(pkey)
            added_this_q.append({
                "id": cid,
                "question_id": q["question_id"],
                "question_origin": q["origin"],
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
        # Only add if fits cleanly, or trim last question to hit exact 10,000
        room = 10000 - len(candidates)
        candidates.extend(added_this_q[:room])

    # Save master candidates file + 10 chunks of 1,000
    master_path = OUT_DIR / "candidates_10k.jsonl"
    with master_path.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    chunks_dir = OUT_DIR / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for ch in range(10):
        sub = candidates[ch * 1000 : (ch + 1) * 1000]
        p = chunks_dir / f"chunk_{ch + 1:02d}_candidates.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for c in sub:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    meta = {
        "total_candidates": len(candidates),
        "unique_questions": len({c["question_id"] for c in candidates}),
        "by_scholar": dict(Counter(c["scholar"] for c in candidates)),
        "by_question_origin": dict(Counter(c["question_origin"] for c in candidates)),
        "youtube_pairs": sum(1 for c in candidates if c["is_youtube"]),
        "written_pairs": sum(1 for c in candidates if not c["is_youtube"]),
        "elapsed_s": round(time.time() - t_all, 1),
    }
    (OUT_DIR / "candidates_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[build] DONE:", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

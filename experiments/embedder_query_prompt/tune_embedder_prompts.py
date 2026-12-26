#!/usr/bin/env python3
"""Benchmark and tune Qwen3-Embedding-0.6B query instruction prompts.

Dev tuning uses `experiments/laya_v2/data/deepseek_10k/daleel_deepseek_10k_full.jsonl`
(never touching held-out `Slice C` or `youtube_fawzan_test_questions*.csv`).
Held-out evaluation measures:
  1. `YouTube 55`: unbiased full-corpus retrieval over all ~41.7k fatwas.
  2. `Slice C`: full-corpus retrieval on `C1_written` + `C2_fawzan_yt` (140 qs),
     plus candidate-pool separation (`answers-it` vs `related-only` vs `unrelated`)
     across all 200 questions (`C1+C2+C3`).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from daleel.config import DEFAULT_DATA_DIR, EMBEDDER_MAX_SEQ_LENGTH, EMBEDDER_MODEL_NAME, INCLUDED_SCHOLARS  # noqa: E402
from daleel.corpus import load_corpus as load_daleel_corpus  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
SOURCES = [*INCLUDED_SCHOLARS, "Saleh Al-Fawzan (YouTube)"]  # the fatwas searched when the published numbers were made

PROMPTS: dict[str, dict[str, str | None]] = {
    "01_raw_baseline": {"prompt_name": None, "prompt": None},
    "02_qwen_default_query": {"prompt_name": "query", "prompt": None},
    "03_arabic_direct_answer": {
        "prompt_name": None,
        "prompt": "Instruct: Given an Arabic question, retrieve passages that directly answer the question\nQuery:",
    },
    "04_fiqh_fatwa_direct": {
        "prompt_name": None,
        "prompt": "Instruct: Given an Islamic fiqh question, retrieve scholarly fatwa rulings that directly answer the question\nQuery:",
    },
    "05_fatwa_ruling_concise": {
        "prompt_name": None,
        "prompt": "Instruct: Retrieve Islamic fatwas that give a direct ruling and answer to the user's question\nQuery:",
    },
    "06_fatwa_conditions": {
        "prompt_name": None,
        "prompt": "Instruct: Given a specific Islamic jurisprudential question, retrieve fatwas that answer the exact scenario and conditions asked, not merely related topics\nQuery:",
    },
    "07_fatwa_title_and_ruling": {
        "prompt_name": None,
        "prompt": "Instruct: Given a religious question in Arabic, retrieve fatwa questions and answers covering the same exact ruling and conditions\nQuery:",
    },
    "08_arabic_instruct": {
        "prompt_name": None,
        "prompt": "Instruct: بالنظر إلى سؤال فقهي، استرجع الفتاوى الشرعية التي تجيب مباشرة على هذا السؤال\nQuery:",
    },
}


def load_corpus():
    corpus = load_daleel_corpus(DEFAULT_DATA_DIR)
    corpus = corpus.only(corpus.df["source"].isin(SOURCES).to_numpy())
    df, emb = corpus.df, F.normalize(corpus.embeddings.float(), p=2, dim=1)

    df["_fid_str"] = df["fatwa_id"].astype(str)
    df["_vid"] = df["links"].fillna("").str.extract(r"v=([\w-]{11})")[0].fillna("")

    fid_lookup: dict[tuple[str, str], int] = {}
    for idx, (src, fid) in enumerate(zip(df["source"], df["_fid_str"])):
        fid_lookup.setdefault((src, fid), idx)

    vid_lookup: dict[str, list[int]] = {}
    for idx, v in enumerate(df["_vid"]):
        if v:
            vid_lookup.setdefault(v, []).append(idx)

    scholar_masks: dict[str, np.ndarray] = {}
    for src in df["source"].unique():
        scholar_masks[src] = np.where((df["source"] == src).to_numpy())[0]

    return df, emb, fid_lookup, vid_lookup, scholar_masks


def resolve_row_indices(row, fid_lookup, vid_lookup) -> list[int]:
    if bool(row.get("is_youtube", False)):
        return vid_lookup.get(str(row.get("video_id", "")), [])
    idx = fid_lookup.get((str(row["scholar"]), str(row["fatwa_id"])))
    return [idx] if idx is not None else []


def encode_queries(
    model: SentenceTransformer,
    queries: list[str],
    prompt_name: str | None,
    prompt: str | None,
    batch_size: int = 32,
) -> torch.Tensor:
    kwargs: dict = {
        "batch_size": batch_size,
        "convert_to_tensor": True,
        "normalize_embeddings": True,
        "show_progress_bar": False,
    }
    if prompt_name is not None:
        kwargs["prompt_name"] = prompt_name
    if prompt is not None:
        kwargs["prompt"] = prompt
    with torch.inference_mode():
        vecs = model.encode(queries, **kwargs)
    return vecs.detach().cpu().float()


def eval_full_corpus(
    q_vecs: torch.Tensor,
    target_sets: list[set[int]],
    scholar_targets: list[list[tuple[str, set[int]]]],
    corpus_emb: torch.Tensor,
    scholar_masks: dict[str, np.ndarray],
) -> dict[str, float]:
    # Compute full cosine similarity matrix [N_q, N_corpus] in chunks
    best_ranks = []
    recalls_20 = []
    scholar_hits_20 = []

    # Pre-build global scholar position map: for each scholar, map corpus idx -> 0..N_s-1
    # Faster: just compute scores [B, N_corpus] and argsort/count >= max_pos_score!
    chunk = 128
    for start in range(0, len(q_vecs), chunk):
        end = min(len(q_vecs), start + chunk)
        scores = q_vecs[start:end] @ corpus_emb.T  # [b, N]
        for j in range(end - start):
            qi = start + j
            tset = target_sets[qi]
            if not tset:
                continue
            s_row = scores[j]
            t_idx = torch.tensor(sorted(tset), dtype=torch.long)
            t_scores = s_row[t_idx]
            # Exact rank (1-based) for each target = 1 + count(score > t_score)
            ranks = [int((s_row > ts).sum().item()) + 1 for ts in t_scores]
            best_ranks.append(min(ranks))
            recalls_20.append(sum(1 for r in ranks if r <= 20) / len(ranks))

            for src, s_tset in scholar_targets[qi]:
                s_idx = torch.as_tensor(scholar_masks[src], dtype=torch.long)
                s_scores = s_row[s_idx]
                st_idx = torch.tensor(sorted(s_tset), dtype=torch.long)
                max_st = s_row[st_idx].max()
                rank_in_src = int((s_scores > max_st).sum().item()) + 1
                scholar_hits_20.append(1.0 if rank_in_src <= 20 else 0.0)

    ranks_arr = np.array(best_ranks, dtype=np.float64)
    return {
        "n_queries": int(len(ranks_arr)),
        "hit@1": float((ranks_arr <= 1).mean()),
        "hit@5": float((ranks_arr <= 5).mean()),
        "hit@10": float((ranks_arr <= 10).mean()),
        "hit@20": float((ranks_arr <= 20).mean()),
        "hit@50": float((ranks_arr <= 50).mean()),
        "mrr": float((1.0 / ranks_arr).mean()),
        "median_rank": float(np.median(ranks_arr)),
        "mean_rank": float(ranks_arr.mean()),
        "recall@20": float(np.mean(recalls_20)),
        "scholar_hit@20": float(np.mean(scholar_hits_20)) if scholar_hits_20 else float("nan"),
    }


def eval_pool_separation(
    q_vecs: torch.Tensor,
    queries: list[str],
    pool_df: pd.DataFrame,
    cand_embs: torch.Tensor,
    label_col: str,
    pos_value: str,
    hard_neg_col: str | None = None,
    hard_neg_value: str | None = None,
) -> dict[str, float]:
    q_to_row = {q: i for i, q in enumerate(queries)}
    q_idx = torch.tensor([q_to_row[q] for q in pool_df["query"]], dtype=torch.long)
    sims = (q_vecs[q_idx] * cand_embs).sum(dim=1).numpy()

    y = (pool_df[label_col] == pos_value).astype(int).to_numpy()
    auc_all = float(roc_auc_score(y, sims))

    auc_hard = float("nan")
    if hard_neg_col and hard_neg_value:
        mask_hn = (pool_df[label_col] == pos_value) | (pool_df[hard_neg_col] == hard_neg_value)
        if mask_hn.sum() > 0 and y[mask_hn].sum() > 0 and (1 - y[mask_hn]).sum() > 0:
            auc_hard = float(roc_auc_score(y[mask_hn], sims[mask_hn]))

    # Per-query MRR and top-1 accuracy inside the candidate pool
    tmp = pd.DataFrame({"qid": pool_df["question_id"].values, "y": y, "sim": sims})
    mrrs = []
    top1s = []
    for _, grp in tmp.groupby("qid", sort=False):
        if grp["y"].sum() == 0 or (1 - grp["y"]).sum() == 0:
            continue
        grp_s = grp.sort_values("sim", ascending=False).reset_index(drop=True)
        pos_pos = np.where(grp_s["y"].to_numpy() == 1)[0]
        mrrs.append(1.0 / (pos_pos[0] + 1))
        top1s.append(1.0 if pos_pos[0] == 0 else 0.0)

    return {
        "pool_auc_all": auc_all,
        "pool_auc_hard": auc_hard,
        "pool_mrr": float(np.mean(mrrs)),
        "pool_top1": float(np.mean(top1s)),
    }


def build_ds10k_dev(fid_lookup, vid_lookup, sample_n: int | None, seed: int = 42):
    ds = pd.read_json(
        ROOT / "experiments/laya_v2/data/deepseek_10k/daleel_deepseek_10k_full.jsonl",
        lines=True,
    )
    queries = []
    target_sets = []
    scholar_targets = []
    is_yt_flags = []

    for qid, grp in ds.groupby("question_id", sort=True):
        pos = grp[grp["deepseek_verdict"] == "answers-it"]
        if pos.empty:
            continue
        tset: set[int] = set()
        by_src: dict[str, set[int]] = {}
        for _, r in pos.iterrows():
            idxs = resolve_row_indices(r, fid_lookup, vid_lookup)
            for idx in idxs:
                tset.add(idx)
                by_src.setdefault(str(r["scholar"]), set()).add(idx)
        if not tset:
            continue
        queries.append(str(grp["query"].iloc[0]))
        target_sets.append(tset)
        scholar_targets.append(list(by_src.items()))
        is_yt_flags.append(bool(pos["is_youtube"].any()))

    if sample_n is not None and sample_n < len(queries):
        rng = np.random.default_rng(seed)
        yt_idx = [i for i, f in enumerate(is_yt_flags) if f]
        wr_idx = [i for i, f in enumerate(is_yt_flags) if not f]
        n_yt = min(len(yt_idx), sample_n // 2)
        n_wr = sample_n - n_yt
        chosen = sorted(
            list(rng.choice(yt_idx, size=n_yt, replace=False))
            + list(rng.choice(wr_idx, size=n_wr, replace=False))
        )
        queries = [queries[i] for i in chosen]
        target_sets = [target_sets[i] for i in chosen]
        scholar_targets = [scholar_targets[i] for i in chosen]
        is_yt_flags = [is_yt_flags[i] for i in chosen]

    # Also build subset of ds matching selected queries for pool separation
    q_keep = set(queries)
    pool_df = ds[ds["query"].isin(q_keep)].copy().reset_index(drop=True)
    pool_cands = []
    for _, r in pool_df.iterrows():
        idxs = resolve_row_indices(r, fid_lookup, vid_lookup)
        pool_cands.append(idxs[0] if idxs else -1)
    pool_df["_corpus_idx"] = pool_cands
    pool_df = pool_df[pool_df["_corpus_idx"] >= 0].reset_index(drop=True)
    return queries, target_sets, scholar_targets, is_yt_flags, pool_df


def build_youtube_55(vid_lookup):
    yt_files = sorted(glob.glob(str(ROOT / "data/youtube_fawzan_test_questions*.csv")))
    yt_df = pd.concat([pd.read_csv(f) for f in yt_files], ignore_index=True)
    queries = []
    target_sets = []
    scholar_targets = []
    for r in yt_df.itertuples():
        idxs = vid_lookup.get(str(r.expected_video_id), [])
        assert idxs, f"Missing video_id {r.expected_video_id}"
        queries.append(str(r.question))
        tset = set(idxs)
        target_sets.append(tset)
        scholar_targets.append([("Saleh Al-Fawzan (YouTube)", tset)])
    return queries, target_sets, scholar_targets


def build_slice_c(model: SentenceTransformer, corpus_emb: torch.Tensor, fid_lookup, vid_lookup):
    sc = pd.DataFrame(
        [json.loads(line) for line in open(ROOT / "experiments/laya_v2/slice_c/slice_c_1000_gold.jsonl")]
    )
    # Full-corpus targets for C1_written + C2_fawzan_yt
    queries_fc = []
    target_sets = []
    scholar_targets = []
    buckets = []
    for qid, grp in sc[sc["bucket"].isin(["C1_written", "C2_fawzan_yt"])].groupby("question_id", sort=True):
        pos = grp[grp["gold_binary"] == "answers-it"]
        if pos.empty:
            continue
        tset: set[int] = set()
        by_src: dict[str, set[int]] = {}
        for _, r in pos.iterrows():
            idxs = resolve_row_indices(r, fid_lookup, vid_lookup)
            for idx in idxs:
                tset.add(idx)
                by_src.setdefault(str(r["scholar"]), set()).add(idx)
        if not tset:
            continue
        queries_fc.append(str(grp["query"].iloc[0]))
        target_sets.append(tset)
        scholar_targets.append(list(by_src.items()))
        buckets.append(str(grp["bucket"].iloc[0]))

    # Candidate embeddings for Slice C rows present in corpus (C1_written + C2_fawzan_yt: 700 rows, 140 qs)
    sc_in = sc[sc["bucket"].isin(["C1_written", "C2_fawzan_yt"])].copy().reset_index(drop=True)
    cand_vecs = []
    keep_rows = []
    for i, r in sc_in.iterrows():
        idxs = resolve_row_indices(r, fid_lookup, vid_lookup)
        if idxs:
            cand_vecs.append(corpus_emb[idxs[0]])
            keep_rows.append(i)
    sc_in = sc_in.iloc[keep_rows].reset_index(drop=True)
    cand_embs = torch.stack(cand_vecs, dim=0)
    sc_unique_queries = list(dict.fromkeys(sc_in["query"].tolist()))
    return queries_fc, target_sets, scholar_targets, buckets, sc_in, sc_unique_queries, cand_embs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "eval", "fp32_check"], required=True)
    ap.add_argument("--dev-sample", type=int, default=600)
    ap.add_argument("--prompts", nargs="*", default=None)
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, corpus_emb, fid_lookup, vid_lookup, scholar_masks = load_corpus()

    model_kwargs = {"dtype": torch.float16} if args.dtype == "fp16" else {"dtype": torch.float32}
    t0 = time.time()
    model = SentenceTransformer(
        EMBEDDER_MODEL_NAME,
        device=args.device,
        model_kwargs=model_kwargs,
        local_files_only=True,
    )
    model.max_seq_length = EMBEDDER_MAX_SEQ_LENGTH
    print(f"Loaded {EMBEDDER_MODEL_NAME} ({args.dtype} on {args.device}) in {time.time()-t0:.2f}s")

    prompt_names = args.prompts or list(PROMPTS.keys())

    if args.stage == "dev":
        queries, tsets, stargets, is_yt, pool_df = build_ds10k_dev(
            fid_lookup, vid_lookup, sample_n=args.dev_sample
        )
        pool_cand_embs = corpus_emb[torch.as_tensor(pool_df["_corpus_idx"].to_numpy(), dtype=torch.long)]
        print(f"Dev set: {len(queries)} queries ({sum(is_yt)} YT, {len(queries)-sum(is_yt)} written), pool={len(pool_df)} rows")

        results = []
        for name in prompt_names:
            cfg = PROMPTS[name]
            ts = time.time()
            q_vecs = encode_queries(model, queries, cfg["prompt_name"], cfg["prompt"])
            enc_t = time.time() - ts
            m_all = eval_full_corpus(q_vecs, tsets, stargets, corpus_emb, scholar_masks)
            yt_idx = [i for i, f in enumerate(is_yt) if f]
            wr_idx = [i for i, f in enumerate(is_yt) if not f]
            m_yt = eval_full_corpus(
                q_vecs[yt_idx],
                [tsets[i] for i in yt_idx],
                [stargets[i] for i in yt_idx],
                corpus_emb,
                scholar_masks,
            )
            m_wr = eval_full_corpus(
                q_vecs[wr_idx],
                [tsets[i] for i in wr_idx],
                [stargets[i] for i in wr_idx],
                corpus_emb,
                scholar_masks,
            )
            m_pool = eval_pool_separation(
                q_vecs, queries, pool_df, pool_cand_embs, "deepseek_verdict", "answers-it"
            )
            row = {
                "prompt_id": name,
                "enc_sec": round(enc_t, 2),
                **{f"all_{k}": v for k, v in m_all.items()},
                "yt_hit@1": m_yt["hit@1"],
                "yt_hit@20": m_yt["hit@20"],
                "yt_mrr": m_yt["mrr"],
                "wr_hit@1": m_wr["hit@1"],
                "wr_hit@20": m_wr["hit@20"],
                "wr_mrr": m_wr["mrr"],
                **m_pool,
            }
            results.append(row)
            print(
                f"[{name}] enc={enc_t:.1f}s | all: H@1={m_all['hit@1']:.3f} H@5={m_all['hit@5']:.3f} "
                f"H@20={m_all['hit@20']:.3f} schH@20={m_all['scholar_hit@20']:.3f} MRR={m_all['mrr']:.3f} "
                f"| YT H@20={m_yt['hit@20']:.3f} WR H@20={m_wr['hit@20']:.3f} | pool_AUC={m_pool['pool_auc_all']:.4f}"
            )
        out_path = OUT_DIR / f"dev_results_{args.dev_sample or 'full'}.json"
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"Saved -> {out_path}")

    elif args.stage in ("eval", "fp32_check"):
        yt_q, yt_t, yt_st = build_youtube_55(vid_lookup)
        sc_data = None
        if args.stage == "eval":
            sc_data = build_slice_c(model, corpus_emb, fid_lookup, vid_lookup)

        results = []
        for name in prompt_names:
            cfg = PROMPTS[name]
            q_yt_vecs = encode_queries(model, yt_q, cfg["prompt_name"], cfg["prompt"])
            m_yt55 = eval_full_corpus(q_yt_vecs, yt_t, yt_st, corpus_emb, scholar_masks)
            row = {"prompt_id": name, "dtype": args.dtype, "device": args.device, "yt55": m_yt55}

            if sc_data is not None:
                sc_fc_q, sc_fc_t, sc_fc_st, sc_buckets, sc_df, sc_uq, cand_embs = sc_data
                q_sc_vecs = encode_queries(model, sc_uq, cfg["prompt_name"], cfg["prompt"])
                q_map = {q: i for i, q in enumerate(sc_uq)}
                fc_idx = torch.tensor([q_map[q] for q in sc_fc_q], dtype=torch.long)
                m_sc_fc = eval_full_corpus(q_sc_vecs[fc_idx], sc_fc_t, sc_fc_st, corpus_emb, scholar_masks)

                c1_pos = [i for i, b in enumerate(sc_buckets) if b == "C1_written"]
                c2_pos = [i for i, b in enumerate(sc_buckets) if b == "C2_fawzan_yt"]
                m_c1 = eval_full_corpus(
                    q_sc_vecs[fc_idx[c1_pos]],
                    [sc_fc_t[i] for i in c1_pos],
                    [sc_fc_st[i] for i in c1_pos],
                    corpus_emb,
                    scholar_masks,
                )
                m_c2 = eval_full_corpus(
                    q_sc_vecs[fc_idx[c2_pos]],
                    [sc_fc_t[i] for i in c2_pos],
                    [sc_fc_st[i] for i in c2_pos],
                    corpus_emb,
                    scholar_masks,
                )
                m_sc_pool = eval_pool_separation(
                    q_sc_vecs,
                    sc_uq,
                    sc_df,
                    cand_embs,
                    "gold_binary",
                    "answers-it",
                    hard_neg_col="gold_3class",
                    hard_neg_value="related-only",
                )
                row["slice_c_fc"] = m_sc_fc
                row["slice_c1"] = m_c1
                row["slice_c2"] = m_c2
                row["slice_c_pool"] = m_sc_pool

            results.append(row)
            msg = (
                f"[{name} {args.dtype}] YT55: H@1={m_yt55['hit@1']:.3f} H@5={m_yt55['hit@5']:.3f} "
                f"H@20={m_yt55['hit@20']:.3f} schH@20={m_yt55['scholar_hit@20']:.3f} "
                f"MRR={m_yt55['mrr']:.3f} medRank={m_yt55['median_rank']:.1f}"
            )
            if sc_data is not None:
                msg += (
                    f" || SliceC(C1+C2): H@1={m_sc_fc['hit@1']:.3f} H@5={m_sc_fc['hit@5']:.3f} "
                    f"H@20={m_sc_fc['hit@20']:.3f} schH@20={m_sc_fc['scholar_hit@20']:.3f} MRR={m_sc_fc['mrr']:.3f} "
                    f"| C2 H@20={m_c2['hit@20']:.3f} | Pool AUC(all/hard)="
                    f"{m_sc_pool['pool_auc_all']:.4f}/{m_sc_pool['pool_auc_hard']:.4f} MRR={m_sc_pool['pool_mrr']:.3f}"
                )
            print(msg)

        out_path = OUT_DIR / f"{args.stage}_{args.dtype}.json"
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()

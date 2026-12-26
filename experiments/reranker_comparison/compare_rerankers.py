#!/usr/bin/env python3
"""Compares Mizan-Rerank-V2 with Mizan-Rerank-v3-Turbo on pairs that have their full answer text.

    python experiments/reranker_comparison/compare_rerankers.py score    # about 25 minutes on a GTX 1050
    python experiments/reranker_comparison/compare_rerankers.py report

`score` saves after every block, so it can be stopped and started again.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from daleel.config import DEFAULT_DATA_DIR  # noqa: E402

LAYA_DATA = DEFAULT_DATA_DIR.parent / "experiments/laya_v2/data"
SLICE_C = ROOT / "experiments/laya_v2/slice_c/slice_c_1000_gold.jsonl"
OUT = Path(__file__).resolve().parent
# name -> (model, max tokens in the app)
MODELS = {"v2": ("ALJIACHI/Mizan-Rerank-V2", 1024), "v3": ("ALJIACHI/Mizan-Rerank-v3-Turbo", 2048)}
BLOCK = 512


def load_pairs() -> pd.DataFrame:
    """2,996 pairs labeled by GPT-4o Mini with the full answer, 7,034 relabeled by MiniMax with it, 1,000 of Slice C."""
    gpt = pd.read_csv(DEFAULT_DATA_DIR / "dataset_10k_multi_scholar.csv")
    gpt = gpt[gpt["answer_text"].fillna("").str.strip() != ""].rename(columns={"question": "query", "gpt_verdict": "label"})
    minimax = pd.read_json(LAYA_DATA / "minimax_7034/minimax_7034_full.jsonl", lines=True, dtype=False)
    minimax = minimax.rename(columns={"minimax_verdict": "label"})
    slice_c = pd.DataFrame([json.loads(line) for line in SLICE_C.open(encoding="utf-8")]).rename(columns={"gold_binary": "label"})
    parts = [part.assign(pool=name) for name, part in (("gpt", gpt), ("minimax", minimax), ("slice_c", slice_c))]
    columns = ["pool", "query", "scholar", "fatwa_id", "title", "answer_text", "embedding_score", "reranker_score", "label"]
    pairs = pd.concat([part[columns] for part in parts], ignore_index=True)
    pairs["positive"] = pairs["label"] == "answers-it"
    pairs["text"] = pairs["title"].fillna("").astype(str) + " — " + pairs["answer_text"].astype(str)
    for column in ("embedding_score", "reranker_score"):
        pairs[column] = pd.to_numeric(pairs[column])
    return pairs


def score(pairs: pd.DataFrame) -> None:
    import torch
    from sentence_transformers import CrossEncoder

    order = pairs["text"].str.len().sort_values(ascending=False, kind="stable").index.to_numpy()  # similar lengths together
    for name, (model_name, max_length) in MODELS.items():
        path = OUT / f"scores_{name}.npy"
        scores = np.load(path) if path.exists() else np.full(len(pairs), np.nan, dtype=np.float32)
        todo = order[np.isnan(scores[order])]
        if not len(todo):
            continue
        model = CrossEncoder(model_name, max_length=max_length, device="cuda", trust_remote_code=True, model_kwargs={"dtype": torch.float32},
                             config_kwargs={"reference_compile": False} if name == "v3" else {})
        start = time.time()
        for i in range(0, len(todo), BLOCK):
            block = todo[i : i + BLOCK]
            batch = pairs.loc[block, ["query", "text"]].astype(str).to_numpy().tolist()
            size = 4
            while True:
                try:
                    scores[block] = np.asarray(model.predict(batch, batch_size=size, show_progress_bar=False)).reshape(-1)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if size == 1:
                        raise
                    size //= 2
            np.save(path, scores)
            print(f"{name}: {i + len(block):,} of {len(todo):,} in {time.time() - start:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()


def per_question(pairs: pd.DataFrame, column: str, keys: list[str]) -> pd.DataFrame:
    rows = []
    for _, group in pairs.groupby(keys, sort=False):
        labels = group.sort_values(column, ascending=False, kind="stable")["positive"].to_numpy()
        if not labels.any() or labels.all():  # nothing to rank
            rows.append(dict.fromkeys(("hit@1", "hit@3", "mrr", "map", "ndcg@3", "ndcg@10"), np.nan))
            continue
        ranks, discount = np.flatnonzero(labels) + 1, 1 / np.log2(np.arange(2, len(labels) + 2))
        ideal = np.sort(labels)[::-1]
        rows.append({"hit@1": float(labels[0]), "hit@3": float(labels[:3].any()), "mrr": 1 / ranks[0],
                     "map": float(np.mean(np.arange(1, len(ranks) + 1) / ranks)),
                     **{f"ndcg@{k}": float((labels[:k] * discount[:k]).sum() / (ideal[:k] * discount[:k]).sum()) for k in (3, 10)}})
    return pd.DataFrame(rows)


def report(pairs: pd.DataFrame) -> None:
    from sklearn.metrics import roc_auc_score

    for name in MODELS:
        pairs[name] = np.load(OUT / f"scores_{name}.npy")
        assert pairs[name].notna().all(), f"{name} is not finished"
    pools = {"repaired 10,030": pairs["pool"] != "slice_c", "only GPT-4o Mini labels": pairs["pool"] == "gpt",
             "only MiniMax labels": pairs["pool"] == "minimax", "Slice C": pairs["pool"] == "slice_c"}
    results = {}
    for title, mask in pools.items():
        for mode, keys in (("overall", ["query"]), ("per scholar", ["query", "scholar"])):
            if title == "Slice C" and mode == "per scholar":
                continue
            part = pairs[mask]
            by_question = {c: per_question(part, c, keys) for c in ("embedding_score", *MODELS)}
            used = by_question["v2"]["mrr"].notna()
            entry = {"pairs": len(part), "ranked_lists": int(used.sum()),
                     "scores": {c: {**t[used].mean().round(4).to_dict(), "roc_auc": round(roc_auc_score(part["positive"], part[c]), 4)}
                                for c, t in by_question.items()}}
            rng = np.random.default_rng(0)  # 95% interval of v3 minus V2, resampling the questions
            questions = part.groupby(keys, sort=False).ngroup().groupby(part["query"], sort=False).unique()
            blocks = [np.asarray(q) for q in questions]
            diff = (by_question["v3"] - by_question["v2"])
            totals = np.array([[np.nansum(diff[m].to_numpy()[b]) for m in ("hit@1", "mrr", "ndcg@10")] + [used.to_numpy()[b].sum()] for b in blocks])
            draws = totals[rng.integers(0, len(blocks), (5000, len(blocks)))].sum(axis=1)
            means = draws[:, :3] / draws[:, 3:]
            entry["v3_minus_v2_95"] = {m: [round(float(x), 4) for x in np.percentile(means[:, i], [2.5, 97.5])] for i, m in enumerate(("hit@1", "mrr", "ndcg@10"))}
            results[f"{title}, {mode}"] = entry
            print(f"\n{title}, {mode}: {entry['ranked_lists']} lists\n{pd.DataFrame(entry['scores']).T}\nv3 - V2, 95%: {entry['v3_minus_v2_95']}")
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]](load_pairs())

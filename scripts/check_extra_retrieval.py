"""Headless check that an extra dataset is searchable: load the corpus the way the app does (so data/extra/ is
appended), embed each test question with the app's embedder, and report where the expected fatwa ranks:
overall (all included scholars) and within its own source. Dense retrieval only (no rerank, no Laya).

    python scripts/check_extra_retrieval.py --questions data/youtube_fawzan_test_questions.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from daleel import config, corpus  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, help="save the per-question ranks and summary here (JSON)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    # lean load: only the columns the check needs (the full corpus is ~0.5 GB in pandas), same row filter as the app
    data = ROOT / "data"
    df = pd.read_csv(data / "multi_scholar_clean.csv", usecols=["fatwa_id", "source", "title", "links"])
    emb = torch.load(data / "qwen3_06b_multi_scholar_embeddings.pt", map_location="cpu", weights_only=True).float()
    emb = torch.nn.functional.normalize(emb, dim=1)
    df, emb, extra_scholars = corpus.append_extra_datasets(data, df, emb)
    keep = df["source"].isin([*config.INCLUDED_SCHOLARS, *extra_scholars]).to_numpy()
    df, emb = df.loc[keep].reset_index(drop=True), emb[torch.as_tensor(keep)]
    from sentence_transformers import SentenceTransformer
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[a.dtype]
    model = SentenceTransformer(config.EMBEDDER_MODEL_NAME, device=a.device, model_kwargs={"torch_dtype": dtype})
    model.max_seq_length = config.EMBEDDER_MAX_SEQ_LENGTH

    qs = pd.read_csv(a.questions)
    vid = df["links"].fillna("").str.extract(r"v=([\w-]{11})")[0]
    print(df["source"].value_counts().to_string(), "\n")
    rows = []
    t0 = time.time()
    for q in qs.itertuples():
        v = model.encode(q.question, convert_to_tensor=True, normalize_embeddings=True).cpu().float()
        scores = emb @ v
        order = torch.argsort(scores, descending=True).numpy()
        target = (vid == q.expected_video_id).to_numpy().nonzero()[0]
        if len(target) == 0:
            rows.append((q.question, None, None, ""))
            continue
        rank_all = int((order == target[0]).nonzero()[0][0]) + 1
        same = df["source"].to_numpy()[order] == df["source"].iloc[target[0]]
        rank_src = int((order[same] == target[0]).nonzero()[0][0]) + 1
        top = df.iloc[order[0]]
        rows.append((q.question, rank_all, rank_src, f"{top.source}: {str(top.title)[:60]}"))
    el = time.time() - t0
    out = pd.DataFrame(rows, columns=["question", "rank_overall", "rank_in_source", "top1_overall"])
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(out.to_string(index=False))
    r = out["rank_in_source"].dropna()
    o = out["rank_overall"].dropna()
    print(f"\nwithin source: hit@1 {(r <= 1).mean():.0%}  hit@3 {(r <= 3).mean():.0%}  hit@5 {(r <= 5).mean():.0%}")
    print(f"overall ({len(df):,} fatwas): hit@1 {(o <= 1).mean():.0%}  hit@5 {(o <= 5).mean():.0%}  "
          f"hit@20 {(o <= 20).mean():.0%}  median rank {o.median():.0f}")
    print(f"{len(qs)} queries in {el:.1f}s on {a.device} ({a.dtype})")
    if a.out:
        summary = {"questions": len(qs), "corpus": len(df), "device": a.device, "dtype": a.dtype,
                   "within_source": {f"hit@{k}": round(float((r <= k).mean()), 3) for k in (1, 3, 5)},
                   "overall": {**{f"hit@{k}": round(float((o <= k).mean()), 3) for k in (1, 5, 20)},
                               "median_rank": float(o.median()) if len(o) else None},
                   "rows": out.to_dict("records")}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

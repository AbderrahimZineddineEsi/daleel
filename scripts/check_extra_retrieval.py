"""Headless check that an extra dataset is searchable: load the corpus the way app.py does (so data/extra/ is
appended), embed each test question with the app's embedder, and report where the expected fatwa ranks:
overall (all included scholars) and within its own source. Dense retrieval only (no rerank, no Laya).

    python scripts/check_extra_retrieval.py --questions data/youtube_fawzan_test_questions.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app  # noqa: E402  (module import does not launch the UI)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    df, emb, _ = app.load_project_assets(ROOT / "data")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(app.EMBEDDER_MODEL_NAME, device=a.device)
    model.max_seq_length = app.EMBEDDER_MAX_SEQ_LENGTH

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
    print(f"{len(qs)} queries in {el:.1f}s on {a.device}")


if __name__ == "__main__":
    main()

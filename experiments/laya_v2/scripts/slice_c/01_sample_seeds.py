"""Sample strictly unseen written (C1) and YouTube Fawzan (C2) fatwa seeds for Slice C gold set.

Excludes:
- ALL questions & fatwa_ids that appeared in GPT/MiniMax 10k, DeepSeek 10k, eval_100, and YouTube test sets.
- ALL YouTube video_ids that appeared in the 55 YouTube test videos OR anywhere in DeepSeek 10k.
- Known duplicate test video titles.

Writes:
- slice_c/exclusions.json
- slice_c/seeds_c1_written.json (100 seeds -> we will keep 80 clean deduplicated questions = 400 pairs)
- slice_c/seeds_c2_youtube.json (75 seeds -> we will keep 60 clean deduplicated questions = 300 pairs)
"""
from __future__ import annotations

import glob
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
DALEEL = Path(os.environ.get("DALEEL_ROOT", Path(__file__).resolve().parents[4]))
TADQEEQ = Path(os.environ.get("TADQEEQ_ROOT", DALEEL.parent / "Wahy-Transcriber"))
DATA_DIR = DALEEL / "data"
YT_TRAIN_CSV = DATA_DIR / "extra/hf/ZenoAbderrahim__fawzan-youtube-fatwas/runs/2026-12-01_0009_PLLDw9qEkVzfY/daleel/clean.csv"
DS_10K_PATH = TADQEEQ / "data/laya_datagen/results/deepseek/job2_mass/daleel_deepseek_10k_full.jsonl"
DS_SEEDS_PATH = TADQEEQ / "data/laya_datagen/results/deepseek/job2_mass/questions_1700.jsonl"

TEST_DUPLICATE_TITLE_SUBSTRS = [
    "هل ينتقض وضوء الأم إذا مست عورة طفلها",
    "ما حكم الاستدلال بحديث «لا تشد الرحال»",
    "هل يشترط في العقيقة ما يشترط في الأضحية",
    "هل يجوز أن تقال البسملة عند الوضوء داخل دورات المياه",
    "هل الأضحية الواحدة تكفي عن أهل البيت الواحد",
]

AR_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
NON_AR = re.compile(r"[^\u0621-\u064A0-9\s]+")


def norm_ar(text: str) -> str:
    s = AR_DIAC.sub("", str(text or ""))
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = NON_AR.sub(" ", s)
    return " ".join(s.split())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    excl_qs: Set[str] = set()
    excl_yt_vids: Set[str] = set()
    excl_written_fids: Set[str] = set()

    # 1. YouTube test questions & video_ids
    for p in sorted(glob.glob(str(DATA_DIR / "youtube_fawzan_test_questions*.csv"))):
        df = pd.read_csv(p)
        for q in df["question"].dropna():
            excl_qs.add(norm_ar(q))
        if "expected_video_id" in df.columns:
            for v in df["expected_video_id"].dropna():
                excl_yt_vids.add(str(v).strip())

    # 2. eval_100
    ev = pd.read_csv(DATA_DIR / "evaluation_candidates_100.csv")
    for q in ev["query"].dropna():
        excl_qs.add(norm_ar(q))
    if "fatwa_id" in ev.columns and "scholar" in ev.columns:
        for r in ev.itertuples(index=False):
            excl_written_fids.add(f"{r.scholar}::{r.fatwa_id}")

    # 3. Prior question CSVs + GPT/MiniMax 10k
    for fn in ("200_big3_questions.csv", "250_fatwa_relevance_questions.csv", "500_fatwa_relevance_questions.csv"):
        p = DATA_DIR / fn
        if p.exists():
            df = pd.read_csv(p)
            col = "question" if "question" in df.columns else df.columns[0]
            for q in df[col].dropna():
                excl_qs.add(norm_ar(q))

    ds_gpt = pd.read_csv(DATA_DIR / "dataset_10k_multi_scholar.csv", usecols=["question", "scholar", "fatwa_id"])
    for q in ds_gpt["question"].dropna():
        excl_qs.add(norm_ar(q))
    for r in ds_gpt.itertuples(index=False):
        excl_written_fids.add(f"{r.scholar}::{r.fatwa_id}")

    # 4. DeepSeek 10k questions, candidates, video_ids, and seed fatwas
    for line in DS_10K_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        excl_qs.add(norm_ar(r["query"]))
        if r.get("video_id"):
            excl_yt_vids.add(str(r["video_id"]).strip())
        excl_written_fids.add(f"{r['scholar']}::{r['fatwa_id']}")

    if DS_SEEDS_PATH.exists():
        for line in DS_SEEDS_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            excl_qs.add(norm_ar(r["question"]))
            if r.get("seed_video_id"):
                excl_yt_vids.add(str(r["seed_video_id"]).strip())
            if r.get("seed_scholar") and r.get("seed_fatwa_id"):
                excl_written_fids.add(f"{r['seed_scholar']}::{r['seed_fatwa_id']}")

    excl_qs = {q for q in excl_qs if q}
    print(f"[seeds] exclusions: {len(excl_qs)} questions, {len(excl_written_fids)} fatwa keys, {len(excl_yt_vids)} YT videos")

    rng = random.Random(20261206)

    # --- C1: 100 unseen written seeds (25 each across 4 core written scholars) ---
    df = pd.read_csv(DATA_DIR / "multi_scholar_clean.csv", usecols=["fatwa_id", "source", "title", "answer"])
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["answer"] = df["answer"].fillna("").astype(str).str.strip()
    quotas = {
        "Ibn Baz": 28,
        "Ibn Uthaymeen": 26,
        "Al-Lajnah Ad-Daimah": 24,
        "Saleh Al-Fawzan": 22,
    }
    c1_seeds: List[Dict[str, Any]] = []
    seen_titles: Set[str] = set()
    for scholar, quota in quotas.items():
        sub = df[
            (df["source"] == scholar)
            & (df["title"].str.len() >= 18)
            & (df["title"].str.len() <= 150)
            & (df["answer"].str.len() >= 200)
            & (df["answer"].str.len() <= 2600)
        ]
        idxs = list(sub.index)
        rng.shuffle(idxs)
        picked = 0
        for i in idxs:
            row = df.loc[i]
            key = f"{scholar}::{row['fatwa_id']}"
            if key in excl_written_fids:
                continue
            nt = norm_ar(row["title"])
            if not nt or nt in seen_titles or len(nt.split()) < 4:
                continue
            seen_titles.add(nt)
            c1_seeds.append({
                "seed_id": f"c1_{len(c1_seeds) + 1:03d}",
                "bucket": "C1_written",
                "scholar": scholar,
                "fatwa_id": str(row["fatwa_id"]),
                "title": row["title"],
                "answer_excerpt": row["answer"][:700],
            })
            picked += 1
            if picked >= quota:
                break

    # --- C2: 75 unseen Fawzan YouTube seeds (NEVER in test OR DeepSeek 10k) ---
    yt = pd.read_csv(YT_TRAIN_CSV)
    yt["title"] = yt["title"].fillna("").astype(str).str.strip()
    yt["answer"] = yt["answer"].fillna("").astype(str).str.strip()
    yt["vid"] = yt["links"].fillna("").astype(str).str.extract(r"v=([\w-]{11})")[0].fillna("")
    is_dup_test = pd.Series(False, index=yt.index)
    for sub_t in TEST_DUPLICATE_TITLE_SUBSTRS:
        is_dup_test = is_dup_test | yt["title"].str.contains(sub_t, regex=False)

    yt_ok = yt[
        (~yt["vid"].isin(excl_yt_vids))
        & (~is_dup_test)
        & (yt["title"].str.len() >= 16)
        & (yt["answer"].str.len() >= 150)
        & (~yt.get("title_mismatch", False).fillna(False).astype(bool))
    ]
    yt_idxs = list(yt_ok.index)
    rng.shuffle(yt_idxs)
    c2_seeds: List[Dict[str, Any]] = []
    for i in yt_idxs:
        row = yt.loc[i]
        nt = norm_ar(row["title"])
        if not nt or nt in seen_titles or len(nt.split()) < 3:
            continue
        seen_titles.add(nt)
        c2_seeds.append({
            "seed_id": f"c2_{len(c2_seeds) + 1:03d}",
            "bucket": "C2_fawzan_yt",
            "scholar": "Saleh Al-Fawzan (YouTube)",
            "fatwa_id": str(row["fatwa_id"]),
            "video_id": str(row["vid"]),
            "title": row["title"],
            "answer_excerpt": row["answer"][:700],
        })
        if len(c2_seeds) >= 75:
            break

    (OUT_DIR / "exclusions.json").write_text(
        json.dumps({"excluded_questions": sorted(excl_qs), "excluded_yt_vids": sorted(excl_yt_vids)}, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUT_DIR / "seeds_c1_written.json").write_text(json.dumps(c1_seeds, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "seeds_c2_youtube.json").write_text(json.dumps(c2_seeds, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[seeds] saved C1={len(c1_seeds)} ({dict(Counter(s['scholar'] for s in c1_seeds))}), C2={len(c2_seeds)}")


if __name__ == "__main__":
    main()

"""Step 1 of Job 2 mass datagen: generate 1,700 fresh, deduplicated Arabic user questions
(1,100 seeded from written scholars + 600 seeded from non-test YouTube Fawzan fatwas).

Strictly excludes all test questions (evaluation_candidates_100, youtube_fawzan_test_questions*),
all test video_ids, and all prior 950 training questions.
"""
from __future__ import annotations

import glob
import json
import random
import re
import socket
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import api  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = api.D / "data"
YT_TRAIN_CSV = DATA_DIR / "extra/hf/ZenoAbderrahim__fawzan-youtube-fatwas/runs/2026-12-01_0009_PLLDw9qEkVzfY/daleel/clean.csv"

AR_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
NON_AR = re.compile(r"[^\u0621-\u064A0-9\s]+")
STOP = {"هل", "ما", "في", "من", "على", "عن", "إلى", "الى", "أن", "ان", "إذا", "اذا", "لو", "حكم", "يجوز", "الله", "تعالى"}


def norm_ar(text: str) -> str:
    s = AR_DIAC.sub("", str(text or ""))
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = NON_AR.sub(" ", s)
    return " ".join(s.split())


def content_tokens(text: str) -> Set[str]:
    return {w for w in norm_ar(text).split() if len(w) > 1 and w not in STOP}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_exclusions() -> Tuple[List[str], Set[str]]:
    """Return (excluded_normalized_questions, excluded_youtube_video_ids)."""
    excl_q: Set[str] = set()
    excl_vids: Set[str] = set()

    # 1. YouTube test questions & expected_video_ids
    for p in sorted(glob.glob(str(DATA_DIR / "youtube_fawzan_test_questions*.csv"))):
        df = pd.read_csv(p)
        for q in df["question"].dropna():
            excl_q.add(norm_ar(q))
        if "expected_video_id" in df.columns:
            for v in df["expected_video_id"].dropna():
                excl_vids.add(str(v).strip())

    # 2. Eval 100
    ev = pd.read_csv(DATA_DIR / "evaluation_candidates_100.csv")
    for q in ev["query"].dropna():
        excl_q.add(norm_ar(q))

    # 3. Prior training question sets + 10k dataset
    for fn in ("200_big3_questions.csv", "250_fatwa_relevance_questions.csv", "500_fatwa_relevance_questions.csv"):
        p = DATA_DIR / fn
        if p.exists():
            df = pd.read_csv(p)
            col = "question" if "question" in df.columns else df.columns[0]
            for q in df[col].dropna():
                excl_q.add(norm_ar(q))

    ds10k = DATA_DIR / "dataset_10k_multi_scholar.csv"
    if ds10k.exists():
        df = pd.read_csv(ds10k, usecols=["question"])
        for q in df["question"].dropna():
            excl_q.add(norm_ar(q))

    return sorted(q for q in excl_q if q), excl_vids


def sample_seeds(excl_vids: Set[str]) -> List[Dict[str, Any]]:
    rng = random.Random(20261205)
    seeds: List[Dict[str, Any]] = []

    # Written corpus seeds (1,200)
    df = pd.read_csv(DATA_DIR / "multi_scholar_clean.csv", usecols=["fatwa_id", "source", "title", "answer"])
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["answer"] = df["answer"].fillna("").astype(str).str.strip()
    quotas = {
        "Ibn Baz": 460,
        "Ibn Uthaymeen": 310,
        "Al-Lajnah Ad-Daimah": 250,
        "Saleh Al-Fawzan": 200,
    }
    seen_titles: Set[str] = set()
    for scholar, quota in quotas.items():
        sub = df[
            (df["source"] == scholar)
            & (df["title"].str.len() >= 14)
            & (df["title"].str.len() <= 160)
            & (df["answer"].str.len() >= 160)
            & (df["answer"].str.len() <= 3000)
        ].copy()
        idxs = list(sub.index)
        rng.shuffle(idxs)
        picked = 0
        for i in idxs:
            row = df.loc[i]
            nt = norm_ar(row["title"])
            if not nt or nt in seen_titles:
                continue
            # Skip generic bucket titles like "الأيمان والنذور" or "زكاة الفطر" (< 3 words)
            if len(nt.split()) < 3:
                continue
            seen_titles.add(nt)
            seeds.append({
                "seed_id": f"w_{len(seeds):04d}",
                "origin": "written",
                "scholar": scholar,
                "fatwa_id": str(row["fatwa_id"]),
                "title": row["title"],
                "answer": row["answer"][:900],
            })
            picked += 1
            if picked >= quota:
                break

    # YouTube non-test seeds (650 from the 1,543-video run, completely disjoint from first-500 test split)
    yt = pd.read_csv(YT_TRAIN_CSV)
    yt["title"] = yt["title"].fillna("").astype(str).str.strip()
    yt["answer"] = yt["answer"].fillna("").astype(str).str.strip()
    yt["vid"] = yt["links"].fillna("").astype(str).str.extract(r"v=([\w-]{11})")[0].fillna("")
    yt_ok = yt[
        (~yt["vid"].isin(excl_vids))
        & (yt["title"].str.len() >= 14)
        & (yt["answer"].str.len() >= 120)
        & (~yt.get("title_mismatch", False).fillna(False).astype(bool))
    ]
    yt_idxs = list(yt_ok.index)
    rng.shuffle(yt_idxs)
    picked_yt = 0
    for i in yt_idxs:
        row = yt.loc[i]
        nt = norm_ar(row["title"])
        if not nt or nt in seen_titles or len(nt.split()) < 3:
            continue
        seen_titles.add(nt)
        seeds.append({
            "seed_id": f"yt_{picked_yt:04d}",
            "origin": "youtube",
            "scholar": "Saleh Al-Fawzan (YouTube)",
            "fatwa_id": str(row["fatwa_id"]),
            "video_id": str(row["vid"]),
            "title": row["title"],
            "answer": row["answer"][:900],
        })
        picked_yt += 1
        if picked_yt >= 650:
            break

    return seeds


SYS_QGEN = (
    "You write natural, realistic Arabic user questions for an Islamic fatwa search engine (Daleel).\n"
    "For each fatwa snippet below, write ONE concise, clear question in natural Modern Standard Arabic that a real user would type to get THIS ruling.\n"
    "Rules:\n"
    "- Reword naturally in your own phrasing — do NOT copy the fatwa title word-for-word.\n"
    "- Vary phrasing styles across items (هل يجوز...، ما حكم...، إذا...، لو...، متى...، كيف...، ما شروط...).\n"
    "- Do NOT include greetings, honorifics (فضيلة الشيخ، وفقكم الله), or scholar names.\n"
    "- Keep each question self-contained (8–22 Arabic words) and faithful to what the fatwa actually answers.\n"
    "- If the snippet is garbled, has no real ruling, or is unusable, set question to empty string \"\".\n"
    'Return JSON only: {"questions":[{"seed_id":"w_0000","question":"..."}]}'
)


def main():
    host = urlparse(api.BASE_URL).hostname
    try:
        socket.getaddrinfo(host, 443)
    except OSError as e:
        print(f"Cannot resolve {host}: {e}", file=sys.stderr)
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    excl_qs, excl_vids = load_exclusions()
    print(f"[qgen] exclusions: {len(excl_qs)} existing/test questions, {len(excl_vids)} test YouTube video_ids", flush=True)

    seeds_path = OUT_DIR / "question_seeds.json"
    if seeds_path.exists():
        seeds = json.loads(seeds_path.read_text(encoding="utf-8"))
    else:
        seeds = sample_seeds(excl_vids)
        seeds_path.write_text(json.dumps(seeds, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[qgen] seeds: {len(seeds)} ({Counter(s['origin'] for s in seeds)})", flush=True)

    batch_size = 15
    items = []
    for i in range(0, len(seeds), batch_size):
        sub = seeds[i : i + batch_size]
        parts = [
            f"### {s['seed_id']}\nTitle: {s['title']}\nAnswer excerpt: {s['answer'][:550]}"
            for s in sub
        ]
        usr = "\n\n---\n\n".join(parts) + f"\n\nWrite 1 natural user question for each of the {len(sub)} items above."
        items.append((f"qg{i // batch_size:03d}", SYS_QGEN, usr))

    resp_path = OUT_DIR / "qgen_responses.jsonl"
    calls_log = OUT_DIR / "qgen_calls.jsonl"
    _, wm = api.run_wave(
        "job2_qgen",
        items,
        resp_path,
        think=False,
        workers=4,
        max_tokens=4096,
        temperature=0.3,
        expect_json=True,
        keep_reasoning=False,
        log_path=calls_log,
        progress_every=15,
    )
    print("[qgen] wave:", json.dumps(wm), flush=True)

    saved = api.load_saved(resp_path)
    seed_by_id = {s["seed_id"]: s for s in seeds}
    raw_qs: Dict[str, str] = {}
    for rec in saved.values():
        for q_obj in (rec.get("data") or {}).get("questions", []):
            sid = str(q_obj.get("seed_id", "")).strip()
            qtxt = str(q_obj.get("question", "")).strip()
            if sid in seed_by_id and len(qtxt) >= 12:
                raw_qs[sid] = qtxt

    # Deduplicate against excluded questions AND among themselves
    excl_norm_set = set(excl_qs)
    excl_toks = [content_tokens(q) for q in excl_qs]
    accepted: List[Dict[str, Any]] = []
    acc_norm: Set[str] = set()
    acc_toks: List[Set[str]] = []
    dropped = Counter()

    for s in seeds:
        sid = s["seed_id"]
        qtxt = raw_qs.get(sid, "").strip()
        if not qtxt:
            dropped["empty"] += 1
            continue
        nq = norm_ar(qtxt)
        if len(nq.split()) < 4:
            dropped["too_short"] += 1
            continue
        if nq in excl_norm_set or nq in acc_norm:
            dropped["exact_dup"] += 1
            continue
        toks = content_tokens(qtxt)
        if any(jaccard(toks, et) >= 0.70 for et in excl_toks):
            dropped["near_excl"] += 1
            continue
        if any(jaccard(toks, at) >= 0.75 for at in acc_toks):
            dropped["near_self_dup"] += 1
            continue

        acc_norm.add(nq)
        acc_toks.append(toks)
        accepted.append({
            "question_id": f"ds_{len(accepted) + 1:04d}",
            "question": qtxt,
            "origin": s["origin"],
            "seed_scholar": s["scholar"],
            "seed_fatwa_id": s["fatwa_id"],
            "seed_video_id": s.get("video_id", ""),
        })

    # Target cleanly: 1,100 written + 600 youtube = 1,700 (keep all if slightly fewer)
    written_q = [q for q in accepted if q["origin"] == "written"][:1100]
    yt_q = [q for q in accepted if q["origin"] == "youtube"][:600]
    final_qs = written_q + yt_q
    # Re-index question_id sequentially
    for idx, q in enumerate(final_qs, 1):
        q["question_id"] = f"ds_{idx:04d}"

    out_path = OUT_DIR / "questions_1700.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for q in final_qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    print(
        f"[qgen] accepted={len(accepted)} -> final={len(final_qs)} "
        f"(written={len(written_q)}, youtube={len(yt_q)}) | dropped={dict(dropped)}",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Build the frozen, question-grouped dataset bundle for ALL 8 Daleel Laya v2 experiments:
  - Pair 1 (M1, M2): Current M0 + DeepSeek 10k (bal / unbal)       [ds_*]
  - Pair 2 (M3, M4): Base Laya + DeepSeek 10k (bal / unbal)        [ds_*]
  - Pair 3 (M5, M6): Base Laya + Clean 3-Teacher 20k (bal / unbal) [full_*]
      = 2,996 clean GPT-4o Mini (official) + 7,034 MiniMax-M3.1 (repaired) + 10,000 DeepSeek V4.1
  - Pair 4 (M7, M8): Base Laya + MiniMax-only 7,034 (bal / unbal)  [mm_*]

Outputs under data/laya_datagen/results/deepseek/daleel_laya_v2/:
  - bundle/{ds,full,mm}_{bal,unbal}_{train,val}.jsonl
  - bundle/eval_100.jsonl
  - bundle/data_manifest.json
  - daleel_laya_v2_bundle.zip
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = OUT_DIR / "bundle"
ZIP_PATH = OUT_DIR / "daleel_laya_v2_bundle.zip"

DALEEL = Path(os.environ.get("DALEEL_ROOT", Path(__file__).resolve().parents[3]))
TADQEEQ = Path(os.environ.get("TADQEEQ_ROOT", DALEEL.parent / "Wahy-Transcriber"))
DATA_DIR = DALEEL / "data"
DS_10K_PATH = TADQEEQ / "data/laya_datagen/results/deepseek/job2_mass/daleel_deepseek_10k_full.jsonl"
MM_CHUNKS_DIR = TADQEEQ / "data/laya_datagen/results/deepseek/minimax_relabel/chunks"
MM_MERGED_PATH = TADQEEQ / "data/laya_datagen/results/deepseek/minimax_relabel/minimax_7034_full.jsonl"

QUESTION_SCHEMA = {
    "relevance": {
        "type": "choice",
        "instructions": (
            "Determine whether the Islamic fatwa directly and specifically answers the user's question.\n"
            "- 'answers-it': The fatwa directly and specifically answers the question asked.\n"
            "- 'does-not-answer': The fatwa does NOT directly answer the question (touches on a related topic or is unrelated)."
        ),
        "criteria": {
            "answers-it": "The fatwa directly answers the specific question asked.",
            "does-not-answer": "The fatwa does not directly answer the question.",
        },
    }
}

AR_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
NON_AR = re.compile(r"[^\u0621-\u064A0-9\s]+")


def norm_ar(text: str) -> str:
    s = AR_DIAC.sub("", str(text or ""))
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = NON_AR.sub(" ", s)
    return " ".join(s.split())


def make_canonical(
    *,
    row_id: str,
    question_id: str,
    source_pool: str,
    query: str,
    scholar: str,
    title: str,
    answer: str,
    verdict: str,
    confidence: float,
    reranker_score: float,
    is_youtube: bool,
    gold_3class: str = "",
) -> Dict[str, Any]:
    v = "answers-it" if verdict == "answers-it" else "does-not-answer"
    conf = round(min(max(float(confidence), 0.55), 0.95), 4)
    other = round(1.0 - conf, 4)
    return {
        "state": {
            "user_query": query.strip(),
            "scholar": scholar.strip(),
            "fatwa_title": title.strip(),
            "fatwa_answer": answer[:3000].strip(),
        },
        "questions": QUESTION_SCHEMA,
        "gold": {
            "relevance": {
                "label": v,
                "probabilities": {
                    "answers-it": conf if v == "answers-it" else other,
                    "does-not-answer": conf if v == "does-not-answer" else other,
                },
            }
        },
        "expected": {"relevance": v},
        "metadata": {
            "id": row_id,
            "question_id": question_id,
            "source_pool": source_pool,
            "scholar": scholar.strip(),
            "is_youtube": bool(is_youtube),
            "reranker_score": round(float(reranker_score), 4),
            "gold_3class": gold_3class,
        },
    }


def load_gpt_official_clean() -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load ONLY the 2,996 clean `official` GPT-4o Mini rows that actually had non-empty answer_text."""
    df = pd.read_csv(DATA_DIR / "dataset_10k_multi_scholar.csv")
    rows: List[Dict[str, Any]] = []
    stats = Counter()
    for r in df.itertuples(index=False):
        raw_ans = getattr(r, "answer_text", "")
        ans = "" if pd.isna(raw_ans) else str(raw_ans).strip()
        if not ans:
            stats["skipped_broken_empty"] += 1
            continue
        verdict = str(getattr(r, "gpt_verdict", "")).strip().lower().replace("_", "-")
        if verdict not in ("answers-it", "does-not-answer"):
            stats["bad_verdict"] += 1
            continue
        conf = getattr(r, "gpt_confidence", 0.9)
        conf = 0.9 if pd.isna(conf) else float(conf)
        rr = getattr(r, "reranker_score", 0.0)
        rr = 0.0 if pd.isna(rr) else float(rr)
        rows.append(
            make_canonical(
                row_id=f"gpt_{r.id}",
                question_id=f"gpt_q{r.question_id}",
                source_pool="gpt4o_mini_official",
                query=str(r.question),
                scholar=str(r.scholar),
                title=str(r.title),
                answer=ans,
                verdict=verdict,
                confidence=conf,
                reranker_score=rr,
                is_youtube=False,
            )
        )
    stats["kept_official"] = len(rows)
    return rows, dict(stats)


def load_and_merge_minimax_pool() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Merge all 7 MiniMax-relabelled chunks into minimax_7034_full.jsonl and return canonical rows."""
    raw_rows = []
    seen = set()
    flips = Counter()
    for c in range(1, 8):
        p = MM_CHUNKS_DIR / f"chunk_{c:02d}_labeled.jsonl"
        assert p.exists(), f"Missing MiniMax chunk {c}: {p}"
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["id"] not in seen:
                seen.add(r["id"])
                raw_rows.append(r)
                if r["old_gpt_verdict"] != r["minimax_verdict"]:
                    flips[f"{r['old_gpt_verdict']} -> {r['minimax_verdict']}"] += 1
    raw_rows.sort(key=lambda r: r["id"])
    with MM_MERGED_PATH.open("w", encoding="utf-8") as f:
        for r in raw_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rows = [
        make_canonical(
            row_id=f"mm_{r['id']}",
            question_id=f"mm_q{r['question_id']}",
            source_pool="minimax_m31_repaired",
            query=str(r["query"]),
            scholar=str(r["scholar"]),
            title=str(r["title"]),
            answer=str(r.get("answer_text") or ""),
            verdict=str(r["minimax_verdict"]),
            confidence=float(r.get("minimax_confidence") or 0.95),
            reranker_score=float(r.get("reranker_score") or 0.0),
            is_youtube=False,
        )
        for r in raw_rows
    ]
    old_pos = sum(1 for r in raw_rows if r["old_gpt_verdict"] == "answers-it")
    new_pos = sum(1 for r in raw_rows if r["minimax_verdict"] == "answers-it")
    mm_stats = {
        "total": len(raw_rows),
        "old_gpt_pos": old_pos,
        "minimax_pos": new_pos,
        "minimax_pos_pct": round(100 * new_pos / max(1, len(raw_rows)), 1),
        "flips_vs_old_gpt": dict(flips),
    }
    return rows, mm_stats


def load_deepseek_pool() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in DS_10K_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append(
            make_canonical(
                row_id=f"ds_{r['id']}",
                question_id=str(r["question_id"]),
                source_pool="deepseek_10k",
                query=str(r["query"]),
                scholar=str(r["scholar"]),
                title=str(r["title"]),
                answer=str(r.get("answer_text") or ""),
                verdict=str(r["deepseek_verdict"]),
                confidence=float(r.get("deepseek_confidence") or 0.95),
                reranker_score=float(r.get("reranker_score") or 0.0),
                is_youtube=bool(r.get("is_youtube", False)),
            )
        )
    return rows


def load_eval_100() -> List[Dict[str, Any]]:
    df = pd.read_csv(DATA_DIR / "evaluation_candidates_100.csv")
    gold = json.loads((DATA_DIR / "evaluation_ground_truth.json").read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    for r in df.itertuples(index=False):
        iid = str(r.id)
        g3 = str(gold[iid])
        v = "answers-it" if g3 == "answers-it" else "does-not-answer"
        rows.append(
            make_canonical(
                row_id=f"eval100_{iid}",
                question_id=f"eval100_q{r.query_id}",
                source_pool="eval_100",
                query=str(r.query),
                scholar=str(r.scholar),
                title=str(r.title),
                answer="" if pd.isna(r.answer_text) else str(r.answer_text),
                verdict=v,
                confidence=0.95,
                reranker_score=0.0 if pd.isna(r.reranker_score) else float(r.reranker_score),
                is_youtube=False,
                gold_3class=g3,
            )
        )
    return rows


def split_by_question(rows: List[Dict[str, Any]], val_frac: float = 0.10, seed: int = 20261206) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    q_has_yt: Dict[str, bool] = defaultdict(bool)
    q_pool: Dict[str, str] = {}
    for r in rows:
        qid = r["metadata"]["question_id"]
        q_pool[qid] = r["metadata"]["source_pool"]
        if r["metadata"]["is_youtube"]:
            q_has_yt[qid] = True
    by_stratum: Dict[str, List[str]] = defaultdict(list)
    for qid in sorted(q_pool):
        st = f"{q_pool[qid]}::{'yt' if q_has_yt[qid] else 'wr'}"
        by_stratum[st].append(qid)

    val_qids: Set[str] = set()
    for st in sorted(by_stratum):
        qlist = list(by_stratum[st])
        rng.shuffle(qlist)
        n_val = max(1, int(round(len(qlist) * val_frac)))
        val_qids.update(qlist[:n_val])

    tr = [r for r in rows if r["metadata"]["question_id"] not in val_qids]
    va = [r for r in rows if r["metadata"]["question_id"] in val_qids]
    assert not ({r["metadata"]["question_id"] for r in tr} & {r["metadata"]["question_id"] for r in va})
    rng.shuffle(tr)
    rng.shuffle(va)
    return tr, va


def balance_hard_negatives(rows: List[Dict[str, Any]], seed: int = 20261206) -> List[Dict[str, Any]]:
    pos = [r for r in rows if r["expected"]["relevance"] == "answers-it"]
    neg = [r for r in rows if r["expected"]["relevance"] == "does-not-answer"]
    if len(neg) <= len(pos):
        out = pos + neg
        random.Random(seed).shuffle(out)
        return out

    neg_by_sch: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in neg:
        neg_by_sch[r["metadata"]["scholar"]].append(r)
    for sch in neg_by_sch:
        neg_by_sch[sch].sort(key=lambda x: -x["metadata"]["reranker_score"])

    pos_by_sch = Counter(r["metadata"]["scholar"] for r in pos)
    picked_neg: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()
    for sch, p_cnt in sorted(pos_by_sch.items()):
        quota = min(p_cnt, len(neg_by_sch[sch]))
        for r in neg_by_sch[sch][:quota]:
            picked_neg.append(r)
            used_ids.add(r["metadata"]["id"])

    if len(picked_neg) < len(pos):
        rest = [r for r in neg if r["metadata"]["id"] not in used_ids]
        rest.sort(key=lambda x: -x["metadata"]["reranker_score"])
        picked_neg.extend(rest[: len(pos) - len(picked_neg)])

    out = pos + picked_neg
    random.Random(seed).shuffle(out)
    return out


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    pos = sum(1 for r in rows if r["expected"]["relevance"] == "answers-it")
    yt = sum(1 for r in rows if r["metadata"]["is_youtube"])
    return {
        "file": path.name,
        "rows": len(rows),
        "questions": len({r["metadata"]["question_id"] for r in rows}),
        "pos": pos,
        "neg": len(rows) - pos,
        "pos_pct": round(100 * pos / max(1, len(rows)), 1),
        "youtube_rows": yt,
        "by_source_pool": dict(Counter(r["metadata"]["source_pool"] for r in rows)),
        "by_scholar": dict(Counter(r["metadata"]["scholar"] for r in rows)),
        "sha256_16": h.hexdigest()[:16],
    }


def main():
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    gpt_off, gpt_stats = load_gpt_official_clean()
    mm_rows, mm_stats = load_and_merge_minimax_pool()
    ds_rows = load_deepseek_pool()
    eval_100 = load_eval_100()

    eval100_qs = {norm_ar(r["state"]["user_query"]) for r in eval_100}
    yt_test_qs = set()
    for p in sorted(glob.glob(str(DATA_DIR / "youtube_fawzan_test_questions*.csv"))):
        df = pd.read_csv(p)
        for q in df["question"].dropna():
            yt_test_qs.add(norm_ar(q))
    forbid = eval100_qs | yt_test_qs

    gpt_clean = [r for r in gpt_off if norm_ar(r["state"]["user_query"]) not in forbid]
    mm_clean = [r for r in mm_rows if norm_ar(r["state"]["user_query"]) not in forbid]
    ds_clean = [r for r in ds_rows if norm_ar(r["state"]["user_query"]) not in forbid]
    print(f"GPT official clean : {len(gpt_clean)} | stats={gpt_stats}")
    print(f"MiniMax repaired   : {len(mm_clean)} | stats={mm_stats}")
    print(f"DeepSeek 10k       : {len(ds_clean)}")

    # Split each pool 90/10 strictly by question_id (deterministic seed=20261206 preserves ds_* identically!)
    ds_tr, ds_va = split_by_question(ds_clean, val_frac=0.10, seed=20261206)
    mm_tr, mm_va = split_by_question(mm_clean, val_frac=0.10, seed=20261206)
    gpt_tr, gpt_va = split_by_question(gpt_clean, val_frac=0.10, seed=20261206)

    # Full 3-teacher clean 20k = GPT official (2,996) + MiniMax repaired (7,034) + DeepSeek (10,000)
    full_tr = gpt_tr + mm_tr + ds_tr
    full_va = gpt_va + mm_va + ds_va
    random.Random(20261206).shuffle(full_tr)
    random.Random(20261206).shuffle(full_va)

    ds_bal_tr = balance_hard_negatives(ds_tr, seed=101)
    ds_bal_va = balance_hard_negatives(ds_va, seed=102)
    mm_bal_tr = balance_hard_negatives(mm_tr, seed=301)
    mm_bal_va = balance_hard_negatives(mm_va, seed=302)
    full_bal_tr = balance_hard_negatives(full_tr, seed=201)
    full_bal_va = balance_hard_negatives(full_va, seed=202)

    for name, tr, va in [
        ("ds_unbal", ds_tr, ds_va),
        ("ds_bal", ds_bal_tr, ds_bal_va),
        ("mm_unbal", mm_tr, mm_va),
        ("mm_bal", mm_bal_tr, mm_bal_va),
        ("full_unbal", full_tr, full_va),
        ("full_bal", full_bal_tr, full_bal_va),
    ]:
        ov = {r["metadata"]["question_id"] for r in tr} & {r["metadata"]["question_id"] for r in va}
        assert not ov, f"Question leakage in {name}: {len(ov)}"

    manifest = {
        "created": "2026-12-06",
        "version": "v2_clean_3teacher",
        "gpt_official_stats": gpt_stats,
        "minimax_relabel_stats": mm_stats,
        "dropped_test_overlap": {
            "gpt_official": len(gpt_off) - len(gpt_clean),
            "minimax": len(mm_rows) - len(mm_clean),
            "deepseek": len(ds_rows) - len(ds_clean),
        },
        "files": {
            "ds_bal_train": write_jsonl(BUNDLE_DIR / "ds_bal_train.jsonl", ds_bal_tr),
            "ds_bal_val": write_jsonl(BUNDLE_DIR / "ds_bal_val.jsonl", ds_bal_va),
            "ds_unbal_train": write_jsonl(BUNDLE_DIR / "ds_unbal_train.jsonl", ds_tr),
            "ds_unbal_val": write_jsonl(BUNDLE_DIR / "ds_unbal_val.jsonl", ds_va),
            "mm_bal_train": write_jsonl(BUNDLE_DIR / "mm_bal_train.jsonl", mm_bal_tr),
            "mm_bal_val": write_jsonl(BUNDLE_DIR / "mm_bal_val.jsonl", mm_bal_va),
            "mm_unbal_train": write_jsonl(BUNDLE_DIR / "mm_unbal_train.jsonl", mm_tr),
            "mm_unbal_val": write_jsonl(BUNDLE_DIR / "mm_unbal_val.jsonl", mm_va),
            "full_bal_train": write_jsonl(BUNDLE_DIR / "full_bal_train.jsonl", full_bal_tr),
            "full_bal_val": write_jsonl(BUNDLE_DIR / "full_bal_val.jsonl", full_bal_va),
            "full_unbal_train": write_jsonl(BUNDLE_DIR / "full_unbal_train.jsonl", full_tr),
            "full_unbal_val": write_jsonl(BUNDLE_DIR / "full_unbal_val.jsonl", full_va),
            "eval_100": write_jsonl(BUNDLE_DIR / "eval_100.jsonl", eval_100),
        },
    }
    (BUNDLE_DIR / "data_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(BUNDLE_DIR.iterdir()):
            zf.write(p, arcname=p.name)

    size_mb = ZIP_PATH.stat().st_size / (1024 ** 2)
    print(f"\nBundle ZIP created: {ZIP_PATH} ({size_mb:.2f} MB)")
    for k, v in manifest["files"].items():
        print(f"  {k:18s}: {v['rows']:5d} rows | {v['questions']:4d} qs | pos={v['pos']:4d} ({v['pos_pct']:4.1f}%) | yt={v['youtube_rows']:4d}")


if __name__ == "__main__":
    main()

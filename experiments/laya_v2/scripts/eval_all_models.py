"""Unified benchmark for M0..M8 across ALL 3 unseen gold slices:
  - Slice A: eval_100 (100 written pairs, 8 Qs, 3-class)
  - Slice B: YouTube Fawzan judge eval (55 Qs, 60 positives x2 labels + 165 easy negatives)
  - Slice C: New LLM-labeled set (96 less certain pairs checked twice; 700 pairs, 140 Qs, 3-class)
      * C1_written (400 pairs, 80 Qs)
      * C2_fawzan_yt (300 pairs, 60 Qs)

Run under: systemd-run --user --scope -p MemoryMax=6G
Resumable: skips any model whose predictions are already saved under eval_unified/preds/<id>/.
"""
from __future__ import annotations

import gc
import glob
import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

OUT_DIR = Path(__file__).resolve().parent / "eval_unified"
PREDS_DIR = OUT_DIR / "preds"
DALEEL = Path(os.environ.get("DALEEL_ROOT", Path(__file__).resolve().parents[3]))
TADQEEQ = Path(os.environ.get("TADQEEQ_ROOT", DALEEL.parent / "Wahy-Transcriber"))
DATA_DIR = DALEEL / "data"
BUNDLE_DIR = Path(__file__).resolve().parent / "bundle"
SLICE_C_PATH = Path(__file__).resolve().parent / "slice_c/slice_c_c1_c2_laya.jsonl"
HF_RESULTS_DIR = Path(__file__).resolve().parent / "hf_results"

sys.path.insert(0, str(DALEEL))
from daleel import config, corpus  # noqa: E402
from daleel.stages import judge  # noqa: E402
import laya  # noqa: E402
from laya.agent import _fix_tokenizer_config  # noqa: E402

HF_EXP_REPO = "ZenoAbderrahim/daleel-laya-v2-experiments"
SOURCE_YT = "Saleh Al-Fawzan (YouTube)"
PLAIN_YT = "Saleh Al-Fawzan"
MAX_CHARS = config.DEFAULT_MAX_CANDIDATE_CHARS
KNOWN_DUPLICATES = [
    ("لمست الأم عورة طفلها", "هل ينتقض وضوء الأم إذا مست عورة طفلها"),
    ("الاعتكاف في غير المسجد الحرام", "ما حكم الاستدلال بحديث «لا تشد الرحال»"),
    ("العقيقة تشبه الأضحية", "هل يشترط في العقيقة ما يشترط في الأضحية"),
    ("داخل دورة المياه", "هل يجوز أن تقال البسملة عند الوضوء داخل دورات المياه"),
    ("شاة واحدة عن كل من في البيت", "هل الأضحية الواحدة تكفي عن أهل البيت الواحد"),
]

MODELS = [
    {
        "id": "M0_prod_gpt_old",
        "full_name": "M0 — Production Baseline (Old GPT-4o Mini, 70% empty answers)",
        "repo": "ZenoAbderrahim/laya-multilingual-fatwa-relevance",
        "subdir": None,
    },
    {
        "id": "M1_cont_ds_bal",
        "full_name": "M1 — Continual FT from M0 + DeepSeek 10k (Balanced)",
        "repo": HF_EXP_REPO,
        "subdir": "runs/M1_cont_ds_bal",
    },
    {
        "id": "M2_cont_ds_unbal",
        "full_name": "M2 — Continual FT from M0 + DeepSeek 10k (Unbalanced)",
        "repo": HF_EXP_REPO,
        "subdir": "runs/M2_cont_ds_unbal",
    },
    {
        "id": "M3_base_ds_bal",
        "full_name": "M3 — Base Laya + DeepSeek 10k (Balanced)",
        "repo": HF_EXP_REPO,
        "subdir": "runs/M3_base_ds_bal",
    },
    {
        "id": "M4_base_ds_unbal",
        "full_name": "M4 — Base Laya + DeepSeek 10k (Unbalanced)",
        "repo": HF_EXP_REPO,
        "subdir": "runs/M4_base_ds_unbal",
    },
    {
        "id": "M5_base_full_bal",
        "full_name": "M5 — Base Laya + Clean 3-Teacher 20k: GPT+MiniMax+DeepSeek (Balanced)",
        "repo": HF_EXP_REPO,
        "subdir": "runs/M5_base_full_bal",
    },
    {
        "id": "M6_base_full_unbal",
        "full_name": "M6 — Base Laya + Clean 3-Teacher 20k: GPT+MiniMax+DeepSeek (Unbalanced)",
        "repo": HF_EXP_REPO,
        "subdir": "runs/M6_base_full_unbal",
    },
    {
        "id": "M7_base_mm_bal",
        "full_name": "M7 — Base Laya + MiniMax-M3.1 7k Written-Only (Balanced)",
        "repo": HF_EXP_REPO,
        "subdir": "runs/M7_base_mm_bal",
    },
    {
        "id": "M8_base_mm_unbal",
        "full_name": "M8 — Base Laya + MiniMax-M3.1 7k Written-Only (Unbalanced)",
        "repo": HF_EXP_REPO,
        "subdir": "runs/M8_base_mm_unbal",
    },
]


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def build_or_load_slice_b(device: str) -> List[Dict[str, Any]]:
    cache_path = OUT_DIR / "slice_b_pairs.jsonl"
    if cache_path.exists():
        return [json.loads(l) for l in cache_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    print("[slice_b] Building exact 55-question YouTube judge benchmark (eval_youtube_judge.py spec)...", flush=True)
    q_files = sorted(glob.glob(str(DATA_DIR / "youtube_fawzan_test_questions*.csv")))
    qs = pd.concat([pd.read_csv(p) for p in q_files], ignore_index=True)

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
    df["vid"] = df["links"].fillna("").astype(str).str.extract(r"v=([\w-]{11})")[0]
    row_of = {v: i for i, v in zip(df.index, df["vid"]) if isinstance(v, str)}

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(config.EMBEDDER_MODEL_NAME, device=device)
    embedder.max_seq_length = config.EMBEDDER_MAX_SEQ_LENGTH
    qv = embedder.encode(qs["question"].tolist(), convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False).cpu().float()
    del embedder
    free_gpu()

    sims = qv @ emb.T
    items = []
    for k, q in enumerate(qs.itertuples()):
        exp = int(row_of[q.expected_video_id])
        dups = [
            int(i)
            for qsub, tsub in KNOWN_DUPLICATES
            if qsub in q.question
            for i in df.index[(df["source"] == SOURCE_YT) & df["title"].str.contains(tsub, regex=False)]
        ]
        items.append({"q_idx": k, "question": q.question, "expected": exp, "dups": dups})

    rng = random.Random(0)
    expected_rows = [it["expected"] for it in items]
    pairs: List[Dict[str, Any]] = []
    pid = 1
    for k, it in enumerate(items):
        q = it["question"]
        for i in [it["expected"], *it["dups"]]:
            for label, scholar in (("app_label", SOURCE_YT), ("plain_label", PLAIN_YT)):
                pairs.append({
                    "id": f"sb_{pid:04d}",
                    "q_idx": k,
                    "row": i,
                    "kind": "positive",
                    "label_variant": label,
                    "gold": "answers-it",
                    "state": {
                        "user_query": q,
                        "scholar": scholar,
                        "fatwa_title": str(df.at[i, "title"]).strip(),
                        "fatwa_answer": str(df.at[i, "answer"])[:MAX_CHARS].strip(),
                    },
                })
                pid += 1
        near = set(torch.argsort(sims[k][torch.as_tensor(expected_rows)], descending=True)[:10].tolist())
        others = [j for j, _ in enumerate(expected_rows) if j != k and j not in near]
        for j in rng.sample(others, min(3, len(others))):
            r_idx = expected_rows[j]
            pairs.append({
                "id": f"sb_{pid:04d}",
                "q_idx": k,
                "row": r_idx,
                "kind": "easy_negative",
                "label_variant": "app_label",
                "gold": "does-not-answer",
                "state": {
                    "user_query": q,
                    "scholar": SOURCE_YT,
                    "fatwa_title": str(df.at[r_idx, "title"]).strip(),
                    "fatwa_answer": str(df.at[r_idx, "answer"])[:MAX_CHARS].strip(),
                },
            })
            pid += 1

    with cache_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[slice_b] built {len(pairs)} evaluation calls across {len(items)} questions", flush=True)
    return pairs


def predict_rows(agent, rows: List[Dict[str, Any]], is_laya_fmt: bool) -> List[Dict[str, Any]]:
    preds = []
    for r in rows:
        t0 = time.perf_counter()
        state = r["state"]
        questions = r["questions"] if is_laya_fmt else judge.LAYA_QUESTION_SCHEMA
        res = agent.predict(state, questions)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ans = res.get("answers", {}).get("relevance", {})
        probs = ans.get("probabilities") or {}
        p_pos = float(probs.get("answers-it", 1.0 if ans.get("choice") == "answers-it" else 0.0))
        if is_laya_fmt:
            meta = r.get("metadata") or {}
            preds.append({
                "id": meta.get("id"),
                "bucket": meta.get("bucket", meta.get("source_pool", "")),
                "question_id": meta.get("question_id"),
                "scholar": meta.get("scholar", state.get("scholar", "")),
                "is_youtube": bool(meta.get("is_youtube", False)),
                "gold": r["expected"]["relevance"],
                "gold_3class": meta.get("gold_3class", ""),
                "pred": ans.get("choice", "does-not-answer"),
                "p_pos": round(p_pos, 5),
                "latency_ms": round(dt_ms, 2),
            })
        else:
            preds.append({
                "id": r["id"],
                "q_idx": r["q_idx"],
                "row": r["row"],
                "kind": r["kind"],
                "label_variant": r["label_variant"],
                "gold": r["gold"],
                "pred": ans.get("choice", "does-not-answer"),
                "p_pos": round(p_pos, 5),
                "latency_ms": round(dt_ms, 2),
            })
    return preds


def eval_binary(preds: List[Dict[str, Any]], thr: float | None = None) -> Dict[str, Any]:
    yt = [1 if r["gold"] == "answers-it" else 0 for r in preds]
    pr = [float(r["p_pos"]) for r in preds]
    if thr is None:
        yp = [1 if r["pred"] == "answers-it" else 0 for r in preds]
    else:
        yp = [1 if p >= thr else 0 for p in pr]
    tp = sum(a == 1 and b == 1 for a, b in zip(yt, yp))
    tn = sum(a == 0 and b == 0 for a, b in zip(yt, yp))
    fp = sum(a == 0 and b == 1 for a, b in zip(yt, yp))
    fn = sum(a == 1 and b == 0 for a, b in zip(yt, yp))
    n = len(yt)
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    spec = tn / max(1, tn + fp)
    npv = tn / max(1, tn + fn)
    f1p = 2 * rec * prec / max(1e-9, rec + prec)
    f1n = 2 * spec * npv / max(1e-9, spec + npv)
    mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    auc = float(roc_auc_score(yt, pr)) if len(set(yt)) == 2 else None
    ap = float(average_precision_score(yt, pr)) if len(set(yt)) == 2 else None
    brier = float(brier_score_loss(yt, pr))
    out = {
        "n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round((tp + tn) / max(1, n), 4),
        "macro_f1": round(mf1, 4),
        "pos_recall": round(rec, 4),
        "pos_precision": round(prec, 4),
        "pos_f1": round(f1p, 4),
        "neg_specificity": round(spec, 4),
        "neg_npv": round(npv, 4),
        "neg_f1": round(f1n, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "pr_auc": round(ap, 4) if ap is not None else None,
        "brier": round(brier, 4),
    }
    g3s = {r.get("gold_3class", "") for r in preds if r.get("gold_3class")}
    if g3s:
        out["by_3class"] = {}
        for c in sorted(g3s):
            sub_idx = [i for i, r in enumerate(preds) if r.get("gold_3class") == c]
            ok = sum(1 for i in sub_idx if yt[i] == yp[i])
            out["by_3class"][c] = {"ok": ok, "n": len(sub_idx), "rate": round(ok / max(1, len(sub_idx)), 4)}
    return out


def sweep_best(preds: List[Dict[str, Any]]) -> Dict[str, Any]:
    best = None
    for step in range(10, 91, 2):
        thr = step / 100.0
        m = eval_binary(preds, thr=thr)
        m["threshold"] = round(thr, 2)
        if best is None or (m["macro_f1"], m["accuracy"]) > (best["macro_f1"], best["accuracy"]):
            best = m
    return best


def get_val_threshold(model_id: str) -> float:
    vp_path = HF_RESULTS_DIR / model_id / "val_predictions.jsonl"
    if not vp_path.exists():
        return 0.50
    vp = [json.loads(l) for l in vp_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return sweep_best(vp)["threshold"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[eval_all] device={device}", flush=True)

    slice_a = [json.loads(l) for l in (BUNDLE_DIR / "eval_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    slice_b = build_or_load_slice_b(device)
    slice_c = [json.loads(l) for l in SLICE_C_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[eval_all] loaded Slice A={len(slice_a)}, Slice B={len(slice_b)}, Slice C={len(slice_c)}", flush=True)

    # Run inference for each model (resumable; uses a fresh temp download dir cleaned right after)
    for m in MODELS:
        mid = m["id"]
        mdir_out = PREDS_DIR / mid
        mdir_out.mkdir(parents=True, exist_ok=True)
        pa, pb, pc = mdir_out / "slice_a.jsonl", mdir_out / "slice_b.jsonl", mdir_out / "slice_c.jsonl"
        if pa.exists() and pb.exists() and pc.exists():
            print(f"[eval_all] SKIP {mid} (predictions already cached)", flush=True)
            continue

        t0 = time.time()
        print(f"\n[eval_all] Loading {mid} ({m['full_name']})...", flush=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"laya_{mid}_"))
        try:
            if m["subdir"]:
                dl_root = Path(
                    snapshot_download(
                        m["repo"],
                        allow_patterns=f"{m['subdir']}/*",
                        local_dir=str(tmp_dir),
                    )
                )
                model_path = dl_root / m["subdir"]
            else:
                model_path = Path(snapshot_download(m["repo"], local_dir=str(tmp_dir)))

            _fix_tokenizer_config(str(model_path))
            agent = laya.Agent(str(model_path), device=device)

            preds_a = predict_rows(agent, slice_a, is_laya_fmt=True)
            preds_b = predict_rows(agent, slice_b, is_laya_fmt=False)
            preds_c = predict_rows(agent, slice_c, is_laya_fmt=True)

            del agent
            free_gpu()

            for pth, plist in ((pa, preds_a), (pb, preds_b), (pc, preds_c)):
                with pth.open("w", encoding="utf-8") as f:
                    for x in plist:
                        f.write(json.dumps(x, ensure_ascii=False) + "\n")
            print(f"[eval_all] DONE {mid} in {time.time() - t0:.1f}s", flush=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Aggregate complete metrics across all 9 models
    report: Dict[str, Any] = {"created": "2026-12-07", "models": {}}
    for m in MODELS:
        mid = m["id"]
        mdir_out = PREDS_DIR / mid
        pa = [json.loads(l) for l in (mdir_out / "slice_a.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pb = [json.loads(l) for l in (mdir_out / "slice_b.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pc = [json.loads(l) for l in (mdir_out / "slice_c.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pc1 = [r for r in pc if r["bucket"] == "C1_written"]
        pc2 = [r for r in pc if r["bucket"] == "C2_fawzan_yt"]

        val_thr = get_val_threshold(mid)

        # Slice B breakdown
        sb_pos_app = [r for r in pb if r["kind"] == "positive" and r["label_variant"] == "app_label"]
        sb_pos_pln = [r for r in pb if r["kind"] == "positive" and r["label_variant"] == "plain_label"]
        sb_neg = [r for r in pb if r["kind"] == "easy_negative"]
        # Disagreements between app_label and plain_label on the same (q_idx, row)
        app_map = {(r["q_idx"], r["row"]): r["pred"] for r in sb_pos_app}
        pln_map = {(r["q_idx"], r["row"]): r["pred"] for r in sb_pos_pln}
        disagree = sum(1 for k in app_map if app_map[k] != pln_map.get(k))
        sb_app_all = sb_pos_app + sb_neg

        report["models"][mid] = {
            "id": mid,
            "full_name": m["full_name"],
            "val_thr": val_thr,
            "median_ms": round(float(np.median([r["latency_ms"] for r in pc])), 2),
            "slice_a": {
                "at_050": eval_binary(pa),
                "at_035": eval_binary(pa, thr=0.35),
                "at_val_thr": eval_binary(pa, thr=val_thr),
                "oracle": sweep_best(pa),
            },
            "slice_b": {
                "pos_app_ok": sum(r["pred"] == "answers-it" for r in sb_pos_app),
                "pos_app_n": len(sb_pos_app),
                "pos_app_at_035": sum(r["p_pos"] >= 0.35 for r in sb_pos_app),
                "pos_plain_ok": sum(r["pred"] == "answers-it" for r in sb_pos_pln),
                "pos_plain_n": len(sb_pos_pln),
                "easy_neg_fp": sum(r["pred"] == "answers-it" for r in sb_neg),
                "easy_neg_fp_at_035": sum(r["p_pos"] >= 0.35 for r in sb_neg),
                "easy_neg_n": len(sb_neg),
                "label_disagreements": disagree,
                "roc_auc": eval_binary(sb_app_all)["roc_auc"],
            },
            "slice_c_all": {
                "at_050": eval_binary(pc),
                "at_035": eval_binary(pc, thr=0.35),
                "at_val_thr": eval_binary(pc, thr=val_thr),
                "oracle": sweep_best(pc),
            },
            "slice_c1_written": {
                "at_050": eval_binary(pc1),
                "at_035": eval_binary(pc1, thr=0.35),
                "at_val_thr": eval_binary(pc1, thr=val_thr),
                "oracle": sweep_best(pc1),
            },
            "slice_c2_yt": {
                "at_050": eval_binary(pc2),
                "at_035": eval_binary(pc2, thr=0.35),
                "at_val_thr": eval_binary(pc2, thr=val_thr),
                "oracle": sweep_best(pc2),
            },
        }

    (OUT_DIR / "unified_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[eval_all] SAVED unified report -> {OUT_DIR / 'unified_report.json'}", flush=True)


if __name__ == "__main__":
    main()

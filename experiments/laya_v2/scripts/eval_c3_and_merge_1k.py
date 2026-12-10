"""Evaluate all 9 models (M0..M8) on C3 (300 brand-new unseen Aziz Farhan Al-Anazi YouTube pairs,
200 MSA + 100 conversational), reusing cached Slice A/B/C1/C2 predictions to produce the complete
1,000-pair Slice C + overall unified report.

Run under: systemd-run --user --scope -p MemoryMax=6G
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "eval_unified"
PREDS_DIR = OUT_DIR / "preds"
SLICE_C3_PATH = ROOT / "slice_c/slice_c_c3_laya.jsonl"
DALEEL = Path(os.environ.get("DALEEL_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(DALEEL))
import laya  # noqa: E402
from laya.agent import _fix_tokenizer_config  # noqa: E402

from eval_all_models import MODELS, eval_binary, free_gpu, get_val_threshold, sweep_best  # noqa: E402


def predict_c3(agent, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    preds = []
    for r in rows:
        t0 = time.perf_counter()
        res = agent.predict(r["state"], r["questions"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ans = res.get("answers", {}).get("relevance", {})
        probs = ans.get("probabilities") or {}
        p_pos = float(probs.get("answers-it", 1.0 if ans.get("choice") == "answers-it" else 0.0))
        meta = r.get("metadata") or {}
        preds.append({
            "id": meta.get("id"),
            "bucket": "C3_anazi_yt",
            "style": meta.get("style", ""),
            "question_id": meta.get("question_id"),
            "scholar": meta.get("scholar", r["state"].get("scholar", "")),
            "is_youtube": True,
            "gold": r["expected"]["relevance"],
            "gold_3class": meta.get("gold_3class", ""),
            "pred": ans.get("choice", "does-not-answer"),
            "p_pos": round(p_pos, 5),
            "latency_ms": round(dt_ms, 2),
        })
    return preds


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    c3_rows = [json.loads(l) for l in SLICE_C3_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[eval_c3] device={device} | C3 rows={len(c3_rows)}", flush=True)

    for m in MODELS:
        mid = m["id"]
        mdir_out = PREDS_DIR / mid
        mdir_out.mkdir(parents=True, exist_ok=True)
        pc3 = mdir_out / "slice_c3.jsonl"
        if pc3.exists():
            print(f"[eval_c3] SKIP {mid} (slice_c3.jsonl cached)", flush=True)
            continue

        t0 = time.time()
        print(f"\n[eval_c3] Loading {mid} ({m['full_name']})...", flush=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"laya_c3_{mid}_"))
        try:
            if m["subdir"]:
                dl_root = Path(snapshot_download(m["repo"], allow_patterns=f"{m['subdir']}/*", local_dir=str(tmp_dir)))
                model_path = dl_root / m["subdir"]
            else:
                model_path = Path(snapshot_download(m["repo"], local_dir=str(tmp_dir)))

            _fix_tokenizer_config(str(model_path))
            agent = laya.Agent(str(model_path), device=device)
            preds = predict_c3(agent, c3_rows)
            del agent
            free_gpu()

            with pc3.open("w", encoding="utf-8") as f:
                for x in preds:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
            print(f"[eval_c3] DONE {mid} in {time.time() - t0:.1f}s", flush=True)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Merge with existing unified_report.json to build unified_report_1k.json
    prev = json.loads((OUT_DIR / "unified_report.json").read_text(encoding="utf-8"))
    report: Dict[str, Any] = {"created": "2026-12-08", "models": {}}

    for m in MODELS:
        mid = m["id"]
        mdir_out = PREDS_DIR / mid
        pc12 = [json.loads(l) for l in (mdir_out / "slice_c.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pc3 = [json.loads(l) for l in (mdir_out / "slice_c3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        pc_1k = pc12 + pc3
        pc3_msa = [r for r in pc3 if r["style"] == "msa"]
        pc3_conv = [r for r in pc3 if r["style"] == "conversational"]
        val_thr = get_val_threshold(mid)

        def _pack(rows):
            return {
                "at_050": eval_binary(rows),
                "at_035": eval_binary(rows, thr=0.35),
                "at_030": eval_binary(rows, thr=0.30),
                "at_val_thr": eval_binary(rows, thr=val_thr),
                "oracle": sweep_best(rows),
            }

        entry = dict(prev["models"][mid])
        entry["slice_c3_anazi_yt"] = _pack(pc3)
        entry["slice_c3_msa"] = _pack(pc3_msa)
        entry["slice_c3_conv"] = _pack(pc3_conv)
        entry["slice_c_1000"] = _pack(pc_1k)
        report["models"][mid] = entry

    out_path = OUT_DIR / "unified_report_1k.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[eval_c3] SAVED complete 1,000-pair unified report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

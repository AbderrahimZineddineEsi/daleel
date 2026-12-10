"""Step 3 of Job 2 mass datagen: label one 1,000-pair chunk with DeepSeek thinking ON.

Saves every response immediately to chunks/chunk_XX_responses.jsonl so any
interruption resumes cleanly, auto-retries any dropped IDs, and prints a full
chunk quality + telemetry summary.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import api  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = OUT_DIR / "chunks"

SYS_PROMPT = (
    "You are an expert Islamic fatwa relevance evaluation judge.\n"
    "Classify whether each provided Islamic fatwa directly and specifically answers the user's question.\n"
    "For each item, return ONLY ONE of the following two verdicts:\n"
    "1. 'answers-it': The fatwa directly and specifically answers the specific question asked.\n"
    "2. 'does-not-answer': The fatwa does NOT directly answer the question (including when it only touches on a related topic without directly answering, or is unrelated).\n\n"
    "Return JSON only (no extra text outside the JSON object), copying each item's exact numeric id:\n"
    '{"results":[{"id":"<item_id>","verdict":"answers-it|does-not-answer","confidence":0.95,"explanation":"brief Arabic explanation"}]}'
)


def norm_verdict(v: Any) -> str:
    s = str(v or "").lower().replace("_", "-").strip()
    if s in ("answers-it", "answers", "yes", "answer"):
        return "answers-it"
    return "does-not-answer"


def build_batches(rows: List[Dict[str, Any]], batch_size: int) -> List[Tuple[str, str, str]]:
    items: List[Tuple[str, str, str]] = []
    for i in range(0, len(rows), batch_size):
        sub = rows[i : i + batch_size]
        parts = []
        for r in sub:
            ans = (r.get("answer_text") or "")[:3000]
            parts.append(
                f"## Item {r['id']}\n"
                f"User Question: {r['query']}\n"
                f"Scholar: {r['scholar']}\n"
                f"Fatwa Title: {r['title']}\n"
                f"Fatwa Answer: {ans}"
            )
        usr = "\n\n---\n\n".join(parts) + f"\n\nClassify all {len(sub)} items above. Return one entry per id."
        items.append((f"b{i // batch_size:03d}", SYS_PROMPT, usr))
    return items


def parse_preds(rows: List[Dict[str, Any]], batch_size: int, saved: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Parse predictions strictly scoped to each batch's own expected IDs (prevents cross-batch overwrite)."""
    preds: Dict[str, Dict[str, Any]] = {}

    def _entry(it: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "verdict": norm_verdict(it.get("verdict")),
            "confidence": round(float(it.get("confidence") or 0.0), 4),
            "explanation": str(it.get("explanation") or "").strip(),
        }

    # 1. Batch responses, strictly matched to their own batch IDs
    for i in range(0, len(rows), batch_size):
        bkey = f"b{i // batch_size:03d}"
        rec = saved.get(bkey)
        if not rec:
            continue
        exp_ids = [str(r["id"]) for r in rows[i : i + batch_size]]
        exp_set = set(exp_ids)
        data = rec.get("data") or {}
        arr = data.get("results") if isinstance(data, dict) else None
        if arr is None and isinstance(data, dict) and "verdict" in data:
            arr = [data]
        if not arr:
            continue

        matched_exact = {}
        for it in arr:
            raw_id = "".join(ch for ch in str(it.get("id", "")) if ch.isdigit())
            if raw_id in exp_set:
                matched_exact[raw_id] = _entry(it)

        if matched_exact:
            preds.update(matched_exact)
        elif len(arr) == len(exp_ids):
            # Model used local 1..N numbering instead of global IDs -> map positionally safely
            got_nums = ["".join(ch for ch in str(it.get("id", "")) if ch.isdigit()) for it in arr]
            if got_nums == [str(k) for k in range(1, len(exp_ids) + 1)]:
                for eid, it in zip(exp_ids, arr):
                    preds[eid] = _entry(it)

    # 2. Single-item retry responses override using the exact record key `single_<id>`
    valid_ids = {str(r["id"]) for r in rows}
    for k, rec in saved.items():
        if not k.startswith("single_"):
            continue
        iid = k[len("single_") :]
        if iid not in valid_ids:
            continue
        data = rec.get("data") or {}
        arr = data.get("results") if isinstance(data, dict) else None
        if arr is None and isinstance(data, dict) and "verdict" in data:
            arr = [data]
        if arr:
            preds[iid] = _entry(arr[0])

    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, required=True, help="Chunk number 1..10")
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    host = urlparse(api.BASE_URL).hostname
    try:
        socket.getaddrinfo(host, 443)
    except OSError as e:
        print(f"Cannot resolve {host}: {e}", file=sys.stderr)
        sys.exit(1)

    cnum = args.chunk
    cand_path = CHUNKS_DIR / f"chunk_{cnum:02d}_candidates.jsonl"
    resp_path = CHUNKS_DIR / f"chunk_{cnum:02d}_responses.jsonl"
    calls_log = CHUNKS_DIR / f"chunk_{cnum:02d}_calls.jsonl"
    out_labeled = CHUNKS_DIR / f"chunk_{cnum:02d}_labeled.jsonl"
    out_summary = CHUNKS_DIR / f"chunk_{cnum:02d}_summary.json"
    tag = f"job2_ch{cnum:02d}"

    rows = [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = build_batches(rows, args.batch_size)
    print(f"[{tag}] loaded {len(rows)} pairs -> {len(items)} batches of {args.batch_size} @ w={args.workers}", flush=True)

    t0 = time.time()
    _, wm = api.run_wave(
        tag,
        items,
        resp_path,
        think=True,
        workers=args.workers,
        max_tokens=16384,
        temperature=0.0,
        expect_json=True,
        keep_reasoning=False,  # keep full raw/usage/tf_metrics; drop multi-KB CoT text across 10k to keep disk clean
        log_path=calls_log,
        progress_every=20,
    )

    saved = api.load_saved(resp_path)
    preds = parse_preds(rows, args.batch_size, saved)

    # Auto-retry any missing IDs individually (up to 2 passes)
    for retry_pass in range(2):
        missing = [r for r in rows if str(r["id"]) not in preds]
        if not missing:
            break
        print(f"[{tag}] retry pass {retry_pass + 1}: {len(missing)} missing items", flush=True)
        m_items = [
            (
                f"single_{r['id']}",
                SYS_PROMPT,
                f"## Item {r['id']}\nUser Question: {r['query']}\nScholar: {r['scholar']}\n"
                f"Fatwa Title: {r['title']}\nFatwa Answer: {(r.get('answer_text') or '')[:3000]}\n\n"
                "Classify this 1 item.",
            )
            for r in missing
        ]
        api.run_wave(
            f"{tag}_retry{retry_pass + 1}",
            m_items,
            resp_path,
            think=True,
            workers=min(3, args.workers),
            max_tokens=8192,
            temperature=0.0,
            expect_json=True,
            keep_reasoning=False,
            log_path=calls_log,
            progress_every=max(1, min(10, len(m_items))),
        )
        saved = api.load_saved(resp_path)
        preds = parse_preds(rows, args.batch_size, saved)

    # Write cleanly merged chunk JSONL
    labeled_rows = []
    for r in rows:
        iid = str(r["id"])
        if iid not in preds:
            continue
        p = preds[iid]
        labeled_rows.append({
            **r,
            "deepseek_verdict": p["verdict"],
            "deepseek_confidence": p["confidence"],
            "deepseek_explanation": p["explanation"],
        })

    with out_labeled.open("w", encoding="utf-8") as f:
        for lr in labeled_rows:
            f.write(json.dumps(lr, ensure_ascii=False) + "\n")

    # Compute rich telemetry + class stats
    recs = list(saved.values())
    tot_in = sum(r.get("in", 0) for r in recs)
    tot_out = sum(r.get("out", 0) for r in recs)
    tot_cached = sum(r.get("cached", 0) for r in recs)
    tot_rl = sum(r.get("rate_limits", 0) for r in recs)
    lats = sorted(r.get("s", 0.0) for r in recs)
    if wm.get("calls_todo", 0) > 0:
        wall_s = round(time.time() - t0, 1)
    else:
        ts_s = [r["t_start"] for r in recs if "t_start" in r]
        ts_e = [r["t_end"] for r in recs if "t_end" in r]
        wall_s = round(max(ts_e) - min(ts_s), 1) if ts_s and ts_e else round(sum(lats) / max(1, args.workers), 1)

    pos_all = sum(1 for lr in labeled_rows if lr["deepseek_verdict"] == "answers-it")
    yt_rows = [lr for lr in labeled_rows if lr["is_youtube"]]
    wr_rows = [lr for lr in labeled_rows if not lr["is_youtube"]]
    yt_pos = sum(1 for lr in yt_rows if lr["deepseek_verdict"] == "answers-it")
    wr_pos = sum(1 for lr in wr_rows if lr["deepseek_verdict"] == "answers-it")

    by_sch = {}
    for sch in sorted({lr["scholar"] for lr in labeled_rows}):
        sub = [lr for lr in labeled_rows if lr["scholar"] == sch]
        sp = sum(1 for lr in sub if lr["deepseek_verdict"] == "answers-it")
        by_sch[sch] = {"n": len(sub), "pos": sp, "pos_pct": round(100 * sp / max(1, len(sub)), 1)}

    summary = {
        "chunk": cnum,
        "tag": tag,
        "target_n": len(rows),
        "labeled_n": len(labeled_rows),
        "missing_n": len(rows) - len(labeled_rows),
        "pos_n": pos_all,
        "neg_n": len(labeled_rows) - pos_all,
        "pos_pct": round(100 * pos_all / max(1, len(labeled_rows)), 1),
        "youtube": {"n": len(yt_rows), "pos": yt_pos, "pos_pct": round(100 * yt_pos / max(1, len(yt_rows)), 1)},
        "written": {"n": len(wr_rows), "pos": wr_pos, "pos_pct": round(100 * wr_pos / max(1, len(wr_rows)), 1)},
        "by_scholar": by_sch,
        "telemetry": {
            "calls_saved": len(recs),
            "wave_metrics": wm,
            "wall_s": wall_s,
            "mean_call_s": round(sum(lats) / max(1, len(lats)), 2),
            "median_call_s": round(lats[len(lats) // 2], 2) if lats else 0.0,
            "max_call_s": round(max(lats), 2) if lats else 0.0,
            "in_total": tot_in,
            "out_total": tot_out,
            "cached_total": tot_cached,
            "in_per_item": round(tot_in / max(1, len(labeled_rows)), 1),
            "out_per_item": round(tot_out / max(1, len(labeled_rows)), 1),
            "rate_limits": tot_rl,
            "finishes": dict(Counter(r.get("finish") for r in recs)),
            "items_per_min": round(len(labeled_rows) / max(wall_s, 1.0) * 60.0, 2),
        },
        "samples": [
            {
                "id": lr["id"],
                "scholar": lr["scholar"],
                "query": lr["query"],
                "title": lr["title"],
                "verdict": lr["deepseek_verdict"],
                "explanation": lr["deepseek_explanation"],
            }
            for lr in labeled_rows[:3]
        ],
    }
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"=== CHUNK {cnum:02d} DONE: {len(labeled_rows)}/{len(rows)} labeled | "
        f"pos={pos_all} ({summary['pos_pct']}%) [written {wr_pos}/{len(wr_rows)} ({summary['written']['pos_pct']}%), "
        f"YT {yt_pos}/{len(yt_rows)} ({summary['youtube']['pos_pct']}%)] | "
        f"wall={wall_s}s ({summary['telemetry']['items_per_min']}/min) | 429s={tot_rl} | "
        f"tok/item={summary['telemetry']['in_per_item']}/{summary['telemetry']['out_per_item']} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

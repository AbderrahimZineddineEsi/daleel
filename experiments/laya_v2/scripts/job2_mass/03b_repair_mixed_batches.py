"""Step 3b: Repair cross-question contamination from mixed 5-item batches.

Diagnostic on the 10k run + blind Gemini audit revealed that whenever a 5-item batch
mixed two questions, DeepSeek frequently anchored on the first/majority question when
judging the minority/switched question (causing rank-1 positive rate to drop from
77.2% to 1.8% when an item sat alone in slot 5).

This script identifies all 3,668 affected items (any item in a mixed 5-item batch
that was either after a question switch OR alone with count=1), groups them STRICTLY
by `question_id` (one User Question per API call -> zero cross-question bleed possible),
and re-labels them in 4 resumable chunks at w=4 with thinking ON.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import api  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
REPAIR_DIR = OUT_DIR / "repair"

SYS_SINGLE_Q = (
    "You are an expert Islamic fatwa relevance evaluation judge.\n"
    "You are given ONE user question and one or more candidate Islamic fatwas.\n"
    "For EACH candidate fatwa independently, classify whether it directly and specifically answers the user's question:\n"
    "1. 'answers-it': The fatwa directly and specifically answers the specific question asked.\n"
    "2. 'does-not-answer': The fatwa does NOT directly answer the question (including when it only touches on a related topic without directly answering, or is unrelated).\n\n"
    "Return JSON only (no extra text outside the JSON object), copying each candidate's exact numeric id:\n"
    '{"results":[{"id":"<item_id>","verdict":"answers-it|does-not-answer","confidence":0.95,"explanation":"brief Arabic explanation"}]}'
)


def norm_verdict(v: Any) -> str:
    s = str(v or "").lower().replace("_", "-").strip()
    if s in ("answers-it", "answers", "yes", "answer"):
        return "answers-it"
    return "does-not-answer"


def find_affected_groups() -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Return ordered list of (group_key, items_of_same_question) to re-label."""
    rows = [json.loads(l) for l in (OUT_DIR / "daleel_deepseek_10k_full.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    affected: List[Dict[str, Any]] = []
    for i in range(0, len(rows), 5):
        b = rows[i : i + 5]
        qc = Counter(r["question_id"] for r in b)
        first_q = b[0]["question_id"]
        for r in b:
            qid = r["question_id"]
            # Affected if: after a question switch (qid != first_q) OR alone in batch (qc == 1)
            if qid != first_q or qc[qid] == 1:
                affected.append(r)

    # Group strictly by question_id (so every single call has ONE question!)
    by_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    q_order: List[str] = []
    for r in affected:
        qid = r["question_id"]
        if qid not in by_q:
            q_order.append(qid)
        by_q[qid].append(r)

    return [(qid, by_q[qid]) for qid in q_order]


def build_call(qid: str, grp: List[Dict[str, Any]]) -> Tuple[str, str, str]:
    query = grp[0]["query"]
    parts = [f"# User Question (applies to ALL {len(grp)} candidate fatwas below)\n{query}\n"]
    for r in grp:
        ans = (r.get("answer_text") or "")[:3000]
        parts.append(
            f"## Candidate id={r['id']}\n"
            f"Scholar: {r['scholar']}\n"
            f"Fatwa Title: {r['title']}\n"
            f"Fatwa Answer: {ans}"
        )
    usr = "\n\n---\n\n".join(parts) + f"\n\nClassify all {len(grp)} candidate fatwas above against the User Question. Return one JSON entry per id."
    return (f"rep_{qid}", SYS_SINGLE_Q, usr)


def parse_repair_preds(groups: List[Tuple[str, List[Dict[str, Any]]]], saved: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    preds: Dict[str, Dict[str, Any]] = {}

    def _entry(it: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "verdict": norm_verdict(it.get("verdict")),
            "confidence": round(float(it.get("confidence") or 0.0), 4),
            "explanation": str(it.get("explanation") or "").strip(),
        }

    for qid, grp in groups:
        rec = saved.get(f"rep_{qid}")
        if not rec:
            continue
        exp_ids = [str(r["id"]) for r in grp]
        exp_set = set(exp_ids)
        data = rec.get("data") or {}
        arr = data.get("results") if isinstance(data, dict) else None
        if arr is None and isinstance(data, dict) and "verdict" in data:
            arr = [data]
        if not arr:
            continue

        matched = {}
        for it in arr:
            raw_id = "".join(ch for ch in str(it.get("id", "")) if ch.isdigit())
            if raw_id in exp_set:
                matched[raw_id] = _entry(it)
        if matched:
            preds.update(matched)
        elif len(arr) == len(exp_ids):
            for eid, it in zip(exp_ids, arr):
                preds[eid] = _entry(it)

    # Single-item fallback retries
    for k, rec in saved.items():
        if not k.startswith("single_"):
            continue
        iid = k[len("single_") :]
        data = rec.get("data") or {}
        arr = data.get("results") if isinstance(data, dict) else None
        if arr is None and isinstance(data, dict) and "verdict" in data:
            arr = [data]
        if arr:
            preds[iid] = _entry(arr[0])
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repair-chunk", type=int, required=True, help="1..4 (or 0 to apply all 4 repair chunks)")
    ap.add_argument("--n-chunks", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    REPAIR_DIR.mkdir(parents=True, exist_ok=True)
    groups = find_affected_groups()
    total_items = sum(len(g) for _, g in groups)

    if args.repair_chunk == 0:
        # Apply all completed repair chunks to chunks/chunk_XX_labeled.jsonl and report diffs
        all_preds: Dict[str, Dict[str, Any]] = {}
        rep_telemetry = []
        for rc in range(1, args.n_chunks + 1):
            sp = REPAIR_DIR / f"repair_{rc:02d}_summary.json"
            rp = REPAIR_DIR / f"repair_{rc:02d}_responses.jsonl"
            if sp.exists():
                rep_telemetry.append(json.loads(sp.read_text(encoding="utf-8")))
            if rp.exists():
                all_preds.update(parse_repair_preds(groups, api.load_saved(rp)))

        print(f"[repair-apply] loaded {len(all_preds)}/{total_items} repaired predictions", flush=True)
        flips = Counter()
        for cnum in range(1, 11):
            lp = OUT_DIR / "chunks" / f"chunk_{cnum:02d}_labeled.jsonl"
            rows = [json.loads(l) for l in lp.read_text(encoding="utf-8").splitlines() if l.strip()]
            new_rows = []
            for r in rows:
                iid = str(r["id"])
                if iid in all_preds:
                    old_v = r["deepseek_verdict"]
                    p = all_preds[iid]
                    new_v = p["verdict"]
                    if old_v != new_v:
                        flips[f"{old_v} -> {new_v}"] += 1
                    r = {
                        **r,
                        "deepseek_verdict": new_v,
                        "deepseek_confidence": p["confidence"],
                        "deepseek_explanation": p["explanation"],
                        "repaired_single_q": True,
                    }
                new_rows.append(r)
            with lp.open("w", encoding="utf-8") as f:
                for nr in new_rows:
                    f.write(json.dumps(nr, ensure_ascii=False) + "\n")

        apply_summary = {
            "total_affected": total_items,
            "total_repaired": len(all_preds),
            "flips": dict(flips),
            "repair_chunks": rep_telemetry,
        }
        (REPAIR_DIR / "repair_apply_summary.json").write_text(json.dumps(apply_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[repair-apply] DONE:", json.dumps(apply_summary, ensure_ascii=False, indent=2), flush=True)
        return

    host = urlparse(api.BASE_URL).hostname
    try:
        socket.getaddrinfo(host, 443)
    except OSError as e:
        print(f"Cannot resolve {host}: {e}", file=sys.stderr)
        sys.exit(1)

    # Slice groups cleanly into n_chunks
    rc = args.repair_chunk
    per = (len(groups) + args.n_chunks - 1) // args.n_chunks
    sub_groups = groups[(rc - 1) * per : rc * per]
    sub_items_n = sum(len(g) for _, g in sub_groups)
    calls = [build_call(qid, grp) for qid, grp in sub_groups]

    resp_path = REPAIR_DIR / f"repair_{rc:02d}_responses.jsonl"
    calls_log = REPAIR_DIR / f"repair_{rc:02d}_calls.jsonl"
    tag = f"job2_rep{rc:02d}"
    print(f"[{tag}] {len(sub_groups)} single-question calls ({sub_items_n} items) @ w={args.workers}", flush=True)

    t0 = time.time()
    _, wm = api.run_wave(
        tag,
        calls,
        resp_path,
        think=True,
        workers=args.workers,
        max_tokens=16384,
        temperature=0.0,
        expect_json=True,
        keep_reasoning=False,
        log_path=calls_log,
        progress_every=40,
    )
    saved = api.load_saved(resp_path)
    preds = parse_repair_preds(sub_groups, saved)

    # Retry any missing individual items
    missing_rows = [r for _, grp in sub_groups for r in grp if str(r["id"]) not in preds]
    if missing_rows:
        print(f"[{tag}] retrying {len(missing_rows)} missing items individually", flush=True)
        m_calls = [
            (
                f"single_{r['id']}",
                SYS_SINGLE_Q,
                f"# User Question\n{r['query']}\n\n## Candidate id={r['id']}\nScholar: {r['scholar']}\n"
                f"Fatwa Title: {r['title']}\nFatwa Answer: {(r.get('answer_text') or '')[:3000]}\n\nClassify this 1 candidate.",
            )
            for r in missing_rows
        ]
        api.run_wave(tag + "_retry", m_calls, resp_path, think=True, workers=min(3, args.workers), max_tokens=8192, keep_reasoning=False, log_path=calls_log, progress_every=5)
        saved = api.load_saved(resp_path)
        preds = parse_repair_preds(sub_groups, saved)

    wall_s = round(time.time() - t0, 1)
    recs = list(saved.values())
    old_map = {str(r["id"]): r["deepseek_verdict"] for _, grp in sub_groups for r in grp}
    flips = Counter()
    for iid, p in preds.items():
        if iid in old_map and old_map[iid] != p["verdict"]:
            flips[f"{old_map[iid]} -> {p['verdict']}"] += 1

    summ = {
        "repair_chunk": rc,
        "groups": len(sub_groups),
        "items": sub_items_n,
        "repaired": len(preds),
        "flips": dict(flips),
        "wall_s": wall_s,
        "in_total": sum(r.get("in", 0) for r in recs),
        "out_total": sum(r.get("out", 0) for r in recs),
        "rate_limits": sum(r.get("rate_limits", 0) for r in recs),
    }
    (REPAIR_DIR / f"repair_{rc:02d}_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== REPAIR {rc:02d} DONE: {len(preds)}/{sub_items_n} | flips={dict(flips)} | wall={wall_s}s | 429s={summ['rate_limits']} ===", flush=True)


if __name__ == "__main__":
    main()

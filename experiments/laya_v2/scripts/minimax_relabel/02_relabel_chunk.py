"""Step 2: Re-label one chunk (~1,005 rows) of restored Daleel rows using MiniMax-M3.1-Flash.

Hardened features:
- Strictly single-question calls (<= 5 candidates of the SAME question per call).
- Global shared 429 cooldown across all worker threads (prevents retry storms).
- Smart item-level resume (skips any candidate ID already saved from batch or single calls).
- Retries failed batches as batches (never explodes 429 failures into 1-item calls).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
from urllib.parse import urlparse

DALEEL = Path(os.environ.get("DALEEL_ROOT", Path(__file__).resolve().parents[4]))
W = Path(os.environ.get("TADQEEQ_ROOT", DALEEL.parent / "Wahy-Transcriber"))
OUT_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = OUT_DIR / "chunks"


def load_env() -> Dict[str, str]:
    env = {}
    for line in (W / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.replace("export ", "").strip()] = v.strip().strip("\"'")
    return env


ENV = load_env()
KEY = ENV["MINIMAX_API_KEY"]
MODEL = ENV["MINIMAX_MODEL"]
BASE_URL = ENV.get("DEEPSEEK_BASE_URL", "https://api.packet.ai/v1").rstrip("/")
CHAT_URL = BASE_URL + "/chat/completions"

SYS_SINGLE_Q = (
    "You are an expert Islamic fatwa relevance evaluation judge.\n"
    "You are given ONE user question and one or more candidate Islamic fatwas.\n"
    "For EACH candidate fatwa independently, classify whether it directly and specifically answers the user's question:\n"
    "1. 'answers-it': The fatwa directly and specifically answers the specific question asked.\n"
    "2. 'does-not-answer': The fatwa does NOT directly answer the question (including when it only touches on a related topic without directly answering, or is unrelated).\n\n"
    "Return JSON only (no extra text outside the JSON object), copying each candidate's exact numeric id:\n"
    '{"results":[{"id":"<item_id>","verdict":"answers-it|does-not-answer","confidence":0.95,"explanation":"brief Arabic explanation"}]}'
)

_cd_lock = threading.Lock()
_cooldown_until = 0.0


def wait_cooldown() -> None:
    while True:
        with _cd_lock:
            rem = _cooldown_until - time.time()
        if rem <= 0:
            return
        time.sleep(min(rem, 5.0))


def trigger_cooldown(sec: float) -> None:
    global _cooldown_until
    with _cd_lock:
        target = time.time() + sec
        if target > _cooldown_until:
            _cooldown_until = target


def parse_json(text: str) -> Any:
    s = re.sub(r"<think>.*?</think>", "", (text or "").strip(), flags=re.S).strip()
    if not s:
        raise ValueError("empty content")
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*([\{\[].*?[\}\]])\s*```", s, re.S)
    if m:
        return json.loads(m.group(1))
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        return json.loads(s[start : end + 1])
    raise ValueError(f"no JSON found in: {s[:160]!r}")


def norm_verdict(v: Any) -> str:
    s = str(v or "").lower().replace("_", "-").strip()
    return "answers-it" if s in ("answers-it", "answers", "yes", "answer") else "does-not-answer"


def call_minimax(
    tag: str,
    item_id: str,
    user_prompt: str,
    workers: int,
    pace_s: float = 0.0,
    max_tokens: int = 16384,
    timeout: int = 150,
    retries: int = 10,
) -> Dict[str, Any]:
    body = {
        "model": MODEL,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYS_SINGLE_Q},
            {"role": "user", "content": user_prompt},
        ],
    }
    err = None
    rl = 0
    retry_errs = []
    t_overall = time.time()

    for attempt in range(1, retries + 1):
        wait_cooldown()
        if pace_s > 0:
            time.sleep(pace_s + random.uniform(0.0, 0.5))
        t0 = time.time()
        try:
            rq = urllib.request.Request(
                CHAT_URL,
                json.dumps(body).encode("utf-8"),
                {"Authorization": "Bearer " + KEY, "Content-Type": "application/json", "User-Agent": "wahy-datagen/1.0"},
            )
            with urllib.request.urlopen(rq, timeout=timeout) as resp:
                r = json.loads(resp.read().decode("utf-8"))
            t_end = time.time()
            u = r.get("usage") or {}
            c = r["choices"][0]
            msg = c.get("message") or {}
            txt = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            data = parse_json(txt)
            return {
                "t_start": round(t0, 3),
                "t_end": round(t_end, 3),
                "tag": tag,
                "id": item_id,
                "model": r.get("model") or MODEL,
                "workers": workers,
                "s": round(t_end - t0, 2),
                "s_with_retries": round(t_end - t_overall, 2),
                "attempts": attempt,
                "rate_limits": rl,
                "retry_errs": retry_errs,
                "in": u.get("prompt_tokens") or 0,
                "out": u.get("completion_tokens") or 0,
                "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                "reason_chars": len(reasoning),
                "finish": c.get("finish_reason"),
                "tf_metrics": r.get("tf_metrics"),
                "data": data,
            }
        except urllib.error.HTTPError as e:
            ra = e.headers.get("Retry-After") if e.headers else None
            btxt = e.read().decode("utf-8", errors="replace")[:250]
            err = f"HTTP {e.code}: {btxt}"
            retry_errs.append(err)
            if e.code == 429:
                rl += 1
                base_wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else 10.0
                cd = min(60.0, max(base_wait, 8.0) * min(attempt, 4)) + random.uniform(0.5, 2.0)
                trigger_cooldown(cd)
                continue
            if e.code in (500, 502, 503, 504):
                time.sleep(min(30.0, 3.0 * attempt) + random.uniform(0.5, 1.5))
                continue
            break
        except Exception as e:
            err = repr(e)[:250]
            retry_errs.append(err)
            time.sleep(min(20.0, 2.0 * attempt) + random.uniform(0.3, 1.0))

    return {"id": item_id, "tag": tag, "workers": workers, "ok": False, "error": err, "rate_limits": rl, "retry_errs": retry_errs}


def load_saved(path: Path) -> Dict[str, Dict[str, Any]]:
    saved = {}
    if not path.exists():
        return saved
    for l in path.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if r.get("id") is not None and "data" in r:
            saved[str(r["id"])] = r
    return saved


def parse_all_saved_preds(rows: List[Dict[str, Any]], saved: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Extract all valid predictions for `rows` from batch and single saved responses."""
    valid_ids = {str(r["id"]) for r in rows}
    preds: Dict[str, Dict[str, Any]] = {}

    def _ent(it):
        return {
            "verdict": norm_verdict(it.get("verdict")),
            "confidence": round(float(it.get("confidence") or 0.0), 4),
            "explanation": str(it.get("explanation") or "").strip(),
        }

    # First pass: batch responses (matching explicit numeric IDs in valid_ids)
    for k, rec in saved.items():
        if k.startswith("single_"):
            continue
        data = rec.get("data") or {}
        arr = data.get("results") if isinstance(data, dict) else None
        if arr is None and isinstance(data, dict) and "verdict" in data:
            arr = [data]
        for it in arr or []:
            raw_id = "".join(ch for ch in str(it.get("id", "")) if ch.isdigit())
            if raw_id in valid_ids:
                preds[raw_id] = _ent(it)

    # Second pass: single-item responses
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
            preds[iid] = _ent(arr[0])

    return preds


def build_remaining_calls(rows: List[Dict[str, Any]], covered: Set[str], max_per_call: int = 5, prefix: str = "rem"):
    by_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    q_order = []
    for r in rows:
        if str(r["id"]) in covered:
            continue
        qid = str(r["question_id"])
        if qid not in by_q:
            q_order.append(qid)
        by_q[qid].append(r)

    calls = []
    for qid in q_order:
        grp = by_q[qid]
        for s in range(0, len(grp), max_per_call):
            sub = grp[s : s + max_per_call]
            bid = f"{prefix}_q{qid}_p{s // max_per_call}_{sub[0]['id']}"
            query = sub[0]["query"]
            parts = [f"# User Question (applies to ALL {len(sub)} candidate fatwas below)\n{query}\n"]
            for r in sub:
                ans = (r.get("answer_text") or "")[:3000]
                parts.append(
                    f"## Candidate id={r['id']}\n"
                    f"Scholar: {r['scholar']}\n"
                    f"Fatwa Title: {r['title']}\n"
                    f"Fatwa Answer: {ans}"
                )
            usr = "\n\n---\n\n".join(parts) + f"\n\nClassify all {len(sub)} candidate fatwas above against the User Question. Return one JSON entry per id."
            calls.append((bid, sub, usr))
    return calls


def run_wave(tag: str, todo: List[Tuple[str, List[Dict[str, Any]], str]], resp_path: Path, calls_log: Path, workers: int, pace_s: float = 0.0, progress_every: int = 10):
    t0 = time.time()
    ok = fail = rl = 0
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(call_minimax, tag, bid, usr, workers, pace_s): bid for bid, _, usr in todo}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            rl += int(res.get("rate_limits") or 0)
            with lock:
                with calls_log.open("a", encoding="utf-8") as cf:
                    log_rec = {k: v for k, v in res.items() if k != "data"}
                    log_rec["ok"] = "data" in res
                    cf.write(json.dumps(log_rec, ensure_ascii=False) + "\n")
                    cf.flush()
                if "data" in res:
                    ok += 1
                    with resp_path.open("a", encoding="utf-8") as rf:
                        rf.write(json.dumps(res, ensure_ascii=False) + "\n")
                        rf.flush()
                else:
                    fail += 1
                    print(f"  [{tag}|w={workers}] FAIL {res.get('id')}: {str(res.get('error'))[:160]}", flush=True)
            if done % progress_every == 0 or done == len(todo):
                print(f"[{tag}|w={workers}] {done}/{len(todo)} done ({ok} ok, {fail} fail, {rl} 429s) in {time.time()-t0:.1f}s", flush=True)
    wall_s = round(time.time() - t0, 1)
    n_items = sum(len(sub) for _, sub, _ in todo)
    wm = {
        "workers": workers,
        "pace_s": pace_s,
        "calls": len(todo),
        "items": n_items,
        "ok": ok,
        "fail": fail,
        "rate_limits": rl,
        "wall_s": wall_s,
        "items_per_min": round(n_items * (ok / max(1, len(todo))) / max(wall_s, 1e-6) * 60.0, 2),
    }
    print(f"=== WAVE w={workers} | {ok}/{len(todo)} ok ({n_items} items) | 429s={rl} | wall={wall_s}s | ~{wm['items_per_min']}/min ===", flush=True)
    return wm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--pace", type=float, default=0.5, help="Small per-call delay (s) to avoid burst 429s")
    ap.add_argument("--batch-size", type=int, default=12, help="Max candidates of the SAME question per call")
    args = ap.parse_args()

    host = urlparse(BASE_URL).hostname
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
    tag = f"mm_ch{cnum:02d}"

    rows = [json.loads(l) for l in cand_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    saved = load_saved(resp_path)
    preds = parse_all_saved_preds(rows, saved)
    print(f"[{tag}] {len(rows)} rows | already covered: {len(preds)} | remaining: {len(rows)-len(preds)}", flush=True)

    t0 = time.time()
    waves = []

    # Up to 3 passes of batching remaining uncovered items (never exploding large failures into 1-item calls)
    for p_idx in range(3):
        remaining_n = len(rows) - len(preds)
        if remaining_n == 0:
            break
        # Pass 1 uses args.batch_size (e.g. 12 = 1 whole question/call); pass 2 shrinks to <=5 for any omissions; <=15 -> 1
        bsize = 1 if remaining_n <= 15 else (min(5, args.batch_size) if p_idx >= 1 else args.batch_size)
        pref = "single" if bsize == 1 else f"p{p_idx}"
        todo = build_remaining_calls(rows, set(preds.keys()), max_per_call=bsize, prefix=pref)
        if bsize == 1:
            todo = [(f"single_{sub[0]['id']}", sub, usr) for _, sub, usr in todo]
        print(f"[{tag}] pass {p_idx+1}: {remaining_n} items -> {len(todo)} calls (batch<={bsize}) @ w={args.workers}", flush=True)
        wm = run_wave(tag, todo, resp_path, calls_log, workers=args.workers, pace_s=args.pace, progress_every=max(5, min(20, len(todo))))
        waves.append(wm)
        saved = load_saved(resp_path)
        preds = parse_all_saved_preds(rows, saved)

    labeled = []
    flips = Counter()
    for r in rows:
        iid = str(r["id"])
        if iid not in preds:
            continue
        p = preds[iid]
        if r["old_gpt_verdict"] != p["verdict"]:
            flips[f"{r['old_gpt_verdict']} -> {p['verdict']}"] += 1
        labeled.append({
            **r,
            "minimax_verdict": p["verdict"],
            "minimax_confidence": p["confidence"],
            "minimax_explanation": p["explanation"],
        })

    with out_labeled.open("w", encoding="utf-8") as f:
        for lr in labeled:
            f.write(json.dumps(lr, ensure_ascii=False) + "\n")

    recs = list(saved.values())
    wall_s = round(time.time() - t0, 1)
    pos_n = sum(1 for lr in labeled if lr["minimax_verdict"] == "answers-it")
    old_pos = sum(1 for lr in labeled if lr["old_gpt_verdict"] == "answers-it")
    tot_in = sum(r.get("in", 0) for r in recs)
    tot_out = sum(r.get("out", 0) for r in recs)
    tot_rl = sum(r.get("rate_limits", 0) for r in recs)
    summ = {
        "chunk": cnum,
        "workers": args.workers,
        "target_n": len(rows),
        "labeled_n": len(labeled),
        "missing_n": len(rows) - len(labeled),
        "pos_n": pos_n,
        "pos_pct": round(100 * pos_n / max(1, len(labeled)), 1),
        "old_gpt_pos_n": old_pos,
        "old_gpt_pos_pct": round(100 * old_pos / max(1, len(labeled)), 1),
        "flips_vs_old_gpt": dict(flips),
        "waves": waves,
        "wall_s": wall_s,
        "items_per_min": round(len(labeled) / max(wall_s, 1.0) * 60.0, 2),
        "in_total": tot_in,
        "out_total": tot_out,
        "rate_limits": tot_rl,
        "samples": [
            {"id": lr["id"], "scholar": lr["scholar"], "old": lr["old_gpt_verdict"], "new": lr["minimax_verdict"], "q": lr["query"][:55], "exp": lr["minimax_explanation"][:75]}
            for lr in labeled[:4]
        ],
    }
    out_summary.write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"=== MM CHUNK {cnum:02d} DONE: {len(labeled)}/{len(rows)} | pos={pos_n} ({summ['pos_pct']}%) vs old_gpt={old_pos} ({summ['old_gpt_pos_pct']}%) | "
        f"flips={dict(flips)} | wall={wall_s}s | 429s={tot_rl} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

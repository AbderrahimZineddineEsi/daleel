"""Finalize C3 (300 Al-Anazi YouTube pairs) and merge with C1+C2 (700 pairs)
into the complete 1,000-pair independent gold benchmark (Slice C).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
SHARDS_DIR = OUT_DIR / "label_shards"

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
    return " ".join(NON_AR.sub(" ", s).split())


def main():
    cands_c3 = [json.loads(l) for l in (OUT_DIR / "candidates_c3_300.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    excl_qs = set(json.loads((OUT_DIR / "exclusions.json").read_text(encoding="utf-8"))["excluded_questions"])

    lbls = {}
    for i in range(1, 7):
        for x in json.loads((SHARDS_DIR / f"labels_c3_s{i}.json").read_text(encoding="utf-8"))["labels"]:
            lbls[x["id"]] = x

    assert len(cands_c3) == 300 and len(lbls) == 300

    c3_gold, c3_laya = [], []
    q_overlap = 0
    for c in cands_c3:
        cid = c["id"]
        if norm_ar(c["query"]) in excl_qs:
            q_overlap += 1
        x = lbls[cid]
        g3 = x["label_3class"]
        assert g3 in ("answers-it", "related-only", "unrelated")
        g_bin = "answers-it" if g3 == "answers-it" else "does-not-answer"
        c3_gold.append({
            **c,
            "gold_3class": g3,
            "gold_binary": g_bin,
            "audit_status": "verified_medium" if x["confidence"] != "high" else "single_high_conf",
            "judge_reason": x["reason"],
        })
        c3_laya.append({
            "state": {
                "user_query": c["query"].strip(),
                "scholar": c["scholar"].strip(),
                "fatwa_title": c["title"].strip(),
                "fatwa_answer": c["answer_text"][:3000].strip(),
            },
            "questions": QUESTION_SCHEMA,
            "gold": {
                "relevance": {
                    "label": g_bin,
                    "probabilities": {
                        "answers-it": 0.95 if g_bin == "answers-it" else 0.05,
                        "does-not-answer": 0.05 if g_bin == "answers-it" else 0.95,
                    },
                }
            },
            "expected": {"relevance": g_bin},
            "metadata": {
                "id": cid,
                "bucket": "C3_anazi_yt",
                "style": c["style"],
                "question_id": c["question_id"],
                "source_pool": "slice_c_gold",
                "scholar": c["scholar"].strip(),
                "is_youtube": True,
                "reranker_score": c["reranker_score"],
                "gold_3class": g3,
            },
        })

    assert q_overlap == 0, f"Leakage: {q_overlap}"

    with (OUT_DIR / "slice_c_c3_gold.jsonl").open("w", encoding="utf-8") as f:
        for r in c3_gold:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT_DIR / "slice_c_c3_laya.jsonl").open("w", encoding="utf-8") as f:
        for r in c3_laya:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Merge full 1,000-pair Slice C (C1 400 + C2 300 + C3 300)
    c12_gold = [json.loads(l) for l in (OUT_DIR / "slice_c_c1_c2_gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    c12_laya = [json.loads(l) for l in (OUT_DIR / "slice_c_c1_c2_laya.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    all_gold = c12_gold + c3_gold
    all_laya = c12_laya + c3_laya
    assert len(all_gold) == 1000 and len(all_laya) == 1000

    h = hashlib.sha256()
    with (OUT_DIR / "slice_c_1000_gold.jsonl").open("w", encoding="utf-8") as f:
        for r in all_gold:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    with (OUT_DIR / "slice_c_1000_laya.jsonl").open("w", encoding="utf-8") as f:
        for r in all_laya:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _st(sub):
        c3 = Counter(r["gold_3class"] for r in sub)
        pos = c3["answers-it"]
        return {
            "n": len(sub),
            "questions": len({r["question_id"] for r in sub}),
            "answers_it": pos,
            "pos_pct": round(100 * pos / max(1, len(sub)), 1),
            "related_only": c3["related-only"],
            "unrelated": c3["unrelated"],
        }

    manifest = {
        "created": "2026-12-08",
        "status": "COMPLETE_1000_GOLD",
        "question_leakage": 0,
        "overall_1000": _st(all_gold),
        "C1_written": _st([r for r in all_gold if r["bucket"] == "C1_written"]),
        "C2_fawzan_yt": _st([r for r in all_gold if r["bucket"] == "C2_fawzan_yt"]),
        "C3_anazi_yt": {
            **_st(c3_gold),
            "by_style": {st: _st([r for r in c3_gold if r["style"] == st]) for st in ("msa", "conversational")},
        },
        "sha256_16": h.hexdigest()[:16],
    }
    (OUT_DIR / "slice_c_1000_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

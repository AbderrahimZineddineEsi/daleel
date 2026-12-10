"""Merge all 7 independent gold shards + 96 blind second-pass audits + 24 tie-breaks,
verify zero leakage against all training & test sets, and export canonical Slice C (C1+C2) gold files.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict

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

# Explicit tie-breaker rulings on the 24 binary disagreements from the 96 blind second-pass audits
TIE_BREAKS: Dict[str, tuple[str, str]] = {
    "sc_0027": ("answers-it", "Directly rules adding a 5th rakah requires sujud al-sahw after salam."),
    "sc_0076": ("answers-it", "Explicit 5-feeding threshold unambiguously settles that 2 feedings do not prohibit marriage."),
    "sc_0080": ("answers-it", "Explicit 5-feeding threshold unambiguously settles that 2 feedings do not prohibit marriage."),
    "sc_0101": ("answers-it", "General Jeddah miqat rule (intention upon passing miqat vs in Jeddah) settles the ihram point."),
    "sc_0103": ("answers-it", "Explicitly rules dual-intent travel to Jeddah requires returning to the miqat passed."),
    "sc_0146": ("related-only", "Answers Fatiha phrase only; completely omits the independent second question on iqamah."),
    "sc_0205": ("related-only", "Answers covering before non-mahrams only; omits general prayer awrah limits when alone."),
    "sc_0219": ("related-only", "Answers prayer behind grave-worshipper only; ignores separate question on tawhid books."),
    "sc_0223": ("answers-it", "Directly answers wife-tahrim expiation and divorce vs oath intent (core ruling settled)."),
    "sc_0231": ("related-only", "Covers Quran at graves only; ignores car transport and relieving oneself in cemetery."),
    "sc_0232": ("related-only", "Covers Yasin at graves only; ignores car transport and relieving oneself in cemetery."),
    "sc_0241": ("related-only", "Covers salawat in dua and acceptance only; omits when salawat is prescribed in prayer."),
    "sc_0259": ("related-only", "Condemns praying alone at home; does not address praying in congregation at home/work."),
    "sc_0297": ("related-only", "Answers sujud timing only; omits what imam must do when alerted while standing up."),
    "sc_0320": ("answers-it", "Directly refutes the claim, affirming scholars remain present until end of time."),
    "sc_0331": ("related-only", "Answers seeking Prophet's intercession only; completely omits Judgment Day conditions."),
    "sc_0333": ("related-only", "States Judgment Day intercession conditions only; omits asking Prophet for intercession."),
    "sc_0335": ("related-only", "States both intercession conditions only; omits asking Prophet for intercession."),
    "sc_0358": ("related-only", "Condemns mourning tents/banquets; does not address simple sitting vs phone condolences."),
    "sc_0461": ("answers-it", "Explicitly rules removing a wiped sock after wiping invalidates the wiping."),
    "sc_0497": ("answers-it", "Categorically forbids taking non-Muslims as friends while permitting kind outreach/gifts."),
    "sc_0535": ("answers-it", "Explicitly distinguishes religious hatred of kufr/religion from natural human affection."),
    "sc_0637": ("answers-it", "Directly rules on viewing female anchors in news broadcasts (intentional haram, unintended excused)."),
    "sc_0665": ("answers-it", "Explicitly rules a properly aged cow suffices as aqiqah for one child alone."),
}

AR_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
NON_AR = re.compile(r"[^\u0621-\u064A0-9\s]+")


def norm_ar(text: str) -> str:
    s = AR_DIAC.sub("", str(text or ""))
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return " ".join(NON_AR.sub(" ", s).split())


def main():
    cands = [json.loads(l) for l in (OUT_DIR / "candidates_c1_c2_700.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    excl = json.loads((OUT_DIR / "exclusions.json").read_text(encoding="utf-8"))
    excl_qs = set(excl["excluded_questions"])

    j1: Dict[str, Dict[str, Any]] = {}
    for i in range(1, 8):
        for x in json.loads((SHARDS_DIR / f"labels_shard_{i:02d}.json").read_text(encoding="utf-8"))["labels"]:
            j1[x["id"]] = x

    j2: Dict[str, Dict[str, Any]] = {}
    for fn in ("arbiter_p1.json", "arbiter_p2.json"):
        for x in json.loads((SHARDS_DIR / fn).read_text(encoding="utf-8"))["labels"]:
            j2[x["id"]] = x

    assert len(cands) == 700 and len(j1) == 700

    gold_rows = []
    laya_rows = []
    q_overlap = 0

    for c in cands:
        cid = c["id"]
        if norm_ar(c["query"]) in excl_qs:
            q_overlap += 1

        if cid in TIE_BREAKS:
            g3, reason = TIE_BREAKS[cid]
            audit_status = "tie_broken"
        elif cid in j2:
            # Binary agreement between J1 and J2; prefer J2's finer 3-class distinction (related-only vs unrelated)
            g3 = j2[cid]["label_3class"]
            reason = j2[cid]["reason"]
            audit_status = "double_agreed"
        else:
            g3 = j1[cid]["label_3class"]
            reason = j1[cid]["reason"]
            audit_status = "single_high_conf"

        assert g3 in ("answers-it", "related-only", "unrelated"), f"Bad label {g3} on {cid}"
        g_bin = "answers-it" if g3 == "answers-it" else "does-not-answer"

        gold_rows.append({
            **c,
            "gold_3class": g3,
            "gold_binary": g_bin,
            "audit_status": audit_status,
            "judge_reason": reason,
        })

        laya_rows.append({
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
                "bucket": c["bucket"],
                "question_id": c["question_id"],
                "source_pool": "slice_c_gold",
                "scholar": c["scholar"].strip(),
                "is_youtube": bool(c["is_youtube"]),
                "reranker_score": c["reranker_score"],
                "gold_3class": g3,
                "audit_status": audit_status,
            },
        })

    assert q_overlap == 0, f"Found {q_overlap} question overlaps with training/test!"

    gold_path = OUT_DIR / "slice_c_c1_c2_gold.jsonl"
    laya_path = OUT_DIR / "slice_c_c1_c2_laya.jsonl"

    h = hashlib.sha256()
    with gold_path.open("w", encoding="utf-8") as f:
        for r in gold_rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))

    with laya_path.open("w", encoding="utf-8") as f:
        for r in laya_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _stats(sub):
        c3 = Counter(r["gold_3class"] for r in sub)
        pos = c3["answers-it"]
        return {
            "n": len(sub),
            "questions": len({r["question_id"] for r in sub}),
            "answers_it": pos,
            "pos_pct": round(100 * pos / max(1, len(sub)), 1),
            "related_only": c3["related-only"],
            "unrelated": c3["unrelated"],
            "by_scholar": dict(Counter(r["scholar"] for r in sub)),
        }

    manifest = {
        "created": "2026-12-06",
        "status": "C1_C2_COMPLETE_AWAITING_C3",
        "judge": "Independent Frontier LLM (7-shard pass + blind 2nd-pass arbitration on all 96 medium-conf items + 24 tie-breaks)",
        "question_leakage_vs_all_prior": q_overlap,
        "audit_breakdown": dict(Counter(r["audit_status"] for r in gold_rows)),
        "overall_c1_c2": _stats(gold_rows),
        "C1_written": _stats([r for r in gold_rows if r["bucket"] == "C1_written"]),
        "C2_fawzan_yt": _stats([r for r in gold_rows if r["bucket"] == "C2_fawzan_yt"]),
        "sha256_16": h.hexdigest()[:16],
    }
    (OUT_DIR / "slice_c_c1_c2_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

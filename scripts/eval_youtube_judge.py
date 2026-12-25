"""Rate Daleel's reranker and Laya relevance judge on the YouTube fatwas, without new labels.

Ground truth: each test question was written from one YouTube fatwa that answers it (`expected_video_id`), so that
pair is a known positive; a few other YouTube fatwas answer the same question (KNOWN_DUPLICATES, checked by hand).
Easy negatives: for each question, fatwas written for OTHER questions, drawn at random after excluding the 10 most
similar to the question (so a related fatwa is never labelled negative).

Stages run one model at a time (3 GB GPU), with the app's own settings:
  1. Qwen3 embedder: top 20 within the YouTube source (per-scholar mode) and top 20 overall
  2. Mizan reranker (fp32, batch 4, max_length 2048): where the expected fatwa lands
  3. Laya judge (app's model, schema, 3000-char cut): positives (with the app's scholar label and with the plain
     scholar name), easy negatives, and the reranker's top YouTube fatwa (unlabelled, recorded)

    python scripts/eval_youtube_judge.py --questions all_questions.csv --out judge_eval.json
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from daleel import config, corpus  # noqa: E402
import daleel.retrieval  # noqa: E402,F401  (turns off the compiled mode that fails on older GPUs)
from daleel.stages import judge  # noqa: E402

SOURCE = "Saleh Al-Fawzan (YouTube)"
PLAIN = "Saleh Al-Fawzan"
POOL = config.DEFAULT_RERANK_POOL          # 20, as the app retrieves per scholar
MAX_CHARS = config.DEFAULT_MAX_CANDIDATE_CHARS
# (a words of the question, a words of another YouTube fatwa's title that answers the same question)
KNOWN_DUPLICATES = [
    ("لمست الأم عورة طفلها", "هل ينتقض وضوء الأم إذا مست عورة طفلها"),
    ("الاعتكاف في غير المسجد الحرام", "ما حكم الاستدلال بحديث «لا تشد الرحال»"),
    ("العقيقة تشبه الأضحية", "هل يشترط في العقيقة ما يشترط في الأضحية"),
    ("داخل دورة المياه", "هل يجوز أن تقال البسملة عند الوضوء داخل دورات المياه"),
    ("شاة واحدة عن كل من في البيت", "هل الأضحية الواحدة تكفي عن أهل البيت الواحد"),
]


def free_gpu() -> None:
    """Call after `del model` in the caller: a helper cannot delete the caller's reference."""
    gc.collect()
    torch.cuda.empty_cache()


def predict_halving(model, pairs, batch: int):
    """Like daleel/retrieval.py's Reranker: halve the batch on CUDA out-of-memory."""
    while True:
        try:
            return model.predict(pairs, batch_size=batch, show_progress_bar=False)
        except torch.OutOfMemoryError:
            free_gpu()
            if batch == 1:
                raise
            batch //= 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--negatives-per-question", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=config.DEFAULT_LAYA_THRESHOLD)
    a = ap.parse_args()
    t_all = time.time()

    data = ROOT / "data"
    df = pd.read_csv(data / "multi_scholar_clean.csv",
                     usecols=["fatwa_id", "source", "title", "answer", "links", "embed_text"])
    emb = torch.nn.functional.normalize(
        torch.load(data / "qwen3_06b_multi_scholar_embeddings.pt", map_location="cpu", weights_only=True).float(), dim=1)
    df, emb, extra_scholars = corpus.append_extra_datasets(data, df, emb)
    keep = df["source"].isin([*config.INCLUDED_SCHOLARS, *extra_scholars]).to_numpy()
    df, emb = df.loc[keep].reset_index(drop=True), emb[torch.as_tensor(keep)]
    df["vid"] = df["links"].fillna("").str.extract(r"v=([\w-]{11})")[0]
    yt = df.index[df["source"] == SOURCE].to_numpy()
    qs = pd.read_csv(a.questions)
    row_of = {v: i for i, v in zip(df.index, df["vid"]) if isinstance(v, str)}

    # ---- 1. retrieval ---------------------------------------------------------------------------------------------
    from sentence_transformers import CrossEncoder, SentenceTransformer
    t0 = time.time()
    embedder = SentenceTransformer(config.EMBEDDER_MODEL_NAME, device=a.device)
    embedder.max_seq_length = config.EMBEDDER_MAX_SEQ_LENGTH
    qv = embedder.encode(qs["question"].tolist(), convert_to_tensor=True, normalize_embeddings=True).cpu().float()
    del embedder
    free_gpu()
    t_embed = time.time() - t0
    sims = qv @ emb.T                                       # [Q, N]
    items = []
    for k, q in enumerate(qs.itertuples()):
        exp = row_of[q.expected_video_id]
        s = sims[k]
        yt_pool = yt[torch.argsort(s[yt], descending=True)[:POOL].numpy()]
        all_pool = torch.argsort(s, descending=True)[:POOL].numpy()
        dups = [i for qsub, tsub in KNOWN_DUPLICATES if qsub in q.question
                for i in df.index[(df["source"] == SOURCE) & df["title"].str.contains(tsub, regex=False)]]
        items.append({"question": q.question, "expected": int(exp), "dups": [int(i) for i in dups],
                      "yt_pool": yt_pool.tolist(), "all_pool": all_pool.tolist(),
                      "dense_rank_yt": int((s[yt] > s[exp]).sum()) + 1, "dense_rank_all": int((s > s[exp]).sum()) + 1})

    # ---- 2. rerank ------------------------------------------------------------------------------------------------
    t0 = time.time()
    reranker = CrossEncoder(config.RERANKER_MODEL_NAME, max_length=config.RERANKER_MAX_LENGTH, device=a.device,
                            trust_remote_code=True, config_kwargs={"reference_compile": False})
    for it in items:
        for pool, key in ((it["yt_pool"], "yt"), (it["all_pool"], "all")):
            scores = predict_halving(reranker, [[it["question"], str(df.at[i, "embed_text"])] for i in pool],
                                     config.RERANKER_SMALL_GPU_BATCH_SIZE)
            order = [pool[j] for j in sorted(range(len(pool)), key=lambda j: -scores[j])]
            it[f"rerank_{key}"] = order
            good = {it["expected"], *it["dups"]}
            it[f"rerank_rank_{key}"] = order.index(it["expected"]) + 1 if it["expected"] in order else None
            it[f"rerank_first_good_{key}"] = next((r + 1 for r, i in enumerate(order) if i in good), None)
    del reranker
    free_gpu()
    t_rerank = time.time() - t0

    # ---- 3. Laya judge --------------------------------------------------------------------------------------------
    t0 = time.time()
    agent = judge.get_laya_agent(config.DEFAULT_LAYA_MODEL, device=a.device)

    def judge(q: str, i: int, scholar: str) -> dict:
        state = {"user_query": q, "scholar": scholar, "fatwa_title": str(df.at[i, "title"]).strip(),
                 "fatwa_answer": str(df.at[i, "answer"])[:MAX_CHARS].strip()}
        ans = agent.predict(state, judge.LAYA_QUESTION_SCHEMA).get("answers", {}).get("relevance", {})
        p = (ans.get("probabilities") or {}).get("answers-it")
        choice = ("answers-it" if float(p) >= a.threshold else "does-not-answer") if p is not None else ans.get("choice")
        return {"choice": choice, "p_answers": None if p is None else round(float(p), 4)}

    rng = random.Random(0)
    expected_rows = [it["expected"] for it in items]
    rows = []
    n_calls = 0
    for k, it in enumerate(items):
        q = it["question"]
        for i in [it["expected"], *it["dups"]]:
            for label, scholar in (("app_label", SOURCE), ("plain_label", PLAIN)):
                rows.append({"q": k, "kind": "positive", "label": label, "row": i, **judge(q, i, scholar)}); n_calls += 1
        near = set(torch.argsort(sims[k][torch.as_tensor(expected_rows)], descending=True)[:10].tolist())
        others = [j for j, r in enumerate(expected_rows) if j != k and j not in near]
        for j in rng.sample(others, min(a.negatives_per_question, len(others))):
            rows.append({"q": k, "kind": "easy_negative", "label": "app_label", "row": expected_rows[j],
                         **judge(q, expected_rows[j], SOURCE)}); n_calls += 1
        top = it["rerank_yt"][0]
        if top != it["expected"] and top not in it["dups"]:
            rows.append({"q": k, "kind": "unlabelled_top1", "label": "app_label", "row": int(top), **judge(q, top, SOURCE)})
            n_calls += 1
    t_laya = time.time() - t0

    # ---- summary --------------------------------------------------------------------------------------------------
    R = pd.DataFrame(rows)
    yes = R["choice"] == "answers-it"

    def rate(mask) -> dict:
        m = R[mask]
        return {"n": int(len(m)), "answers_it": int((m["choice"] == "answers-it").sum()),
                "rate": round(float((m["choice"] == "answers-it").mean()), 3) if len(m) else None,
                "median_p": round(float(m["p_answers"].median()), 3) if len(m) else None}

    pos_app = (R["kind"] == "positive") & (R["label"] == "app_label")
    pos_plain = (R["kind"] == "positive") & (R["label"] == "plain_label")
    neg = R["kind"] == "easy_negative"
    def hit(key: str, n: int) -> float:
        return round(sum(1 for it in items if (it[key] or 99) <= n) / len(items), 3)
    summary = {
        "questions": len(items), "corpus": len(df), "youtube_fatwas": len(yt),
        "retrieval_dense": {"in_yt_pool_top20": hit("dense_rank_yt", POOL), "yt_hit@1": hit("dense_rank_yt", 1),
                            "in_overall_top20": hit("dense_rank_all", POOL)},
        "rerank_youtube_pool": {f"expected_hit@{n}": hit("rerank_rank_yt", n) for n in (1, 2, 5)}
        | {f"any_right_answer_hit@{n}": hit("rerank_first_good_yt", n) for n in (1, 2, 5)},
        "rerank_overall_pool": {f"expected_hit@{n}": hit("rerank_rank_all", n) for n in (1, 5, 20)},
        "laya_positives_app_label": rate(pos_app),
        "laya_positives_plain_label": rate(pos_plain),
        "laya_easy_negatives_said_answers": rate(neg),
        "laya_unlabelled_top1": rate(R["kind"] == "unlabelled_top1"),
        "laya_label_disagreements": int(sum(
            1 for (k, i), g in R[R["kind"] == "positive"].groupby(["q", "row"]) if g["choice"].nunique() > 1)),
        "timing_s": {"embed_queries": round(t_embed, 1), "rerank_2x20_per_q": round(t_rerank, 1),
                     "laya_calls": n_calls, "laya_total": round(t_laya, 1),
                     "laya_ms_per_call": round(1000 * t_laya / max(1, n_calls)), "all": round(time.time() - t_all, 1)},
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
    }
    misses = R[pos_app & ~yes].assign(question=lambda d: d["q"].map(lambda k: items[k]["question"]),
                                      title=lambda d: d["row"].map(lambda i: df.at[i, "title"]))
    out = {"summary": summary,
           "laya_rejected_positives": misses[["question", "title", "p_answers"]].to_dict("records"),
           "laya_accepted_easy_negatives": R[neg & yes].assign(
               question=lambda d: d["q"].map(lambda k: items[k]["question"]),
               title=lambda d: d["row"].map(lambda i: df.at[i, "title"]))[["question", "title", "p_answers"]].to_dict("records"),
           "items": [{k: v for k, v in it.items() if k not in ("yt_pool", "all_pool", "rerank_yt", "rerank_all")} for it in items],
           "judgements": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=int))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

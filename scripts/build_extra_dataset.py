"""Build a Daleel extra dataset from Tadqeeq's YouTube fatwa output and embed it.

Input: a fatwas.jsonl written by Tadqeeq's youtube_fatwas/scripts/run_tadqeeq.py, one row per video with
`title`, `url` and `answer_tadqeeq` (the transcript with the quotes Laya confirmed replaced by their canonical
text; `group`, when there is one, e.g. an archive.org ZIP's topic, becomes the row's categories), or a passages.jsonl from Tadqeeq's youtube_fatwas/kaggle/slice_lectures.py, where a long video (a lecture)
is cut into passages: rows with `part`, `parts`, `start_s` (and a url that opens the video there). A passage's title
is the lecture's, so passages skip the title/answer mismatch check. Output, in data/extra/<name>/ (loaded by
daleel/corpus.py's append_extra_datasets):

    clean.csv       the main corpus's schema: fatwa_id, source, title, question, answer, links, categories,
                    embed_text, embed_token_count, truncated   (question = title, for display),
                    title_answer_sim, title_mismatch, and part, parts, start_s when there are passages
    embeddings.pt   [N, 1024] float32, Qwen3-Embedding-0.6B, max_seq_length 1024, normalized: the same
                    recipe as notebooks/02_build_embeddings_kaggle.ipynb
    metadata.json   model, counts, timings, device and peak VRAM

Usage:
    python scripts/build_extra_dataset.py --input ../path/fatwas.jsonl --name fawzan_youtube \
        --source "Saleh Al-Fawzan (YouTube)"
"""
from __future__ import annotations

import argparse
import hashlib
import resource
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch

EMBEDDER_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
MAX_SEQ_LENGTH = 1024

# Whisper's known Arabic hallucinations on silence (subtitle credits, channel outros), only at the very end
HALLUCINATION_TAIL = re.compile(
    r"[\s.،,]*(?:لا\s+)?(?:ترجمة|تـرجمة)\s+نانسي\s+قنقر[\s.]*$"
    r"|[\s.،,]*(?:اشتركوا|اشترك)\s+في\s+القناة.*$"
    r"|[\s.،,]*شكرا\s+(?:لكم\s+)?(?:على|ل)\s*المشاهدة[\s.]*$"
    r"|[\s.،,]*موسيقى[\s.]*$"
    # a series' spoken outro, not part of the answer: «المكتبة الصوتية لمعالي الشيخ صالح بن فوزان الفوزان حفظه الله
    # فتاوى شرح كتاب العمدة…» (48 of the first 450 videos)
    r"|[\s.،,]*المكتبة\s+الصوتية\s+ل\S*\s*(?:\S+\s+){0,2}?الشيخ.*$"
)


def clean_answer(text: str) -> str:
    text = (text or "").strip()
    prev = None
    while prev != text:
        prev, text = text, HALLUCINATION_TAIL.sub("", text).strip()
    return re.sub(r"\s+", " ", text)


def categories(row: dict) -> str:
    """The row's `group` (an archive.org ZIP or folder, e.g. "أحكام الصيام") as a categories cell, written like the
    main corpus's (a Python list literal: "['التفسير']"; daleel/corpus.py parse_categories reads it); "[]" without one."""
    g = row.get("group")
    groups = [str(x).strip() for x in (g if isinstance(g, list) else [g]) if x is not None and str(x).strip()]
    return str(groups)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--data-dir", default=Path(__file__).resolve().parents[1] / "data", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--mismatch-below", type=float, default=0.30,
                    help="flag a fatwa whose title and answer have a cosine below this (at 300 fatwas: the one mislabelled video is 0.197, the next lowest 0.40, median 0.75)")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"],
                    help="bf16 halves the RAM on CPU (vectors differ from fp32 in the 3rd-4th decimal)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (leave some for a running Tadqeeq server)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    rows = [json.loads(line) for line in a.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = []
    for r in rows:
        answer = clean_answer(r.get("answer_tadqeeq") or r.get("transcript") or "")
        if len(answer) < 5:
            continue
        title = r["title"].strip()
        rec = {"source": a.source, "title": title, "question": title, "answer": answer,
               "links": r["url"], "categories": categories(r), "embed_text": f"{title} — {answer}"}
        if r.get("part") is not None:
            rec.update(part=int(r["part"]), parts=int(r.get("parts") or 0), start_s=float(r.get("start_s") or 0))
        records.append(rec)
    df = pd.DataFrame(records).drop_duplicates(subset=["title", "answer"]).reset_index(drop=True)
    is_part = df["part"].notna() if "part" in df.columns else pd.Series(False, index=df.index)
    if is_part.any():
        df["part"], df["parts"] = df["part"].astype("Int64"), df["parts"].astype("Int64")
    df.insert(0, "fatwa_id", df.index)  # daleel/corpus.py renumbers after the main corpus

    from sentence_transformers import SentenceTransformer

    out = a.data_dir / "extra" / a.name
    out.mkdir(parents=True, exist_ok=True)
    # Embeddings of earlier builds, keyed by the exact texts: a rebuild only encodes new or changed fatwas
    cache_path = out / "embed_cache.pt"
    cache = torch.load(cache_path, weights_only=True) if cache_path.exists() else {}
    key = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()

    t_load = time.time()
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[a.dtype]
    embedder = SentenceTransformer(EMBEDDER_MODEL_NAME, device=a.device, model_kwargs={"torch_dtype": dtype})
    embedder.max_seq_length = MAX_SEQ_LENGTH
    load_s = time.time() - t_load

    texts = df["embed_text"].astype(str).tolist()
    counts = [len(ids) for ids in embedder.tokenizer(texts, add_special_tokens=False)["input_ids"]]
    df["embed_token_count"] = counts
    df["truncated"] = df["embed_token_count"] > MAX_SEQ_LENGTH

    # the retrieval vector (title — answer) plus, for whole videos, title and answer alone (the mismatch check; a
    # passage's title is its lecture's, so it is not checked)
    whole = df[~is_part]
    wanted = list(dict.fromkeys(texts + whole["title"].tolist() + whole["answer"].tolist()))
    todo = [t for t in wanted if key(t) not in cache]
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if todo:
        new = embedder.encode(todo, batch_size=a.batch_size, normalize_embeddings=True, show_progress_bar=False,
                              convert_to_tensor=True)
        for t, v in zip(todo, torch.as_tensor(new).float()):
            cache[key(t)] = v.clone()
    encode_s = time.time() - t0
    torch.save(cache, cache_path)
    vec = lambda t: cache[key(t)]
    emb = torch.stack([vec(t) for t in texts])
    assert emb.shape == (len(df), 1024), emb.shape

    # Title/answer mismatch: a YouTube title that does not describe the video's answer (seen once in 250: a title on
    # qadar over an answer on udhiya). Cosine of the title alone vs the answer alone; low = suspicious, kept but flagged.
    df["title_answer_sim"] = [None if p else round(float(vec(t) @ vec(x)), 4)
                              for t, x, p in zip(df["title"], df["answer"], is_part)]
    df["title_answer_sim"] = df["title_answer_sim"].astype(float)
    df["title_mismatch"] = df["title_answer_sim"] < a.mismatch_below      # NaN (a passage) compares False
    sims = df.loc[~is_part, "title_answer_sim"]

    df.to_csv(out / "clean.csv", index=False)
    torch.save(emb, out / "embeddings.pt")
    meta = {
        "model": EMBEDDER_MODEL_NAME, "embed_dim": 1024, "max_seq_length": MAX_SEQ_LENGTH,
        "n_rows": len(df), "n_passages": int(is_part.sum()), "n_truncated": int(df["truncated"].sum()), "source": a.source,
        "device": a.device, "dtype": a.dtype, "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
        "model_load_s": round(load_s, 2), "texts_encoded": len(todo), "texts_reused": len(wanted) - len(todo),
        "encode_s": round(encode_s, 2), "encode_ms_per_text": round(1000 * encode_s / max(1, len(todo)), 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if a.device.startswith("cuda") else None,
        "median_tokens": int(pd.Series(counts).median()),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "mismatch_below": a.mismatch_below, "n_mismatch": int(df["title_mismatch"].sum()),
        "title_answer_sim": {q: round(float(sims.quantile(q)), 3) for q in (0.0, 0.05, 0.25, 0.5)} if len(sims) else {},
        "lowest_sim": df.loc[~is_part].nsmallest(8, "title_answer_sim")[["links", "title", "title_answer_sim"]].to_dict("records"),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

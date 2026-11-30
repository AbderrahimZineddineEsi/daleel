"""Build a Daleel extra dataset from Tadqeeq's YouTube fatwa output and embed it.

Input: a fatwas.jsonl written by Tadqeeq's youtube_fatwas/scripts/run_tadqeeq.py, one row per video with
`title`, `url` and `answer_tadqeeq` (the transcript with the quotes Laya confirmed replaced by their canonical
text). Output, in data/extra/<name>/ (loaded by app.py's append_extra_datasets):

    clean.csv       the main corpus's schema: fatwa_id, source, title, question, answer, links, categories,
                    embed_text, embed_token_count, truncated   (question = title, for display)
    embeddings.pt   [N, 1024] float32, Qwen3-Embedding-0.6B, max_seq_length 1024, normalized: the same
                    recipe as notebooks/02_build_embeddings_kaggle.ipynb
    metadata.json   model, counts, timings, device and peak VRAM

Usage:
    python scripts/build_extra_dataset.py --input ../path/fatwas.jsonl --name fawzan_youtube \
        --source "Saleh Al-Fawzan (YouTube)"
"""
from __future__ import annotations

import argparse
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
)


def clean_answer(text: str) -> str:
    text = (text or "").strip()
    prev = None
    while prev != text:
        prev, text = text, HALLUCINATION_TAIL.sub("", text).strip()
    return re.sub(r"\s+", " ", text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--data-dir", default=Path(__file__).resolve().parents[1] / "data", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()

    rows = [json.loads(line) for line in a.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = []
    for r in rows:
        answer = clean_answer(r.get("answer_tadqeeq") or r.get("transcript") or "")
        if len(answer) < 5:
            continue
        title = r["title"].strip()
        records.append({"source": a.source, "title": title, "question": title, "answer": answer,
                        "links": r["url"], "categories": "[]", "embed_text": f"{title} — {answer}"})
    df = pd.DataFrame(records).drop_duplicates(subset=["title", "answer"]).reset_index(drop=True)
    df.insert(0, "fatwa_id", df.index)  # app.py renumbers after the main corpus

    from sentence_transformers import SentenceTransformer

    t_load = time.time()
    embedder = SentenceTransformer(EMBEDDER_MODEL_NAME, device=a.device)
    embedder.max_seq_length = MAX_SEQ_LENGTH
    load_s = time.time() - t_load

    texts = df["embed_text"].astype(str).tolist()
    counts = [len(ids) for ids in embedder.tokenizer(texts, add_special_tokens=False)["input_ids"]]
    df["embed_token_count"] = counts
    df["truncated"] = df["embed_token_count"] > MAX_SEQ_LENGTH

    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    emb = embedder.encode(texts, batch_size=a.batch_size, normalize_embeddings=True, show_progress_bar=True)
    encode_s = time.time() - t0
    emb = torch.as_tensor(emb, dtype=torch.float32)
    assert emb.shape == (len(df), 1024), emb.shape

    out = a.data_dir / "extra" / a.name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "clean.csv", index=False)
    torch.save(emb, out / "embeddings.pt")
    meta = {
        "model": EMBEDDER_MODEL_NAME, "embed_dim": 1024, "max_seq_length": MAX_SEQ_LENGTH,
        "n_rows": len(df), "n_truncated": int(df["truncated"].sum()), "source": a.source,
        "input": str(a.input), "device": a.device,
        "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
        "model_load_s": round(load_s, 2), "encode_s": round(encode_s, 2),
        "encode_ms_per_fatwa": round(1000 * encode_s / max(1, len(df)), 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if a.device.startswith("cuda") else None,
        "median_tokens": int(pd.Series(counts).median()),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

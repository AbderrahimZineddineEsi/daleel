"""Finding candidate fatwas (embeddings) and putting the best ones first (cross-encoder)."""
from __future__ import annotations

import functools
from typing import Any

import numpy as np
import pandas as pd
import torch

from .config import (
    EMBEDDER_MAX_SEQ_LENGTH, EMBEDDER_MODEL_NAME, MAX_RETRIEVE_K, RERANKER_BATCH_SIZE, RERANKER_MAX_LENGTH,
    RERANKER_MODEL_NAME, RERANKER_SMALL_GPU_BATCH_SIZE,
)
from .corpus import Corpus


def _avoid_broken_compile() -> None:
    """ModernBERT's compiled mode fails on older GPUs (compute capability under 7.0, such as a GTX 1050)."""
    if hasattr(torch, "_dynamo"):
        try:
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 7:
                torch._dynamo.config.disable = True
            else:
                torch._dynamo.config.suppress_errors = True
        except Exception:
            pass


_avoid_broken_compile()


class Retriever:
    """Cosine search over the corpus. `embedder` needs only SentenceTransformer's encode()."""

    def __init__(self, corpus: Corpus, embedder: Any, device: str = "cpu"):
        self.corpus, self.embedder, self.device = corpus, embedder, device
        self._encode = functools.lru_cache(maxsize=256)(self._encode)

    @classmethod
    def load(cls, corpus: Corpus, device: str) -> Retriever:
        from sentence_transformers import SentenceTransformer

        print(f"Loading embedder ({EMBEDDER_MODEL_NAME}) on {device}...")
        embedder = SentenceTransformer(EMBEDDER_MODEL_NAME, device=device)
        embedder.max_seq_length = EMBEDDER_MAX_SEQ_LENGTH
        return cls(corpus, embedder, device)

    def _encode(self, query: str) -> torch.Tensor:
        vec = self.embedder.encode(
            query, convert_to_tensor=True, device=self.device, normalize_embeddings=True, show_progress_bar=False
        )
        return vec.detach().cpu().float()

    def search(self, query: str, top_k: int, scholars: list[str] | None = None) -> pd.DataFrame:
        """The `top_k` closest fatwas, by these scholars only if given. Adds retrieval_rank and embedding_score."""
        df = self.corpus.df
        scores = torch.mv(self.corpus.embeddings, self._encode(query))
        rows = np.arange(len(df)) if scholars is None else np.flatnonzero(df["source"].isin(scholars))
        if not len(rows):
            return pd.DataFrame()
        k = max(1, min(int(top_k), MAX_RETRIEVE_K, len(rows)))
        values, best = torch.topk(scores[torch.from_numpy(rows)], k=k)
        out = df.iloc[rows[best.numpy()]].reset_index(drop=True)
        out.insert(0, "retrieval_rank", np.arange(1, k + 1))
        out["embedding_score"] = values.numpy()
        return out


class Reranker:
    """Rescores (question, fatwa) pairs. `model` needs only CrossEncoder's predict()."""

    def __init__(self, model: Any, batch_size: int = RERANKER_BATCH_SIZE):
        self.model, self.batch_size = model, batch_size

    @classmethod
    def load(cls, device: str) -> Reranker:
        from sentence_transformers import CrossEncoder

        print(f"Loading reranker ({RERANKER_MODEL_NAME}) on {device}...")
        # fp16 only where the GPU has fast half-precision math (compute capability
        # 7.0+, e.g. T4). Pascal cards like the GTX 1050 run fp16 far slower than
        # fp32 (measured: 35 s vs 5 s for 62 pairs), so they stay in fp32 and use
        # a small batch to fit next to the Laya judge on a 3 GB card.
        model_kwargs, batch_size = {}, RERANKER_BATCH_SIZE
        if device == "cuda" and torch.cuda.is_available():
            gpu = torch.cuda.get_device_properties(0)
            if gpu.major >= 7:
                model_kwargs = {"dtype": torch.float16}
            if gpu.total_memory < 6 * 1024**3:
                batch_size = RERANKER_SMALL_GPU_BATCH_SIZE
        model = CrossEncoder(
            RERANKER_MODEL_NAME,
            max_length=RERANKER_MAX_LENGTH,
            device=device,
            trust_remote_code=True,
            model_kwargs=model_kwargs,
            # ModernBERT otherwise may torch.compile parts of the model with Triton,
            # which fails on pre-Volta GPUs (e.g. GTX 10xx, compute capability < 7.0).
            config_kwargs={"reference_compile": False},
        )
        return cls(model, batch_size)

    def rerank(self, query: str, candidates: pd.DataFrame, min_score: float | None = None) -> pd.DataFrame:
        """The candidates from best to worst, without those under `min_score`. Adds rerank_rank and reranker_score."""
        if not len(candidates):
            return candidates
        pairs = [[query, text] for text in candidates["embed_text"].astype(str)]
        out = candidates.copy()
        out["reranker_score"] = np.asarray(self._predict(pairs)).reshape(-1)
        out = out.sort_values("reranker_score", ascending=False)
        if min_score is not None:
            out = out[out["reranker_score"] >= float(min_score)]
        return numbered(out)

    def _predict(self, pairs: list[list[str]]) -> Any:
        """Halves the batch when the GPU runs out of memory instead of failing the search."""
        batch_size = self.batch_size
        while True:
            try:
                with torch.inference_mode():
                    return self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                print(f"Reranker hit CUDA OOM; retrying with batch_size={batch_size}")


def numbered(rows: pd.DataFrame) -> pd.DataFrame:
    """The same rows with rerank_rank 1, 2, 3... in their current order."""
    out = rows.drop(columns="rerank_rank", errors="ignore").reset_index(drop=True)
    out.insert(0, "rerank_rank", np.arange(1, len(out) + 1))
    return out

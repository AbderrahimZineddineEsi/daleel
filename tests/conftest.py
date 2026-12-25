"""Shared fixtures. No test downloads a model, calls an API or touches data/: the models are small fakes and every file
lives in a temporary folder."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from daleel import config, llm  # noqa: E402
from daleel.corpus import Corpus, parse_categories  # noqa: E402
from daleel.engine import SearchEngine, SearchOptions, SearchResult  # noqa: E402
from daleel.retrieval import Reranker, Retriever  # noqa: E402

DIM = 1024
SCHOLARS = ["Ibn Baz", "Ibn Uthaymeen", "Saleh Al-Fawzan"]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """No network, no real API keys, and no key kept from another test."""
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(llm.requests, "get", refuse)
    monkeypatch.setattr(llm.requests, "post", refuse)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    config.use_request_keys()
    # setenv, so that a key the code writes during a test is also removed afterwards
    for name in (config.GEMINI_API_KEY_ENV, config.OPENROUTER_API_KEY_ENV):
        monkeypatch.setenv(name, "")


def unit(i: int) -> torch.Tensor:
    v = torch.zeros(DIM)
    v[i] = 1.0
    return v


def make_corpus(per_scholar: int = 4, first_id: int = 1000) -> pd.DataFrame:
    rows = []
    for s in SCHOLARS:
        for i in range(per_scholar):
            n = len(rows)
            rows.append({
                "fatwa_id": first_id + n, "source": s, "title": f"title {n}", "question": f"question {n}",
                "answer": f"answer {n}", "links": f"https://example.org/{n}", "categories": "['الفقه']",
                "embed_text": f"title {n} — answer {n}",
            })
    return pd.DataFrame(rows)


class FakeEmbedder:
    """Every query points near fatwa 0 and, more weakly, near each following fatwa."""
    calls = 0

    def encode(self, query, **kwargs):
        self.calls += 1
        v = torch.zeros(DIM)
        v[:64] = torch.linspace(1.0, 0.1, 64)
        return F.normalize(v, dim=0)


class FakeReranker:
    """Scores a pair by the number in its text, so the last retrieved fatwa becomes the first."""
    def predict(self, pairs, batch_size, show_progress_bar=False):
        return np.array([float(text.split()[1]) for _, text in pairs])


@pytest.fixture
def make_engine():
    def build(df: pd.DataFrame | None = None) -> SearchEngine:
        df = make_corpus() if df is None else df
        df["categories_list"] = df["categories"].apply(parse_categories)
        corpus = Corpus(df, torch.stack([unit(i) for i in range(len(df))]))
        return SearchEngine(Retriever(corpus, FakeEmbedder()), Reranker(FakeReranker(), batch_size=4))
    return build


@pytest.fixture
def search():
    """A search that uses only the models on this computer; keyword arguments change the options."""
    def run(engine, query="ما حكم الصيام؟", **changes) -> SearchResult:
        options = dict(mode=config.SEARCH_MODE_OVERALL, retrieve_k=8, rerank_pool=8, judge=None)
        return engine.search(query, SearchOptions(**{**options, **changes}))
    return run

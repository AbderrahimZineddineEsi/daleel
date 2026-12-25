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
import app as daleel  # noqa: E402

DIM = 1024
SCHOLARS = ["Ibn Baz", "Ibn Uthaymeen", "Saleh Al-Fawzan"]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """No network, no real API keys, and the list of searched scholars restored after each test."""
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(daleel.requests, "get", refuse)
    monkeypatch.setattr(daleel.requests, "post", refuse)
    monkeypatch.setattr(daleel.time, "sleep", lambda s: None)
    monkeypatch.setattr(daleel.gr, "Warning", lambda *a, **k: None)
    monkeypatch.setattr(daleel, "INCLUDED_SCHOLARS", list(daleel.INCLUDED_SCHOLARS))
    # setenv first, so that a key the code writes during a test is also removed afterwards
    for name in (daleel.GEMINI_API_KEY_ENV, daleel.OPENROUTER_API_KEY_ENV):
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
def make_app(tmp_path):
    def build(df: pd.DataFrame | None = None):
        app = daleel.FatwaApp.__new__(daleel.FatwaApp)
        app.s = daleel.Settings(tmp_path, "cpu", "cpu", "cpu", False)
        app._gemini_client = None
        app.df = make_corpus() if df is None else df
        app.df["categories_list"] = app.df["categories"].apply(daleel.parse_categories)
        app.corpus_embeddings = torch.stack([unit(i) for i in range(len(app.df))])
        app.available_scholars = sorted(app.df["source"].unique())
        app.embedder, app.reranker, app.reranker_batch_size = FakeEmbedder(), FakeReranker(), 4
        return app
    return build


@pytest.fixture
def search():
    """run_search with the interface's default settings; keyword arguments change them."""
    names = ("query_info", "stats", "retrieved", "reranked", "cards", "error", "rows", "judge_map", "search_query")

    def run(app, query="ما حكم الصيام؟", **changes):
        kw = dict(
            search_mode=daleel.SEARCH_MODE_OVERALL, selected_scholars=list(app.available_scholars), x_per_scholar=2,
            rewrite_enabled=False, rewrite_provider="", rewrite_model="",
            judge_enabled=False, judge_provider=daleel.PROVIDER_LAYA, judge_model=daleel.DEFAULT_LAYA_MODEL,
            consensus_enabled=False, consensus_provider="", consensus_model="",
            summary_enabled=False, summary_provider="", summary_model="",
            retrieve_k=8, rerank_pool=8, show_n=5, max_candidate_chars=3000, min_rerank_score=None,
            filter_verdicts=list(daleel.VERDICTS), lang="en",
        )
        kw.update(changes)
        return dict(zip(names, app.run_search(query, **kw), strict=True))
    return run

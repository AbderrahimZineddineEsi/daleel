"""Retrieval, reranking and the two search modes."""
import numpy as np
import pandas as pd
import pytest
import torch

import app as daleel


def test_overall_mode_ranks_by_the_reranker(make_app, search):
    r = search(make_app(), show_n=3)
    assert list(r["rows"]["title"]) == ["title 7", "title 6", "title 5"]  # best of the 8 retrieved
    assert list(r["rows"]["rerank_rank"]) == [1, 2, 3]
    assert list(r["retrieved"]["Retrieval #"]) == list(range(1, 9))


def test_per_scholar_mode_keeps_the_quota_and_sorts_together(make_app, search):
    r = search(make_app(), search_mode=daleel.SEARCH_MODE_PER_SCHOLAR, x_per_scholar=2)
    assert r["rows"]["source"].value_counts().to_dict() == {"Ibn Baz": 2, "Ibn Uthaymeen": 2, "Saleh Al-Fawzan": 2}
    assert r["rows"]["reranker_score"].is_monotonic_decreasing
    assert list(r["rows"]["rerank_rank"]) == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("mode", [daleel.SEARCH_MODE_OVERALL, daleel.SEARCH_MODE_PER_SCHOLAR])
def test_only_the_chosen_scholars_appear(make_app, search, mode):
    r = search(make_app(), search_mode=mode, selected_scholars=["Ibn Uthaymeen"])
    assert set(r["rows"]["source"]) == {"Ibn Uthaymeen"}


@pytest.mark.parametrize("mode", [daleel.SEARCH_MODE_OVERALL, daleel.SEARCH_MODE_PER_SCHOLAR])
def test_a_minimum_score_nobody_reaches_gives_no_results_and_no_error(make_app, search, mode):
    r = search(make_app(), search_mode=mode, min_rerank_score=999)
    assert len(r["rows"]) == 0 and r["error"] == ""


@pytest.mark.parametrize("mode", [daleel.SEARCH_MODE_OVERALL, daleel.SEARCH_MODE_PER_SCHOLAR])
def test_an_unknown_scholar_gives_no_results_and_no_error(make_app, search, mode):
    r = search(make_app(), search_mode=mode, selected_scholars=["Nobody"], min_rerank_score=0.5)
    assert len(r["rows"]) == 0 and r["error"] == ""


def test_an_empty_question_returns_the_same_shape_as_a_search(make_app, search):
    assert len(search(make_app(), query="   ")["rows"]) == 0


def test_the_same_question_is_encoded_once(make_app, search):
    app = make_app()
    search(app), search(app)
    assert app.embedder.calls == 1


def test_a_rewrite_failure_falls_back_to_the_question(make_app, search):
    r = search(make_app(), rewrite_enabled=True, rewrite_provider=daleel.PROVIDER_OPENROUTER, rewrite_model="m")
    assert len(r["rows"]) == 5 and r["search_query"] == "ما حكم الصيام؟"
    assert "Query rewrite failed" in r["error"]


def test_rerank_halves_the_batch_when_memory_runs_out(make_app):
    app, tried = make_app(), []

    class Tight:
        def predict(self, pairs, batch_size, show_progress_bar=False):
            tried.append(batch_size)
            if batch_size > 1:
                raise torch.cuda.OutOfMemoryError("full")
            return np.zeros(len(pairs))

    app.reranker = Tight()
    assert len(app.rerank_candidates("q", app.df.head(3))) == 3
    assert tried == [4, 2, 1]


def test_an_api_key_typed_by_one_visitor_is_not_kept_for_the_next(make_app, search, monkeypatch):
    """With --share or --host 0.0.0.0 several people use one process."""
    used = []

    def fake(key, *a, **k):
        used.append(key)
        return {"improved_query": "x", "language": "Arabic"}, daleel.usage_dict()

    monkeypatch.setattr(daleel, "openrouter_chat", fake)
    app = make_app()
    kw = dict(rewrite_enabled=True, rewrite_provider=daleel.PROVIDER_OPENROUTER, rewrite_model="m")
    assert search(app, openrouter_api_key="visitor-1", **kw)["error"] == ""
    second = search(app, **kw)
    assert used == ["visitor-1"]
    assert "OPENROUTER_API_KEY is not set" in second["error"]

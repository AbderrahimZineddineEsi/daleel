"""Retrieval, reranking and the two search modes."""
import numpy as np
import pytest
import torch

from conftest import make_corpus
from daleel import config
from daleel.config import SEARCH_MODE_OVERALL, SEARCH_MODE_PER_SCHOLAR
from daleel.engine import ModelChoice
from daleel.llm import PROVIDER_OPENROUTER
from daleel.retrieval import Reranker
from daleel.schemas import usage_dict
from daleel.stages import rewrite

CHAT = ModelChoice(PROVIDER_OPENROUTER, "m")


def test_overall_mode_ranks_by_the_reranker(make_engine, search):
    r = search(make_engine(), show_n=3)
    assert list(r.shown["title"]) == ["title 7", "title 6", "title 5"]  # best of the 8 retrieved
    assert list(r.shown["rerank_rank"]) == [1, 2, 3]
    assert list(r.retrieved["retrieval_rank"]) == list(range(1, 9))


def test_per_scholar_mode_keeps_the_quota_and_sorts_together(make_engine, search):
    r = search(make_engine(), mode=SEARCH_MODE_PER_SCHOLAR, per_scholar=2)
    assert r.shown["source"].value_counts().to_dict() == {"Ibn Baz": 2, "Ibn Uthaymeen": 2, "Saleh Al-Fawzan": 2}
    assert r.shown["reranker_score"].is_monotonic_decreasing
    assert list(r.shown["rerank_rank"]) == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("mode", [SEARCH_MODE_OVERALL, SEARCH_MODE_PER_SCHOLAR])
def test_only_the_chosen_scholars_appear(make_engine, search, mode):
    r = search(make_engine(), mode=mode, scholars=["Ibn Uthaymeen"])
    assert set(r.shown["source"]) == {"Ibn Uthaymeen"}


@pytest.mark.parametrize("mode", [SEARCH_MODE_OVERALL, SEARCH_MODE_PER_SCHOLAR])
def test_a_minimum_score_nobody_reaches_gives_no_results_and_no_error(make_engine, search, mode):
    r = search(make_engine(), mode=mode, min_rerank_score=999)
    assert len(r.shown) == 0 and r.errors == []


@pytest.mark.parametrize("mode", [SEARCH_MODE_OVERALL, SEARCH_MODE_PER_SCHOLAR])
def test_an_unknown_scholar_gives_no_results_and_no_error(make_engine, search, mode):
    r = search(make_engine(), mode=mode, scholars=["Nobody"], min_rerank_score=0.5)
    assert len(r.shown) == 0 and r.errors == []


def test_an_empty_question_finds_nothing(make_engine, search):
    r = search(make_engine(), query="   ")
    assert len(r.shown) == 0 and r.errors == []


def test_the_same_question_is_encoded_once(make_engine, search):
    engine = make_engine()
    search(engine), search(engine)
    assert engine.retriever.embedder.calls == 1


def test_a_rewrite_failure_falls_back_to_the_question(make_engine, search):
    r = search(make_engine(), rewrite=CHAT)
    assert len(r.shown) == 5 and r.search_query == "ما حكم الصيام؟"
    assert "Query rewrite failed" in r.errors[0]


def test_rerank_halves_the_batch_when_memory_runs_out():
    tried = []

    class Tight:
        def predict(self, pairs, batch_size, show_progress_bar=False):
            tried.append(batch_size)
            if batch_size > 1:
                raise torch.cuda.OutOfMemoryError("full")
            return np.zeros(len(pairs))

    assert len(Reranker(Tight(), batch_size=4).rerank("q", make_corpus().head(3))) == 3
    assert tried == [4, 2, 1]


def test_an_api_key_typed_by_one_visitor_is_not_kept_for_the_next(make_engine, search, monkeypatch):
    """With --share or --host 0.0.0.0 several people use one process."""
    used = []

    def fake(key, *a, **k):
        used.append(key)
        return {"improved_query": "x", "language": "Arabic"}, usage_dict()

    monkeypatch.setattr(rewrite, "openrouter_chat", fake)
    engine = make_engine()
    config.use_request_keys(openrouter="visitor-1")
    assert search(engine, rewrite=CHAT).errors == []
    config.use_request_keys()
    second = search(engine, rewrite=CHAT)
    assert used == ["visitor-1"]
    assert "OPENROUTER_API_KEY is not set" in second.errors[0]


def test_a_broken_reranker_is_reported(make_engine, search):
    engine = make_engine()
    engine.reranker.model = None
    r = search(engine)
    assert len(r.shown) == 0 and "Retrieval/Rerank failed" in r.errors[0] and r.failure

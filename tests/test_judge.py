"""The relevance judge: what a model answers must reach the right fatwa with the right meaning."""
import json

import pytest

from conftest import make_corpus
from daleel import llm
from daleel.config import OPENROUTER_API_KEY_ENV
from daleel.engine import ModelChoice
from daleel.llm import PROVIDER_GEMINI, PROVIDER_LAYA, PROVIDER_OPENROUTER
from daleel.schemas import usage_dict
from daleel.stages import judge
from daleel.stages.judge import judge_candidates

LAYA = ModelChoice(PROVIDER_LAYA, "m")


class FakeLaya:
    def __init__(self, p=None, fail=False):
        self.p, self.fail = p, fail

    def predict(self, state, schema):
        if self.fail:
            raise RuntimeError("model broke")
        return {"answers": {"relevance": {"choice": "does-not-answer",
                                          "probabilities": {"answers-it": self.p, "does-not-answer": 1 - self.p}}}}


@pytest.fixture
def laya(monkeypatch):
    def use(**kw):
        monkeypatch.setattr(judge, "get_laya_agent", lambda *a, **k: FakeLaya(**kw))
    return use


@pytest.fixture
def chat(monkeypatch):
    """Makes the OpenRouter judge return the given JSON and records the prompt it was sent."""
    sent = {}

    def use(reply):
        def fake(key, model, system, user, **kw):
            sent["user"] = user
            return reply, usage_dict()
        monkeypatch.setattr(judge, "openrouter_chat", fake)
        monkeypatch.setenv(OPENROUTER_API_KEY_ENV, "test-key")
        return sent
    return use


def judge_chat(df=None, n=3):
    rows = (make_corpus() if df is None else df).head(n)
    out, _ = judge_candidates(PROVIDER_OPENROUTER, "some/model", "q", rows, 3000)
    return rows, out


@pytest.mark.parametrize("said", ["does-not-answer", "does not answer", "Does_Not_Answer", "doesn't answer", "not-an-answer",
                                  "no answer", "unanswered", "related-only", "related", "unrelated", "not related"])
def test_a_negative_verdict_never_becomes_positive(chat, said):
    chat({"judgements": [{"candidate_id": 0, "verdict": said}]})
    rows, out = judge_chat(n=1)
    assert out[int(rows.fatwa_id.iloc[0])].verdict == "does-not-answer"


@pytest.mark.parametrize("said", ["answers-it", "answers it", "Answers_It", "answers", "directly answers"])
def test_a_positive_verdict_stays_positive(chat, said):
    chat({"judgements": [{"candidate_id": 0, "verdict": said}]})
    rows, out = judge_chat(n=1)
    assert out[int(rows.fatwa_id.iloc[0])].verdict == "answers-it"


def test_candidate_numbers_are_mapped_to_fatwa_ids(chat):
    sent = chat({"judgements": [{"candidate_id": 0, "verdict": "answers-it"}, {"candidate_id": 2, "verdict": "unrelated"}]})
    rows, out = judge_chat()
    ids = [int(i) for i in rows.fatwa_id]
    assert [out[i].verdict for i in ids] == ["answers-it", "unknown", "does-not-answer"]
    assert set(out) == set(ids)
    assert "Candidate 0" in sent["user"] and str(ids[0]) not in sent["user"]  # one id per candidate, so no ambiguity


def test_candidate_numbers_win_when_fatwa_ids_look_like_them(chat):
    """The real corpus starts at fatwa_id 0, so an id can also be a valid candidate number."""
    df = make_corpus(first_id=0).iloc[::-1].reset_index(drop=True)  # candidate 0 is fatwa 11
    chat({"judgements": [{"candidate_id": 0, "verdict": "answers-it"}]})
    _, out = judge_chat(df)
    assert out[11].verdict == "answers-it"


def test_gemini_judgements_reach_their_fatwas(monkeypatch):
    reply = {"judgements": [{"candidate_id": i, "verdict": v, "confidence": "high", "answer": "", "explanation": ""}
                            for i, v in enumerate(["answers-it", "related-only", "unrelated"])]}

    class Client:
        class models:
            @staticmethod
            def generate_content(**kw):
                return type("R", (), {"text": json.dumps(reply), "usage_metadata": None})()

    monkeypatch.setattr(llm, "gemini_client", lambda: Client)
    rows = make_corpus().head(4)
    out, _ = judge_candidates(PROVIDER_GEMINI, "gemini", "q", rows, 3000)
    assert [out[int(i)].verdict for i in rows.fatwa_id] == ["answers-it", "does-not-answer", "does-not-answer", "unknown"]


def test_laya_cutoff_decides(laya):
    laya(p=0.35)
    rows = make_corpus().head(1)
    fid = int(rows.fatwa_id.iloc[0])
    low, _ = judge_candidates(PROVIDER_LAYA, "m", "q", rows, 3000, laya_threshold=0.30)
    high, _ = judge_candidates(PROVIDER_LAYA, "m", "q", rows, 3000, laya_threshold=0.50)
    assert (low[fid].verdict, high[fid].verdict) == ("answers-it", "does-not-answer")
    assert high[fid].confidence == pytest.approx(0.65)


def test_results_stay_visible_when_the_judge_breaks(make_engine, laya, search):
    laya(fail=True)
    r = search(make_engine(), judge=LAYA)
    assert len(r.shown) == 5
    assert "model broke" in r.errors[0]  # and the user is told


def test_filter_hides_only_the_unticked_verdict(make_engine, laya, search):
    laya(p=0.05)
    engine = make_engine()
    assert len(search(engine, judge=LAYA).shown) == 5
    assert len(search(engine, judge=LAYA, show_verdicts=["answers-it"]).shown) == 0

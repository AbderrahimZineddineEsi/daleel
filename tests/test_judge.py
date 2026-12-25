"""The relevance judge: what a model answers must reach the right fatwa with the right meaning."""
import json

import pytest

import app as daleel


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
        monkeypatch.setattr(daleel, "get_laya_agent", lambda *a, **k: FakeLaya(**kw))
    return use


@pytest.fixture
def chat(monkeypatch):
    """Makes the OpenRouter judge return the given JSON and records the prompt it was sent."""
    sent = {}

    def use(reply):
        def fake(key, model, system, user, **kw):
            sent["user"] = user
            return reply, daleel.usage_dict()
        monkeypatch.setattr(daleel, "openrouter_chat", fake)
        monkeypatch.setenv(daleel.OPENROUTER_API_KEY_ENV, "test-key")
        return sent
    return use


def judge_chat(app, n=3):
    rows = app.df.head(n)
    out, _ = app.judge_candidates(daleel.PROVIDER_OPENROUTER, "some/model", "q", rows, 3000)
    return rows, out


@pytest.mark.parametrize("said", ["does-not-answer", "does not answer", "Does_Not_Answer", "doesn't answer", "not-an-answer",
                                  "no answer", "unanswered", "related-only", "related", "unrelated", "not related"])
def test_a_negative_verdict_never_becomes_positive(make_app, chat, said):
    chat({"judgements": [{"candidate_id": 0, "verdict": said}]})
    rows, out = judge_chat(make_app(), n=1)
    assert out[int(rows.fatwa_id.iloc[0])].verdict == "does-not-answer"


@pytest.mark.parametrize("said", ["answers-it", "answers it", "Answers_It", "answers", "directly answers"])
def test_a_positive_verdict_stays_positive(make_app, chat, said):
    chat({"judgements": [{"candidate_id": 0, "verdict": said}]})
    rows, out = judge_chat(make_app(), n=1)
    assert out[int(rows.fatwa_id.iloc[0])].verdict == "answers-it"


def test_candidate_numbers_are_mapped_to_fatwa_ids(make_app, chat):
    sent = chat({"judgements": [{"candidate_id": 0, "verdict": "answers-it"}, {"candidate_id": 2, "verdict": "unrelated"}]})
    rows, out = judge_chat(make_app())
    ids = [int(i) for i in rows.fatwa_id]
    assert [out[i].verdict for i in ids] == ["answers-it", "unknown", "does-not-answer"]
    assert set(out) == set(ids)
    assert "Candidate 0" in sent["user"] and str(ids[0]) not in sent["user"]  # one id per candidate, so no ambiguity


def test_candidate_numbers_win_when_fatwa_ids_look_like_them(make_app, chat):
    """The real corpus starts at fatwa_id 0, so an id can also be a valid candidate number."""
    from conftest import make_corpus
    app = make_app(make_corpus(first_id=0).iloc[::-1].reset_index(drop=True))  # candidate 0 is fatwa 11
    chat({"judgements": [{"candidate_id": 0, "verdict": "answers-it"}]})
    _, out = judge_chat(app)
    assert out[11].verdict == "answers-it"


def test_gemini_judgements_reach_their_fatwas(make_app, monkeypatch):
    app = make_app()
    reply = {"judgements": [{"candidate_id": i, "verdict": v, "confidence": "high", "answer": "", "explanation": ""}
                            for i, v in enumerate(["answers-it", "related-only", "unrelated"])]}

    class Client:
        class models:
            @staticmethod
            def generate_content(**kw):
                return type("R", (), {"text": json.dumps(reply), "usage_metadata": None})()

    monkeypatch.setattr(app, "ensure_gemini", lambda *a: Client)
    rows = app.df.head(4)
    out, _ = app.judge_candidates(daleel.PROVIDER_GEMINI, "gemini", "q", rows, 3000)
    assert [out[int(i)].verdict for i in rows.fatwa_id] == ["answers-it", "does-not-answer", "does-not-answer", "unknown"]


def test_laya_cutoff_decides(make_app, laya):
    app = make_app()
    laya(p=0.35)
    fid = int(app.df.fatwa_id.iloc[0])
    low, _ = app.judge_candidates(daleel.PROVIDER_LAYA, "m", "q", app.df.head(1), 3000, laya_threshold=0.30)
    high, _ = app.judge_candidates(daleel.PROVIDER_LAYA, "m", "q", app.df.head(1), 3000, laya_threshold=0.50)
    assert (low[fid].verdict, high[fid].verdict) == ("answers-it", "does-not-answer")
    assert high[fid].confidence == pytest.approx(0.65)


def test_results_stay_visible_when_the_judge_breaks(make_app, laya, search):
    laya(fail=True)
    r = search(make_app(), judge_enabled=True)
    assert len(r["rows"]) == 5
    assert "model broke" in r["error"]  # and the user is told


def test_filter_hides_only_the_unticked_verdict(make_app, laya, search):
    laya(p=0.05)
    app = make_app()
    assert len(search(app, judge_enabled=True)["rows"]) == 5
    assert len(search(app, judge_enabled=True, filter_verdicts=["answers-it"])["rows"]) == 0

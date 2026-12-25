"""Consensus between scholars: a disagreement must never be shown as an agreement."""
import pytest

import app as daleel
from conftest import make_corpus


@pytest.mark.parametrize("said, expected", [
    ("agree", "agree"), ("Agree", "agree"), ("full agreement", "agree"),
    ("partially-agree", "partially-agree"), ("Partially_Agree", "partially-agree"), ("partial agreement", "partially-agree"),
    ("disagree", "disagree"), ("Disagree", "disagree"), ("disagreement", "disagree"), ("they disagree", "disagree"),
    ("do not agree", "disagree"), ("don't agree", "disagree"), ("no agreement", "disagree"), ("differ", "disagree"),
    ("no disagreement", "agree"), ("no conflict", "agree"), ("", "unknown"), ("unclear", "unknown"),
])
def test_consensus_labels(make_app, monkeypatch, said, expected):
    app = make_app()
    monkeypatch.setenv(daleel.OPENROUTER_API_KEY_ENV, "k")
    monkeypatch.setattr(daleel, "openrouter_chat", lambda *a, **k: ({"consensus": said, "confidence": 0.9}, daleel.usage_dict()))
    verdict, _ = app.classify_consensus(daleel.PROVIDER_OPENROUTER, "some/model", "q", app.df.head(2))
    assert verdict.consensus == expected


@pytest.fixture
def asked(monkeypatch):
    """Turns consensus and summary on with a judge that gives each fatwa the listed verdict; records what they receive."""
    def use(app, verdicts):
        got = {}

        def judge(provider, model, query, rows, *a, **k):
            return {int(f): daleel.FatwaJudgement(v) for f, v in zip(rows["fatwa_id"], verdicts)}, daleel.usage_dict()

        def consensus(provider, model, query, rows):
            got["consensus"] = list(rows["title"])
            return daleel.ConsensusVerdict("agree"), daleel.usage_dict()

        def summary(provider, model, query, rows):
            got["summary"] = list(rows["title"])
            return "text", daleel.usage_dict()

        monkeypatch.setattr(app, "judge_candidates", judge)
        monkeypatch.setattr(app, "classify_consensus", consensus)
        monkeypatch.setattr(app, "summarize_opinions", summary)
        return got
    return use


BOTH = dict(consensus_enabled=True, summary_enabled=True, show_n=4)


def two_scholars(first="Ibn Baz", second="Ibn Uthaymeen"):
    """Overall mode ranks title 7, 6, 5, 4 first: 7 and 6 are by one scholar, 5 and 4 by the other."""
    df = make_corpus()
    df["source"] = first
    df.loc[[4, 5], "source"] = second
    return df


def test_fatwas_that_do_not_answer_are_left_out_but_still_shown(make_app, search, asked):
    app = make_app(two_scholars())
    got = asked(app, ["answers-it", "does-not-answer", "unknown", "does-not-answer"])
    r = search(app, judge_enabled=True, **BOTH)
    assert got == {"consensus": ["title 7", "title 5"], "summary": ["title 7", "title 5"]}
    assert len(r["rows"]) == 4


def test_no_consensus_is_claimed_from_one_answer(make_app, search, asked):
    app = make_app()
    got = asked(app, ["answers-it"] + ["does-not-answer"] * 3)
    search(app, judge_enabled=True, **BOTH)
    assert got == {"summary": ["title 7"]}


def test_nothing_is_summarized_when_no_fatwa_answers(make_app, search, asked):
    app = make_app()
    got = asked(app, ["does-not-answer"] * 4)
    r = search(app, judge_enabled=True, **BOTH)
    assert got == {} and r["error"] == ""


def test_without_a_judge_every_result_is_compared(make_app, search, asked):
    app = make_app(two_scholars())
    got = asked(app, [])
    search(app, judge_enabled=False, **BOTH)
    assert len(got["consensus"]) == len(got["summary"]) == 4


@pytest.mark.parametrize("first, second, compared", [
    ("Ibn Baz", "Ibn Uthaymeen", True), ("Ibn Baz", "Ibn Baz", False),
    ("Saleh Al-Fawzan", "Saleh Al-Fawzan (YouTube)", False),  # the same scholar, written and spoken
    ("Saleh Al-Fawzan (YouTube)", "Aziz Farhan Al-Anazi (YouTube)", True),
])
def test_an_agreement_needs_two_different_scholars(make_app, search, asked, first, second, compared):
    app = make_app(two_scholars(first, second))
    got = asked(app, ["answers-it"] * 4)
    search(app, judge_enabled=True, **BOTH)
    assert ("consensus" in got) is compared
    assert len(got["summary"]) == 4  # the summary is still useful for one scholar

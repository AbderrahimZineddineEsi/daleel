"""Consensus between scholars: a disagreement must never be shown as an agreement."""
import pytest

from conftest import make_corpus
from daleel import engine as engine_module
from daleel.config import OPENROUTER_API_KEY_ENV
from daleel.engine import ModelChoice
from daleel.llm import PROVIDER_LAYA, PROVIDER_OPENROUTER
from daleel.schemas import ConsensusVerdict, FatwaJudgement, usage_dict
from daleel.stages import consensus as consensus_stage

CHAT = ModelChoice(PROVIDER_OPENROUTER, "some/model")
LAYA = ModelChoice(PROVIDER_LAYA, "m")


@pytest.mark.parametrize("said, expected", [
    ("agree", "agree"), ("Agree", "agree"), ("full agreement", "agree"),
    ("partially-agree", "partially-agree"), ("Partially_Agree", "partially-agree"), ("partial agreement", "partially-agree"),
    ("disagree", "disagree"), ("Disagree", "disagree"), ("disagreement", "disagree"), ("they disagree", "disagree"),
    ("do not agree", "disagree"), ("don't agree", "disagree"), ("no agreement", "disagree"), ("differ", "disagree"),
    ("no disagreement", "agree"), ("no conflict", "agree"), ("", "unknown"), ("unclear", "unknown"),
])
def test_consensus_labels(monkeypatch, said, expected):
    monkeypatch.setenv(OPENROUTER_API_KEY_ENV, "k")
    monkeypatch.setattr(consensus_stage, "openrouter_chat", lambda *a, **k: ({"consensus": said, "confidence": 0.9}, usage_dict()))
    verdict, _ = consensus_stage.classify_consensus(*CHAT, "q", make_corpus().head(2))
    assert verdict.consensus == expected


@pytest.fixture
def asked(monkeypatch):
    """Turns consensus and summary on with a judge that gives each fatwa the listed verdict; records what they receive."""
    def use(verdicts):
        got = {}

        def judge(provider, model, query, rows, *a, **k):
            return {int(f): FatwaJudgement(v) for f, v in zip(rows["fatwa_id"], verdicts)}, usage_dict()

        def consensus(provider, model, query, rows):
            got["consensus"] = list(rows["title"])
            return ConsensusVerdict("agree"), usage_dict()

        def summary(provider, model, query, rows):
            got["summary"] = list(rows["title"])
            return "text", usage_dict()

        monkeypatch.setattr(engine_module, "judge_candidates", judge)
        monkeypatch.setattr(engine_module, "classify_consensus", consensus)
        monkeypatch.setattr(engine_module, "summarize_opinions", summary)
        return got
    return use


BOTH = dict(consensus=CHAT, summary=CHAT, show_n=4)


def two_scholars(first="Ibn Baz", second="Ibn Uthaymeen"):
    """Overall mode ranks title 7, 6, 5, 4 first: 7 and 6 are by one scholar, 5 and 4 by the other."""
    df = make_corpus()
    df["source"] = first
    df.loc[[4, 5], "source"] = second
    return df


def test_fatwas_that_do_not_answer_are_left_out_but_still_shown(make_engine, search, asked):
    engine = make_engine(two_scholars())
    got = asked(["answers-it", "does-not-answer", "unknown", "does-not-answer"])
    r = search(engine, judge=LAYA, **BOTH)
    assert got == {"consensus": ["title 7", "title 5"], "summary": ["title 7", "title 5"]}
    assert len(r.shown) == 4


def test_no_consensus_is_claimed_from_one_answer(make_engine, search, asked):
    engine = make_engine()
    got = asked(["answers-it"] + ["does-not-answer"] * 3)
    search(engine, judge=LAYA, **BOTH)
    assert got == {"summary": ["title 7"]}


def test_nothing_is_summarized_when_no_fatwa_answers(make_engine, search, asked):
    engine = make_engine()
    got = asked(["does-not-answer"] * 4)
    r = search(engine, judge=LAYA, **BOTH)
    assert got == {} and r.errors == []


def test_without_a_judge_every_result_is_compared(make_engine, search, asked):
    engine = make_engine(two_scholars())
    got = asked([])
    search(engine, judge=None, **BOTH)
    assert len(got["consensus"]) == len(got["summary"]) == 4


@pytest.mark.parametrize("first, second, compared", [
    ("Ibn Baz", "Ibn Uthaymeen", True), ("Ibn Baz", "Ibn Baz", False),
    ("Saleh Al-Fawzan", "Saleh Al-Fawzan (YouTube)", False),  # the same scholar, written and spoken
    ("Saleh Al-Fawzan (YouTube)", "Aziz Farhan Al-Anazi (YouTube)", True),
])
def test_an_agreement_needs_two_different_scholars(make_engine, search, asked, first, second, compared):
    engine = make_engine(two_scholars(first, second))
    got = asked(["answers-it"] * 4)
    search(engine, judge=LAYA, **BOTH)
    assert ("consensus" in got) is compared
    assert len(got["summary"]) == 4  # the summary is still useful for one scholar

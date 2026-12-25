"""Consensus between scholars: a disagreement must never be shown as an agreement."""
import pytest

import app as daleel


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

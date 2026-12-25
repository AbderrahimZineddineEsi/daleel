"""The HTML of the results: text from a fatwa, a user or a model must stay text."""
from html.parser import HTMLParser
import json

import pandas as pd
import pytest

import app as daleel

NASTY = """it's "a" <img src=x onerror=alert(1)> \\ ');alert(2);('"""


class Page(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.tags, self.onclick = [], []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.onclick += [v for k, v in attrs if k == "onclick"]


def card(**changes):
    row = {"fatwa_id": 7, "source": "Ibn Baz", "title": "t", "question": "q", "answer": "a", "links": "",
           "embedding_score": 0.5, "reranker_score": 0.4, "retrieval_rank": 3, "rerank_rank": 1, "categories_list": []}
    row.update(changes)
    return daleel.fatwa_card(pd.Series(row), lang="en")


def test_a_title_cannot_leave_the_vote_button(make_app):
    """The browser decodes &#39; before running onclick, so HTML escaping alone does not protect the script."""
    calls = [c for c in Page(card(title=NASTY)).onclick if c.startswith("openFeedbackModal(")]
    assert len(calls) == 2
    for call in calls:
        args = json.loads("[" + call.removeprefix("openFeedbackModal(").removesuffix(")") + "]")  # plain JSON strings only
        assert args[0] == "7" and args[2] == NASTY


@pytest.mark.parametrize("field", ["title", "question", "answer", "source"])
def test_fatwa_text_is_escaped(field):
    assert "img" not in Page(card(**{field: NASTY})).tags


@pytest.mark.parametrize("link, shown", [("https://binbaz.org.sa/1", True), ("javascript:alert(1)", False), (float("nan"), False)])
def test_only_web_links_become_buttons(link, shown):
    assert ("<a " in card(links=link)) is shown


@pytest.mark.parametrize("link, key", [
    ("https://www.youtube.com/watch?v=x", "youtube_link"), ("https://youtu.be/x", "youtube_link"),
    ("https://ia800.us.archive.org/x.mp3", "archive_link"), ("https://notarchive.org/x", "original_link"), (None, "original_link"),
])
def test_link_labels(link, key):
    assert daleel.link_label_key(link) == key


def test_model_summary_cannot_add_html():
    assert "img" not in Page(daleel.render_consensus_box(None, "**ok** <img src=x onerror=alert(1)>", "en")).tags


def test_direct_answers_come_first():
    rows = pd.DataFrame([{"fatwa_id": i, "source": "s", "title": f"T{i}", "question": "", "answer": "", "links": "",
                          "embedding_score": 0.1, "reranker_score": 0.1, "retrieval_rank": i, "rerank_rank": i} for i in (1, 2)])
    verdicts = {1: daleel.FatwaJudgement("does-not-answer"), 2: daleel.FatwaJudgement("answers-it")}
    html = daleel.render_results_cards(rows, verdicts, True, lang="en")
    assert html.index("T2") < html.index("T1")


def test_both_languages_have_the_same_texts():
    assert daleel.I18N["ar"].keys() == daleel.I18N["en"].keys()

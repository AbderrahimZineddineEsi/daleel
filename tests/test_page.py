"""The HTML of the results: text from a fatwa, a user or a model must stay text."""
from html.parser import HTMLParser
import json

import pandas as pd
import pytest

from daleel.schemas import FatwaJudgement
from daleel.web.i18n import I18N
from daleel.web.render import fatwa_card, link_label_key, render_consensus_box, render_results_cards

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
    return fatwa_card(pd.Series(row), lang="en")


def test_a_title_cannot_leave_the_vote_button():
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
    assert link_label_key(link) == key


def test_model_summary_cannot_add_html():
    assert "img" not in Page(render_consensus_box(None, "**ok** <img src=x onerror=alert(1)>", "en")).tags


def test_direct_answers_come_first():
    rows = pd.DataFrame([{"fatwa_id": i, "source": "s", "title": f"T{i}", "question": "", "answer": "", "links": "",
                          "embedding_score": 0.1, "reranker_score": 0.1, "retrieval_rank": i, "rerank_rank": i} for i in (1, 2)])
    verdicts = {1: FatwaJudgement("does-not-answer"), 2: FatwaJudgement("answers-it")}
    html = render_results_cards(rows, verdicts, True, lang="en")
    assert html.index("T2") < html.index("T1")


def test_both_languages_have_the_same_texts():
    assert I18N["ar"].keys() == I18N["en"].keys()


def test_a_search_from_the_page_fills_every_part(make_engine, tmp_path, monkeypatch):
    """Runs the page's own search function with the page's own default settings, then votes on a result."""
    from daleel.config import Settings
    from daleel.feedback import get_feedback_count
    from daleel.stages import judge
    from daleel.web.page import build_ui

    class Laya:
        def predict(self, state, schema):
            return {"answers": {"relevance": {"choice": "answers-it", "probabilities": {"answers-it": 0.9, "does-not-answer": 0.1}}}}

    monkeypatch.setattr(judge, "get_laya_agent", lambda *a, **k: Laya())
    ui = build_ui(make_engine(), Settings(tmp_path))
    handlers = {f.name: f for f in ui.fns.values()}
    inputs = [getattr(c, "value", None) for c in handlers["search"].inputs]
    updates = list(handlers["search"].fn("ما حكم الصيام؟", *inputs[1:], progress=lambda *a, **k: None))
    question, timings, retrieved, reranked, cards, error, state = updates[-1]
    assert cards.count("<article") == 6 and "answers-it" in reranked and "title 3" in retrieved and error == ""
    handlers["handle_modal_feedback"].fn(state, json.dumps({"fid": next(iter(state["candidates"])), "type": "up"}))
    assert get_feedback_count(tmp_path) == 1


def test_the_public_demo_offers_no_api_keys_and_no_votes(make_engine, tmp_path):
    from daleel.config import Settings
    from daleel.web.page import HIDE_VOTES_CSS, build_ui

    def page(public_demo):
        parts = build_ui(make_engine(), Settings(tmp_path, public_demo=public_demo)).blocks.values()
        ai = next(p for p in parts if "API key needed" in str(getattr(p, "label", "")))
        judge = next(p for p in parts if getattr(p, "label", "") == "Judge")
        style = next(p.value for p in parts if "<style>" in str(getattr(p, "value", "")))
        return ai.visible, len(judge.choices), HIDE_VOTES_CSS in style

    assert page(False) == (True, 3, False)
    assert page(True) == (False, 1, True)


def test_the_page_script_runs_on_load(make_engine, tmp_path):
    """It used to be a <script> inside gr.HTML, which browsers never run: the vote buttons did nothing."""
    from daleel.config import Settings
    from daleel.web.page import build_ui

    ui = build_ui(make_engine(), Settings(tmp_path))
    on_load = [f.js for f in ui.fns.values() if any(event == "load" for _, event in f.targets)]
    assert any("window.openFeedbackModal = " in str(js) for js in on_load)
    assert not any("<script" in str(getattr(b, "value", "")) for b in ui.blocks.values())


def test_switching_the_language_keeps_the_results(make_engine, tmp_path):
    from daleel.config import Settings
    from daleel.web.page import build_ui

    toggle = next(f.fn for f in build_ui(make_engine(), Settings(tmp_path)).fns.values() if f.name == "toggle_language")
    before, after = toggle("ar", {}), toggle("ar", {"query": "q", "candidates": {}})
    assert before[0] == after[0] == "en"
    assert "Ready to search" in before[-1]["value"] and "value" not in after[-1]

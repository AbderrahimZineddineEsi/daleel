"""Votes are training data, so each one must be saved with the right label."""
import csv
import json

import pytest

from daleel.feedback import FEEDBACK_FILE_CSV, FEEDBACK_FILE_JSONL, FEEDBACK_FINETUNE_JSONL, get_feedback_count, record_user_feedback


def state(verdict):
    return {"query": "q", "search_query": "sq", "candidates": {7: {"source": "s", "title": "t", "answer": "a", "laya_verdict": verdict}}}


@pytest.mark.parametrize("vote, verdict, label, outcome", [
    ("up", "answers-it", "answers-it", "TP"), ("down", "answers-it", "does-not-answer", "FP"),
    ("up", "does-not-answer", "answers-it", "FN"), ("down", "does-not-answer", "does-not-answer", "TN"),
    ("up", None, "answers-it", None), ("up", "unknown", "answers-it", None),
])
def test_label_and_outcome(tmp_path, vote, verdict, label, outcome):
    assert record_user_feedback(tmp_path, state(verdict), "7", vote)
    entry = json.loads((tmp_path / FEEDBACK_FILE_JSONL).read_text(encoding="utf-8"))
    assert (entry["user_label"], entry["outcome"]) == (label, outcome)
    sample = json.loads((tmp_path / FEEDBACK_FINETUNE_JSONL).read_text(encoding="utf-8"))
    assert sample["questions"]["relevance"]["choice"] == label


@pytest.mark.parametrize("fid, vote", [("8", "up"), ("x", "up"), (None, "up"), ("7", "maybe")])
def test_an_invalid_vote_saves_nothing(tmp_path, fid, vote):
    assert not record_user_feedback(tmp_path, state("answers-it"), fid, vote)
    assert get_feedback_count(tmp_path) == 0


def test_votes_are_added_to_the_same_files(tmp_path):
    for note in ("first", "with, comma\nand a new line"):
        record_user_feedback(tmp_path, state("answers-it"), "7", "up", note)
    assert get_feedback_count(tmp_path) == 2
    with open(tmp_path / FEEDBACK_FILE_CSV, encoding="utf-8", newline="") as f:
        assert [r["user_note"] for r in csv.DictReader(f)] == ["first", "with, comma\nand a new line"]

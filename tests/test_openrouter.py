"""Talking to OpenRouter: parsing answers and not repeating calls that cannot succeed."""
import json

import pytest

from daleel import llm
from daleel.llm import extract_json, openrouter_chat


class Reply:
    def __init__(self, status, content="{}"):
        self.status_code, self.text = status, "error text"
        self._data = {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "cost": 0.1}}

    def json(self):
        return self._data


@pytest.fixture
def post(monkeypatch):
    calls = []

    def use(*replies):
        replies = list(replies)

        def fake(url, headers, json, timeout):
            calls.append(json)
            return replies.pop(0) if len(replies) > 1 else replies[0]
        monkeypatch.setattr(llm.requests, "post", fake)
        return calls
    return use


@pytest.mark.parametrize("text, expected", [
    ('{"a": 1}', {"a": 1}),
    ('Sure!\n```json\n{"a": {"b": 1}}\n```\nDone', {"a": {"b": 1}}),
    ('The answer is {"a": 1}.', {"a": 1}),
    ('[{"a": 1}, {"a": 2}]', [{"a": 1}, {"a": 2}]),
    ('```json\n[{"a": 1}, {"a": 2}]\n```', [{"a": 1}, {"a": 2}]),
])
def test_json_is_found_in_a_reply(text, expected):
    assert extract_json(text) == expected


def test_a_reply_without_json_is_an_error():
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_usage_is_reported(post):
    post(Reply(200, '{"x": 1}'))
    data, usage = openrouter_chat("k", "m", "s", "u")
    assert data == {"x": 1} and usage == {"prompt": 3, "completion": 2, "total": 5, "cost": 0.1}


def test_a_model_without_json_mode_is_asked_again_without_it(post):
    calls = post(Reply(400), Reply(200, '{"x": 1}'))
    assert openrouter_chat("k", "m", "s", "u")[0] == {"x": 1}
    assert ["response_format" in c for c in calls] == [True, False]


@pytest.mark.parametrize("status", [401, 402, 403])
def test_a_refused_key_is_tried_once(post, status):
    calls = post(Reply(status))
    with pytest.raises(RuntimeError, match=str(status)):
        openrouter_chat("k", "m", "s", "u")
    assert len(calls) == 1


def test_a_server_error_is_retried(post):
    calls = post(Reply(503), Reply(200, '{"x": 1}'))
    assert openrouter_chat("k", "m", "s", "u")[0] == {"x": 1}
    assert len(calls) == 2

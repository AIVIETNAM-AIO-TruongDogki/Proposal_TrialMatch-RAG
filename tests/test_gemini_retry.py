"""Retry rules of gemini.chat_json, with a faked client (no network, no quota)."""

from __future__ import annotations

import itertools
import sys
import types

import pytest

sys.path.insert(0, ".")

from src.extraction import gemini


def setup(monkeypatch, n_keys, outcomes):
    """`outcomes`: HTTP error code, or None for a good answer, per attempt."""
    keys = [f"k{i}" for i in range(n_keys)]
    calls, sleeps, left = [], [], iter(outcomes)

    def client(api_key, http_options):
        def generate_content(**kwargs):
            calls.append(api_key)
            code = next(left)
            if code:
                raise gemini.errors.APIError(code, {"error": {"code": code, "message": "x"}})
            return types.SimpleNamespace(text='{"ok": true}', usage_metadata=None)
        return types.SimpleNamespace(models=types.SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(gemini, "KEYS", keys)
    monkeypatch.setattr(gemini, "_cycle", itertools.cycle(keys))
    monkeypatch.setattr(gemini.genai, "Client", client)
    monkeypatch.setattr(gemini.time, "sleep", sleeps.append)
    return calls, sleeps


def ask():
    return gemini.chat_json("m", "s", "u", {"type": "object"})[0]


def test_single_key_survives_an_overload(monkeypatch):
    calls, _ = setup(monkeypatch, 1, [503, 503, None])
    assert ask() == {"ok": True} and len(calls) == 3


@pytest.mark.parametrize("n_keys, code, expected", [
    (1, 503, 3),    # gives up after MIN_ATTEMPTS
    (1, 429, 1),    # an exhausted key is not waited for
    (5, 503, 5),    # with enough keys, one attempt per key as before
    (5, 429, 5),
    (5, 400, 1),    # not transient
])
def test_attempts_before_giving_up(monkeypatch, n_keys, code, expected):
    calls, sleeps = setup(monkeypatch, n_keys, [code] * 9)
    with pytest.raises(gemini.GeminiError):
        ask()
    assert len(calls) == expected and len(sleeps) == expected - 1

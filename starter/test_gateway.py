"""Offline unit tests for gateway routing, loop-guarded fallback, and cost estimation."""
from __future__ import annotations

from unittest.mock import patch

import pytest

import gateway_app as gw


def _fake_response(text: str, prompt_tokens: int = 20, completion_tokens: int = 10) -> dict:
    return {
        "choices": [{"message": {"content": text}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }


def test_pick_model_routes_easy_and_hard():
    assert gw.pick_model("easy") == gw.EASY_MODEL
    assert gw.pick_model("HARD") == gw.HARD_MODEL


def test_pick_model_rejects_unknown_task():
    with pytest.raises(ValueError, match="Unknown task"):
        gw.pick_model("medium")


def test_primary_success_does_not_fallback():
    with patch.object(gw.litellm, "completion", return_value=_fake_response("positive")) as mock_call:
        res = gw.call_model_with_meta("ollama_chat/llama3.1:8b", "hi", fallback_model="ollama_chat/gemma4:12b-it-q4_K_M")

    assert res.text == "positive"
    assert res.model_requested == "ollama_chat/llama3.1:8b"
    assert res.model_used == "ollama_chat/llama3.1:8b"
    assert res.fell_back is False
    assert res.cost_usd == 0.0
    assert mock_call.call_count == 1


def test_falls_back_on_primary_error():
    calls: list[str] = []

    def fake_completion(**kwargs):
        calls.append(kwargs["model"])
        if kwargs["model"] == "gpt-4o":
            raise RuntimeError("503 Service Unavailable")
        return _fake_response("fallback answer", prompt_tokens=30, completion_tokens=15)

    with patch.object(gw.litellm, "completion", side_effect=fake_completion):
        res = gw.call_model_with_meta("gpt-4o", "explain bug", fallback_model="ollama_chat/llama3.1:8b")

    assert calls == ["gpt-4o", "ollama_chat/llama3.1:8b"]
    assert res.text == "fallback answer"
    assert res.model_requested == "gpt-4o"
    assert res.model_used == "ollama_chat/llama3.1:8b"
    assert res.fell_back is True
    assert "503 Service Unavailable" in (res.primary_error or "")


def test_falls_back_on_timeout():
    calls: list[str] = []

    def fake_completion(**kwargs):
        calls.append(kwargs["model"])
        if len(calls) == 1:
            raise TimeoutError("request timed out")
        return _fake_response("recovered")

    with patch.object(gw.litellm, "completion", side_effect=fake_completion):
        res = gw.call_model_with_meta("ollama_chat/gemma4:12b-it-q4_K_M", "code", fallback_model="ollama_chat/llama3.1:8b")

    assert calls == ["ollama_chat/gemma4:12b-it-q4_K_M", "ollama_chat/llama3.1:8b"]
    assert res.fell_back is True
    assert res.text == "recovered"


def test_loop_guard_prevents_self_fallback():
    with patch.object(gw.litellm, "completion", side_effect=RuntimeError("boom")) as mock_call:
        with pytest.raises(RuntimeError, match="boom"):
            gw.call_model_with_meta(
                "ollama_chat/llama3.1:8b",
                "hi",
                fallback_model="ollama_chat/llama3.1:8b",
            )

    assert mock_call.call_count == 1


def test_loop_guard_stops_when_both_primary_and_fallback_fail():
    calls: list[str] = []

    def always_fail(**kwargs):
        calls.append(kwargs["model"])
        raise ConnectionError(f"{kwargs['model']} down")

    with patch.object(gw.litellm, "completion", side_effect=always_fail):
        with pytest.raises(ConnectionError, match="down"):
            gw.call_model_with_meta(
                "ollama_chat/gemma4:12b-it-q4_K_M",
                "code",
                fallback_model="ollama_chat/llama3.1:8b",
            )

    assert calls == ["ollama_chat/gemma4:12b-it-q4_K_M", "ollama_chat/llama3.1:8b"]


def test_estimate_cost_local_vs_hosted():
    assert gw.estimate_cost_usd("ollama_chat/llama3.1:8b", 1000, 500) == 0.0
    assert gw.estimate_cost_usd("ollama/llama3.1:8b", 1000, 500) == 0.0
    # gpt-4o: $2.50 / 1M input + $10.00 / 1M output
    expected = (1000 * 2.50 + 500 * 10.00) / 1_000_000.0
    assert gw.estimate_cost_usd("gpt-4o", 1000, 500) == pytest.approx(expected)

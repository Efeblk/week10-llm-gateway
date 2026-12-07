"""AI-Native Teams — LLM gateway, task-aware routing, and loop-guarded fallback (Week 10).

Two LLM tasks of different difficulty, both routed through ONE LiteLLM choke point
(`call_model_with_meta` / `call_model`) so routing, fallbacks, timeouts, and cost/latency
telemetry live in one place.

Configuration (all via environment variables — never commit API keys):
    EASY_MODEL       Default: ollama_chat/qwen3:1.7b    (fast/cheap 1.7B local tier)
    HARD_MODEL       Default: ollama_chat/llama3.1:8b   (stronger 8B local tier)
    FALLBACK_MODEL   Default: ollama_chat/qwen3:1.7b    (used if primary errors/times out)
    OLLAMA_API_BASE  Default: http://127.0.0.1:11434
    REQUEST_TIMEOUT  Default: 60 (seconds)

Setup:
    pip install -r requirements.txt
    python gateway_app.py
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import litellm

litellm.suppress_debug_info = True

# Configurable via environment variables; local Ollama defaults require no API keys.
EASY_MODEL = os.getenv("EASY_MODEL", "ollama_chat/qwen3:1.7b")
HARD_MODEL = os.getenv("HARD_MODEL", "ollama_chat/llama3.1:8b")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "ollama_chat/qwen3:1.7b")
OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://127.0.0.1:11434")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "60"))

# Published per-1M-token list prices (USD) for hosted-cost calculation & projections.
# Local Ollama models always have $0.00 API cost.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # (input_usd_per_1m, output_usd_per_1m)
    "gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "openai/gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "gemini/gemini-2.5-flash": (0.15, 0.60),
    "gemini/gemini-2.5-pro": (1.25, 10.00),
}


@dataclass
class CallResult:
    """Structured telemetry returned by the gateway choke point."""

    text: str
    model_requested: str
    model_used: str
    fell_back: bool
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    primary_error: str | None = None


def is_local_model(model: str) -> bool:
    """Return True if the model runs locally (e.g. Ollama) with $0 API cost."""
    return model.startswith(("ollama/", "ollama_chat/"))


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    response: Any = None,
) -> float:
    """Estimate request cost in USD using local=$0, LiteLLM cost map, or published list prices."""
    if is_local_model(model):
        return 0.0

    if model in MODEL_PRICING_PER_1M:
        in_rate, out_rate = MODEL_PRICING_PER_1M[model]
        return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0

    if response is not None:
        try:
            return float(litellm.completion_cost(completion_response=response))
        except Exception:  # noqa: BLE001
            pass

    return 0.0


def _extract_usage(resp: Any) -> tuple[int, int]:
    """Safely extract (prompt_tokens, completion_tokens) from a LiteLLM response."""
    usage = resp.get("usage") if isinstance(resp, dict) else getattr(resp, "usage", None)
    if usage is None:
        return 0, 0
    if isinstance(usage, dict):
        return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    return (
        int(getattr(usage, "prompt_tokens", 0) or 0),
        int(getattr(usage, "completion_tokens", 0) or 0),
    )


def _extract_text(resp: Any) -> str:
    """Safely extract assistant text from a LiteLLM response."""
    choices = resp["choices"] if isinstance(resp, dict) else resp.choices
    first = choices[0]
    message = first["message"] if isinstance(first, dict) else first.message
    content = message["content"] if isinstance(message, dict) else message.content
    return (content or "").strip()


def pick_model(task: str) -> str:
    """Map task difficulty to its configured model."""
    normalized = task.strip().lower()
    if normalized == "easy":
        return EASY_MODEL
    if normalized == "hard":
        return HARD_MODEL
    raise ValueError(f"Unknown task '{task}'. Expected 'easy' or 'hard'.")


def call_model_with_meta(
    model: str,
    prompt: str,
    *,
    fallback_model: str | None = None,
    timeout: float | None = None,
    fallback_timeout: float | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.0,
    _tried: frozenset[str] = frozenset(),
) -> CallResult:
    """Single choke point for all model calls — route, log, and fall back here.

    Loop guard: `_tried` tracks every model already attempted in this call chain.
    If the primary fails or times out, we fall back to `fallback_model` at most once
    and ONLY if `fallback_model` has not already been attempted.
    """
    effective_fallback = FALLBACK_MODEL if fallback_model is None else fallback_model
    effective_timeout = REQUEST_TIMEOUT if timeout is None else timeout
    next_tried = _tried | {model}

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "timeout": effective_timeout,
        "temperature": temperature,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if is_local_model(model):
        kwargs["api_base"] = OLLAMA_API_BASE
        if "qwen3" in model.lower():
            kwargs["think"] = False

    started = time.perf_counter()
    try:
        resp = litellm.completion(**kwargs)
        elapsed = time.perf_counter() - started
        prompt_tokens, completion_tokens = _extract_usage(resp)
        cost = estimate_cost_usd(model, prompt_tokens, completion_tokens, response=resp)
        return CallResult(
            text=_extract_text(resp),
            model_requested=model,
            model_used=model,
            fell_back=False,
            latency_s=elapsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
        )
    except Exception as exc:  # noqa: BLE001
        if effective_fallback and effective_fallback not in next_tried:
            print(
                f"[gateway] primary model={model} failed ({type(exc).__name__}: {exc}); "
                f"falling back to {effective_fallback}"
            )
            fb_result = call_model_with_meta(
                effective_fallback,
                prompt,
                fallback_model=effective_fallback,
                timeout=REQUEST_TIMEOUT if fallback_timeout is None else fallback_timeout,
                fallback_timeout=fallback_timeout,
                max_tokens=max_tokens,
                temperature=temperature,
                _tried=next_tried,
            )
            fb_result.model_requested = model
            fb_result.fell_back = True
            fb_result.primary_error = f"{type(exc).__name__}: {exc}"
            return fb_result
        raise


def call_model(model: str, prompt: str) -> str:
    """Convenience wrapper returning only the text output from the gateway."""
    return call_model_with_meta(model, prompt).text


def route_with_meta(
    task: str,
    prompt: str,
    *,
    fallback_model: str | None = None,
    max_tokens: int | None = None,
) -> CallResult:
    """Route a task to EASY_MODEL or HARD_MODEL and log latency & cost."""
    model = pick_model(task)
    result = call_model_with_meta(
        model,
        prompt,
        fallback_model=fallback_model,
        max_tokens=max_tokens,
    )
    print(
        f"[{task}] requested={result.model_requested} used={result.model_used} "
        f"fallback={result.fell_back} latency={result.latency_s:.2f}s "
        f"tokens={result.prompt_tokens}/{result.completion_tokens} "
        f"cost=${result.cost_usd:.6f}"
    )
    return result


def route(task: str, prompt: str) -> str:
    """Route a task through the gateway and return the response text."""
    return route_with_meta(task, prompt).text


# --- The two tasks -----------------------------------------------------------------
def classify_sentiment(review: str) -> str:  # EASY
    return route(
        "easy",
        "Classify the sentiment of the review below. "
        "Reply with exactly one word: positive, negative, or neutral.\n"
        f"Review: {review}",
    )


def explain_bug(code: str) -> str:  # HARD
    return route(
        "hard",
        "Explain the bug in this Python code concisely (2-4 sentences) and provide the fixed code:\n"
        f"```python\n{code}\n```",
    )


if __name__ == "__main__":
    print(classify_sentiment("This product totally changed my morning routine!"))
    print(explain_bug("def avg(xs): return sum(xs) / len(xs)  # crashes on []"))

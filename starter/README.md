# Starter — LLM Gateway & Routing

Two LLM tasks (easy: sentiment classification, hard: Python bug explanation) routed through one `call_model_with_meta` / `call_model` choke point via **LiteLLM**.

## Setup & Run

```bash
pip install -r requirements.txt pytest

# Offline tests (mocks LiteLLM — no Ollama or API keys needed)
pytest -v

# Live demo using local Ollama defaults ($0 cost)
python gateway_app.py

# Full 20-input benchmark + strong-model baseline + live fallback verification
python benchmark.py
```

All model IDs and provider keys are read from environment variables (`EASY_MODEL`, `HARD_MODEL`, `FALLBACK_MODEL`, `REQUEST_TIMEOUT`, `OLLAMA_API_BASE`, and provider keys such as `OPENAI_API_KEY` if using hosted models). Never commit API keys.

## Files

- `gateway_app.py` — Task-aware routing (`pick_model`, `route`), loop-guarded fallback (`call_model_with_meta`), and token/cost telemetry.
- `test_gateway.py` — 8 offline unit tests covering routing, error/timeout fallback, loop prevention, and cost calculation.
- `benchmark.py` — Runs 10 easy + 10 hard routed inputs, 10 strong-model baseline runs, and live error/timeout fallback demos, writing outputs to `../results/`.

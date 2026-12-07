# Week 10 — AI-Native Teams: LLM Gateway, Routing & Cost

Task-aware LLM gateway built with **LiteLLM** (`starter/gateway_app.py`) routing an easy task (sentiment classification) to a fast small model (`ollama_chat/qwen3:1.7b`) and a hard task (Python bug explanation) to a stronger model (`ollama_chat/llama3.1:8b`), with a single choke point, loop-guarded fallback on error/timeout, unit tests, and a 20-input (+ baseline & live fallback) benchmark.

## Quick Start

```bash
cd starter
python -m venv ../.venv
# Windows PowerShell: ..\.venv\Scripts\Activate.ps1
# macOS/Linux: source ../.venv/bin/activate
pip install -r requirements.txt pytest

# 1. Run offline unit tests (no Ollama or API keys required)
pytest -v

# 2. Run with local Ollama defaults ($0 API cost)
ollama serve   # in another terminal (with qwen3:1.7b and llama3.1:8b pulled)
python gateway_app.py

# 3. Reproduce the full 20-input benchmark + strong-model baseline + live fallback demo
python benchmark.py
```

## Configuration (Environment Variables Only — No Committed Secrets)

Override any model or provider via environment variables without modifying code:

| Variable | Default | Purpose |
| --- | --- | --- |
| `EASY_MODEL` | `ollama_chat/qwen3:1.7b` | Small/fast model for easy tasks |
| `HARD_MODEL` | `ollama_chat/llama3.1:8b` | Stronger model for hard tasks |
| `FALLBACK_MODEL` | `ollama_chat/qwen3:1.7b` | Fallback model on primary error or timeout |
| `OLLAMA_API_BASE` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `REQUEST_TIMEOUT` | `60` | Request timeout in seconds |

To point a route at a hosted provider (e.g. OpenAI or Gemini), export the provider key and override the model ID:

```bash
export OPENAI_API_KEY="sk-..."
export HARD_MODEL="gpt-4o"
python gateway_app.py
```

## Repository Contents

- [`starter/gateway_app.py`](starter/gateway_app.py) — LiteLLM gateway (`pick_model`, loop-guarded `call_model_with_meta`, `route`, `classify_sentiment`, `explain_bug`).
- [`starter/test_gateway.py`](starter/test_gateway.py) — 8 offline pytest unit tests covering routing, error/timeout fallback, loop guards, and cost calculation.
- [`starter/benchmark.py`](starter/benchmark.py) — Runs 10 easy + 10 hard routed inputs, 10 strong-model baseline runs, and 2 live fallback proofs.
- [`results/`](results/) — Raw CSV/JSON telemetry from the benchmark run (`routed_runs.csv`, `baseline_runs.csv`, `fallback_demo.json`, `summary.json`).
- [`writeup.md`](writeup.md) — Routing config, benchmark results table, routing policy & projected savings, and reflection.

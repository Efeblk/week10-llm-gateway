# Week 10 — AI-Native Teams: Gateway, Routing & Cost Writeup

- **Repository:** https://github.com/Efeblk/week10-llm-gateway
- **Gateway implementation:** [`starter/gateway_app.py`](starter/gateway_app.py)
- **Offline tests:** [`starter/test_gateway.py`](starter/test_gateway.py) (`pytest -v` → **8 passed, 0 failed**)
- **Benchmark script & raw logs:** [`starter/benchmark.py`](starter/benchmark.py), [`results/routed_runs.csv`](results/routed_runs.csv), [`results/baseline_runs.csv`](results/baseline_runs.csv), [`results/fallback_demo.json`](results/fallback_demo.json), [`results/summary.json`](results/summary.json)

---

## 1. Routing & Fallback Configuration

All model calls pass through a single LiteLLM choke point (`call_model_with_meta` in `starter/gateway_app.py`). Configuration is driven entirely by environment variables — no API keys are hard-coded or committed.

| Setting (env var) | Default value | Role |
| --- | --- | --- |
| `EASY_MODEL` | `ollama_chat/qwen3:1.7b` | Fast, small 1.7B local model for one-word sentiment classification (`think=False` to avoid reasoning-token overhead) |
| `HARD_MODEL` | `ollama_chat/llama3.1:8b` | Stronger 8B local model for multi-step Python bug diagnosis and fixes |
| `FALLBACK_MODEL` | `ollama_chat/qwen3:1.7b` | Fallback target used on primary error or timeout |
| `OLLAMA_API_BASE` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `REQUEST_TIMEOUT` | `60` (seconds) | Per-request timeout passed to `litellm.completion` |

### Routing & Loop-Guard Rules
1. **Task-aware routing (`pick_model`):** `"easy"` → `EASY_MODEL`; `"hard"` → `HARD_MODEL`; any unknown task raises `ValueError` immediately rather than silently falling through.
2. **One-shot loop-guarded fallback (`call_model_with_meta`):**
   - Tracks `_tried: frozenset[str]` across the call chain.
   - If the primary model raises any exception (provider error, missing model, HTTP 5xx, or timeout), the gateway retries **at most once** against `FALLBACK_MODEL` — **only if `FALLBACK_MODEL not in next_tried`**.
   - If `primary == FALLBACK_MODEL`, or if the fallback also fails, the exception propagates immediately (zero infinite loops).
   - Verified both offline (`test_gateway.py`, 8/8 passing) and **live** via `benchmark.py` (`results/fallback_demo.json`):
     - **Forced missing model** (`ollama_chat/nonexistent-primary-model` → `NotFoundError`) fell back cleanly to `ollama_chat/qwen3:1.7b` in `0.054 s` (`"Positive"`).
     - **Forced timeout** (`ollama_chat/llama3.1:8b` with `timeout=0.001 s` → `litellm.Timeout`) fell back cleanly to `ollama_chat/qwen3:1.7b` in `0.061 s` (`"Positive"`).
     - *(Also observed organically during model selection: `gemma4:12b-it-q4_K_M` exceeded the RTX 4070 SUPER's 8.6 GB free VRAM, spilled to CPU, timed out at 60.0 s, and triggered our live fallback to `llama3.1:8b`.)*

---

## 2. Benchmark Results (20 Routed Runs + 10 Strong-Model Baselines)

Measured locally via LiteLLM + Ollama on an **NVIDIA RTX 4070 SUPER (12 GB VRAM)** across **10 sentiment reviews** (4 positive, 3 negative, 3 neutral) and **10 Python bug snippets** (`division_by_zero`, `mutable_default`, `mutate_while_iterating`, `late_binding_closure`, `shallow_list_aliasing`, `sql_injection`, `index_out_of_range`, `identity_vs_equality`, `closed_file_read`, `dict_mutated_during_iteration`).

### Per-Route Summary

| Route | Model | Runs | Quality (Manual Audit) | Mean Latency (All / Warm*) | Median Latency | Mean Tokens (In / Out) | Actual Local Cost / Req | Hosted-Equiv. Cost / Req (`gpt-4o-mini` / `gpt-4o`) |
| --- | --- | ---: | --- | --- | ---: | --- | ---: | --- |
| **Easy (routed)** | `ollama_chat/qwen3:1.7b` | 10 | **10/10** (3/3 neutral) | `0.292 s` / **`0.050 s`** | `0.051 s` | `54.4 / 2.0` | **$0.000000** | `$0.0000094` / `$0.0001560` |
| **Hard (routed)** | `ollama_chat/llama3.1:8b` | 10 | **9/10** diagnosis, **10/10** fix | **`1.415 s`** / `1.400 s` | `1.414 s` | `60.3 / 118.5` | **$0.000000** | `$0.0000801` / `$0.0013358` |
| **Easy baseline (always strong)** | `ollama_chat/llama3.1:8b` | 10 | **10/10** (3/3 neutral) | `0.057 s` / `0.056 s` | `0.056 s` | `48.1 / 2.0` | **$0.000000** | — / `$0.0001403` |

*\*Warm mean excludes run #1 on `qwen3:1.7b` (`2.474 s`), which included cold model load into VRAM; runs 2–10 averaged `0.050 s` (`46–55 ms`).*

### Manual Quality Audit Notes
- **Easy route (`qwen3:1.7b`):** **10/10** exact sentiment matches, including all 3 neutral cases (`easy_03`, `easy_06`, `easy_09`), once thinking mode was disabled (`think=False`).
- **Hard route (`llama3.1:8b`):** All 10 fixed code blocks resolved the bug, and **9/10** explanations were accurate. Manual inspection caught a subtle flaw that the keyword check missed: on `hard_09_closed_file_read`, the model claimed the file was *"not properly closed after it is read"* instead of already closed upon exiting `with` (even though its corrected code fixed the bug), and on `hard_01_division_by_zero` its optional side note incorrectly suggested `statistics.mean([])` handles empty lists.

---

## 3. Recommended Routing Policy & Projected Savings

### Recommended Policy
1. **Route `easy` (classification, tagging, extraction) → small/local tier (`qwen3:1.7b` locally at `$0`, or `gpt-4o-mini` if hosted).** It matched the stronger model's **10/10** accuracy at `~50 ms` warm latency while using 73% less VRAM (`1.3 GB` vs `4.9 GB`).
2. **Route `hard` (debugging, code review, multi-step reasoning) → strong tier (`llama3.1:8b` locally, or `gpt-4o` / frontier hosted model for higher diagnosis accuracy).** Keep `max_tokens` bounded (e.g., `250–300`) because **88.7% of a hard request's hosted cost** (`$0.001185` of `$0.001336`) comes from output tokens.
3. **Always configure a distinct fallback model with a strict one-retry loop guard and sensible timeout.** For production hosted deployments, pair a hosted strong primary (`gpt-4o`) with a distinct hosted or local fallback (`gpt-4o-mini` or local Ollama) so provider outages degrade gracefully instead of failing hard.

### Projected Savings vs. "Always Use the Strong Model"

Using published OpenAI list prices (`gpt-4o`: `$2.50 / 1M` input, `$10.00 / 1M` output; `gpt-4o-mini`: `$0.15 / 1M` input, `$0.60 / 1M` output) applied to our **exact measured token counts** (`easy` on strong = `$0.00014025/req`, `easy` on mini = `$0.00000936/req`, `hard` on strong = `$0.00133575/req`):

| Traffic Mix (Easy / Hard) | Always Strong (`gpt-4o`) per 1,000 req | Hybrid Routed (Local Easy `$0` + Hosted Hard) | Hybrid Savings | All-Hosted Tiered (`4o-mini` Easy + `4o` Hard) | Tiered Savings |
| --- | ---: | ---: | ---: | ---: | ---: |
| **50 / 50** (benchmark ratio) | `$0.7380` | `$0.6679` | **9.5%** | `$0.6726` | **8.9%** |
| **80 / 20** (typical product mix) | `$0.3794` | `$0.2672` | **29.6%** | `$0.2746` | **27.6%** |
| **95 / 5** (high-volume triage) | `$0.2000` | `$0.0668` | **66.6%** | `$0.0757` | **62.2%** |

- **Per easy request:** routing saves **100%** (local Ollama) or **93.3%** (`gpt-4o-mini` vs `gpt-4o`).
- **Key insight:** Because hard requests generate ~60× more output tokens (`118.5` vs `2.0`), total dollar savings scale strongly with the share of easy traffic — and when both models run locally (`$0` API cost), routing still wins on GPU memory footprint and throughput.
- **Measurement caveats:** Local GPU latency (`~50 ms` warm) reflects single-user localhost inference rather than multi-tenant network latency, and hosted cost projections assume similar tokenization across models; 10 inputs per task is a small sample that should be expanded into a continuous eval suite in production.

---

## 4. What I Learned

Putting a single LiteLLM gateway between the application and model providers turns model selection, timeouts, fallbacks, and cost tracking into shared infrastructure rather than scattered SDK calls. Measuring actual runs immediately surfaced operational realities I would not have guessed upfront — a 12B model silently spilled off GPU VRAM and hit our 60-second timeout (proving the fallback path live), cold-start loading skewed first-request latency by 50×, and output tokens accounted for nearly 89% of projected hard-task spend. It also showed that automated keyword checks can flatter model outputs (missing a backwards explanation on `closed_file_read` whose code patch happened to be right), so cost-optimization policies must be paired with real quality audits. Treating LLM calls as team infrastructure means managing them with the same discipline as databases or queues: environment-driven config with no committed secrets, strict loop-guarded fallbacks, per-route telemetry, and continuous regression evals.

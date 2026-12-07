"""Run the Week 10 benchmark: 10 easy + 10 hard routed runs, strong-model baseline, and live fallback demo.

Outputs are saved under ../results/:
  - routed_runs.csv      (20 routed runs: 10 easy + 10 hard)
  - baseline_runs.csv    (10 easy inputs run on HARD_MODEL for always-strong comparison)
  - fallback_demo.json   (live forced-error & forced-timeout fallback proof)
  - summary.json         (aggregated latency, tokens, local cost, and hosted-equivalent projections)
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from statistics import mean, median

import gateway_app as gw

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

EASY_CASES: list[tuple[str, str]] = [
    ("positive", "This product completely transformed my morning routine, worth every penny!"),
    ("negative", "Arrived broken in a crushed box and customer support never replied."),
    ("neutral", "The package arrived on Tuesday and includes a standard USB-C cable."),
    ("positive", "Super lightweight, easy to set up, and battery life lasts all week."),
    ("negative", "Crashes every time I open settings. Completely unusable after the update."),
    ("neutral", "It is 15 cm tall and weighs about 400 grams, matching the spec sheet."),
    ("positive", "Best noise-cancelling headphones I have owned—flights are peaceful now."),
    ("negative", "Overpriced for the build quality; the hinge snapped after two weeks."),
    ("neutral", "Contains three compartments and comes in black or navy blue."),
    ("positive", "Fast shipping, clear instructions, and works seamlessly with my laptop."),
]

HARD_CASES: list[tuple[str, list[str], str]] = [
    (
        "division_by_zero",
        ["zero", "empty", "len"],
        "def avg(xs):\n    return sum(xs) / len(xs)",
    ),
    (
        "mutable_default",
        ["mutable", "default", "shared"],
        "def add_item(item, bucket=[]):\n    bucket.append(item)\n    return bucket",
    ),
    (
        "mutate_while_iterating",
        ["skip", "iterat", "remove", "modif"],
        "def drop_evens(nums):\n    for n in nums:\n        if n % 2 == 0:\n            nums.remove(n)\n    return nums",
    ),
    (
        "late_binding_closure",
        ["closure", "late", "bound", "last", "same"],
        "funcs = [lambda: i for i in range(5)]\nprint([f() for f in funcs])",
    ),
    (
        "shallow_list_aliasing",
        ["same", "reference", "alias", "row", "cop"],
        "grid = [[0] * 3] * 3\ngrid[0][0] = 1\nprint(grid)",
    ),
    (
        "sql_injection",
        ["injection", "parameter", "placeholder"],
        "def find_user(cursor, name):\n    cursor.execute(f\"SELECT * FROM users WHERE name = '{name}'\")\n    return cursor.fetchall()",
    ),
    (
        "index_out_of_range",
        ["index", "range", "len(arr) - 1", "bound"],
        "def is_sorted(arr):\n    for i in range(len(arr)):\n        if arr[i] > arr[i + 1]:\n            return False\n    return True",
    ),
    (
        "identity_vs_equality",
        ["==", "identity", "is"],
        "def is_admin(role):\n    return role is 'admin'",
    ),
    (
        "closed_file_read",
        ["closed", "with", "indent"],
        "def load_text(path):\n    with open(path) as f:\n        pass\n    return f.read()",
    ),
    (
        "dict_mutated_during_iteration",
        ["size", "iterat", "del", "RuntimeError"],
        "def prune_zeros(d):\n    for k, v in d.items():\n        if v == 0:\n            del d[k]\n    return d",
    ),
]


def _normalize_sentiment(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip().lower()
    m = re.search(r"\b(positive|negative|neutral)\b", cleaned)
    return m.group(1) if m else cleaned[:30]


def _score_bug_answer(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return any(kw.lower() in low for kw in keywords)


def _hosted_equivalent_cost(ref_model: str, prompt_tokens: int, completion_tokens: int) -> float:
    return gw.estimate_cost_usd(ref_model, prompt_tokens, completion_tokens)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Warm up both models with a single tiny call? No — keep honest cold/warm timing,
    # and record run index so first-call model load time is transparent!
    routed_rows: list[dict] = []

    print("=== Running 10 EASY (sentiment) routed calls ===")
    for idx, (expected, review) in enumerate(EASY_CASES, start=1):
        prompt = (
            "Classify the sentiment of the review below. "
            "Reply with exactly one word: positive, negative, or neutral.\n"
            f"Review: {review}"
        )
        res = gw.route_with_meta("easy", prompt, max_tokens=16)
        pred = _normalize_sentiment(res.text)
        correct = pred == expected
        routed_rows.append(
            {
                "task": "easy",
                "case_id": f"easy_{idx:02d}",
                "expected": expected,
                "prediction": pred,
                "passed": correct,
                "model_requested": res.model_requested,
                "model_used": res.model_used,
                "fell_back": res.fell_back,
                "latency_s": round(res.latency_s, 4),
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "actual_cost_usd": round(res.cost_usd, 8),
                "proj_gpt4o_mini_usd": round(
                    _hosted_equivalent_cost("gpt-4o-mini", res.prompt_tokens, res.completion_tokens), 8
                ),
                "proj_gpt4o_usd": round(
                    _hosted_equivalent_cost("gpt-4o", res.prompt_tokens, res.completion_tokens), 8
                ),
                "raw_output": res.text.replace("\n", " ")[:400],
            }
        )

    print("\n=== Running 10 HARD (bug explanation) routed calls ===")
    for idx, (bug_name, keywords, code) in enumerate(HARD_CASES, start=1):
        prompt = (
            "Explain the bug in this Python code concisely (2-4 sentences) and provide the fixed code:\n"
            f"```python\n{code}\n```"
        )
        res = gw.route_with_meta("hard", prompt, max_tokens=300)
        passed = _score_bug_answer(res.text, keywords)
        routed_rows.append(
            {
                "task": "hard",
                "case_id": f"hard_{idx:02d}_{bug_name}",
                "expected": bug_name,
                "prediction": "identified" if passed else "missed",
                "passed": passed,
                "model_requested": res.model_requested,
                "model_used": res.model_used,
                "fell_back": res.fell_back,
                "latency_s": round(res.latency_s, 4),
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "actual_cost_usd": round(res.cost_usd, 8),
                "proj_gpt4o_mini_usd": round(
                    _hosted_equivalent_cost("gpt-4o-mini", res.prompt_tokens, res.completion_tokens), 8
                ),
                "proj_gpt4o_usd": round(
                    _hosted_equivalent_cost("gpt-4o", res.prompt_tokens, res.completion_tokens), 8
                ),
                "raw_output": res.text.replace("\n", " ")[:400],
            }
        )

    print("\n=== Running 10 EASY baseline calls on HARD_MODEL (always-strong baseline) ===")
    baseline_rows: list[dict] = []
    for idx, (expected, review) in enumerate(EASY_CASES, start=1):
        prompt = (
            "Classify the sentiment of the review below. "
            "Reply with exactly one word: positive, negative, or neutral.\n"
            f"Review: {review}"
        )
        res = gw.call_model_with_meta(gw.HARD_MODEL, prompt, max_tokens=16)
        pred = _normalize_sentiment(res.text)
        correct = pred == expected
        print(
            f"[baseline-easy] model={res.model_used} pred={pred} expected={expected} "
            f"latency={res.latency_s:.2f}s tokens={res.prompt_tokens}/{res.completion_tokens}"
        )
        baseline_rows.append(
            {
                "task": "easy_on_hard",
                "case_id": f"baseline_easy_{idx:02d}",
                "expected": expected,
                "prediction": pred,
                "passed": correct,
                "model_requested": res.model_requested,
                "model_used": res.model_used,
                "fell_back": res.fell_back,
                "latency_s": round(res.latency_s, 4),
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "actual_cost_usd": round(res.cost_usd, 8),
                "proj_gpt4o_usd": round(
                    _hosted_equivalent_cost("gpt-4o", res.prompt_tokens, res.completion_tokens), 8
                ),
                "raw_output": res.text.replace("\n", " ")[:200],
            }
        )

    print("\n=== Running LIVE fallback verification ===")
    fallback_demo: dict[str, dict] = {}
    # 1. Forced provider/model error
    fb_err = gw.call_model_with_meta(
        "ollama_chat/nonexistent-primary-model",
        "Reply with one word: positive, negative, or neutral.\nReview: Great service!",
        fallback_model=gw.FALLBACK_MODEL,
        max_tokens=16,
    )
    fallback_demo["forced_model_error"] = {
        "model_requested": fb_err.model_requested,
        "model_used": fb_err.model_used,
        "fell_back": fb_err.fell_back,
        "primary_error": fb_err.primary_error,
        "latency_s": round(fb_err.latency_s, 4),
        "output": fb_err.text,
    }
    print("Forced model error fallback:", fallback_demo["forced_model_error"])

    # 2. Forced primary timeout
    fb_to = gw.call_model_with_meta(
        gw.HARD_MODEL,
        "Reply with one word: positive, negative, or neutral.\nReview: Great service!",
        fallback_model=gw.FALLBACK_MODEL,
        timeout=0.001,
        fallback_timeout=gw.REQUEST_TIMEOUT,
        max_tokens=16,
    )
    fallback_demo["forced_timeout"] = {
        "model_requested": fb_to.model_requested,
        "model_used": fb_to.model_used,
        "fell_back": fb_to.fell_back,
        "primary_error": fb_to.primary_error,
        "latency_s": round(fb_to.latency_s, 4),
        "output": fb_to.text,
    }
    print("Forced timeout fallback:", fallback_demo["forced_timeout"])

    # Write CSVs & JSON summaries
    with (RESULTS_DIR / "routed_runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(routed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(routed_rows)

    with (RESULTS_DIR / "baseline_runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(baseline_rows[0].keys()))
        writer.writeheader()
        writer.writerows(baseline_rows)

    with (RESULTS_DIR / "fallback_demo.json").open("w", encoding="utf-8") as f:
        json.dump(fallback_demo, f, indent=2)

    easy_rows = [r for r in routed_rows if r["task"] == "easy"]
    hard_rows = [r for r in routed_rows if r["task"] == "hard"]

    def _stats(rows: list[dict]) -> dict:
        lat = [r["latency_s"] for r in rows]
        return {
            "count": len(rows),
            "passed": sum(1 for r in rows if r["passed"]),
            "mean_latency_s": round(mean(lat), 4),
            "median_latency_s": round(median(lat), 4),
            "mean_latency_warm_s": round(mean(lat[1:]), 4) if len(lat) > 1 else round(lat[0], 4),
            "min_latency_s": round(min(lat), 4),
            "max_latency_s": round(max(lat), 4),
            "mean_prompt_tokens": round(mean(r["prompt_tokens"] for r in rows), 1),
            "mean_completion_tokens": round(mean(r["completion_tokens"] for r in rows), 1),
            "mean_actual_cost_usd": round(mean(r["actual_cost_usd"] for r in rows), 8),
            "mean_proj_gpt4o_usd": round(mean(r["proj_gpt4o_usd"] for r in rows), 8),
            "mean_proj_gpt4o_mini_usd": round(
                mean(r.get("proj_gpt4o_mini_usd", 0.0) for r in rows), 8
            ),
        }

    summary = {
        "config": {
            "EASY_MODEL": gw.EASY_MODEL,
            "HARD_MODEL": gw.HARD_MODEL,
            "FALLBACK_MODEL": gw.FALLBACK_MODEL,
            "REQUEST_TIMEOUT": gw.REQUEST_TIMEOUT,
        },
        "easy_routed": _stats(easy_rows),
        "hard_routed": _stats(hard_rows),
        "easy_baseline_on_hard": _stats(baseline_rows),
        "fallback_demo": fallback_demo,
    }
    with (RESULTS_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

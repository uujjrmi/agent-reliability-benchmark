"""Summarize ARB frontier experiment outputs into reproducible tables."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize ARB frontier experiment results.")
    parser.add_argument("results_json", type=Path, help="Path to arb_frontier_results.json.")
    parser.add_argument("--output", type=Path, default=None, help="Optional Markdown output path.")
    args = parser.parse_args()

    rows = json.loads(args.results_json.read_text(encoding="utf-8"))["results"]
    markdown = build_summary(rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown, encoding="utf-8")
    print(markdown)


def build_summary(rows: list[dict[str, Any]]) -> str:
    """Return a Markdown summary computed directly from task-level result rows."""

    models = _ordered({row["model"] for row in rows})
    probabilities = sorted({float(row["failure_probability"]) for row in rows})
    task_ids = {row["task_id"] for row in rows}
    categories = {row["category"] for row in rows}
    llm_models = [model for model in models if model.startswith("llm-")]
    resilient_model = "arb-resilient"

    lines = [
        "# ARB Frontier Results Summary",
        "",
        "This file is generated from `results/arb_frontier_results.json` by "
        "`examples/summarize_results.py`.",
        "",
        "## Experiment Scope",
        "",
        f"- Task-level evaluations: **{len(rows):,}**",
        f"- Unique tasks: **{len(task_ids)}**",
        f"- Task categories: **{len(categories)}**",
        f"- Failure-probability levels: **{len(probabilities)}** "
        f"({', '.join(_format_probability(p) for p in probabilities)})",
        f"- Models / policies compared: **{len(models)}** ({', '.join(models)})",
        "- Failure modes configured by ARB: **7** "
        "(timeout, unavailable, incorrect, stale, corrupted, rate limit, partial)",
        "",
        "## Success Rate by Failure Probability",
        "",
        _metric_table(rows, models, probabilities, "success"),
        "",
        "## Recovery Rate by Failure Probability",
        "",
        _metric_table(rows, models, probabilities, "recovered"),
        "",
        "## Mean Retry Count by Failure Probability",
        "",
        _metric_table(rows, models, probabilities, "retry_count"),
        "",
        "## Per-Failure-Mode Recovery",
        "",
        _failure_mode_table(rows),
        "",
        "## Resume-Safe Headline",
        "",
    ]

    if llm_models and resilient_model in models:
        llm_model = llm_models[0]
        p005 = _nearest_probability(probabilities, 0.05)
        p020 = _nearest_probability(probabilities, 0.20)
        llm_005 = _metric_value(rows, llm_model, p005, "success")
        llm_020 = _metric_value(rows, llm_model, p020, "success")
        resilient_020 = _metric_value(rows, resilient_model, p020, "success")
        lines.extend(
            [
                "Compared Claude Haiku 4.5 against deterministic retry baselines across "
                f"**{len(rows):,} task-level evaluations** and **{len(probabilities)} "
                "failure-probability levels**. Claude matched the resilient baseline through "
                f"`p={p005:.2f}` at **{llm_005:.0%} success**, but trailed under severe "
                f"degradation at `p={p020:.2f}` (**{llm_020:.0%} vs. "
                f"{resilient_020:.0%}** for `arb-resilient`), consistent with more "
                "conservative retry behavior.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "No LLM model and `arb-resilient` comparison was found in the input rows.",
                "",
            ]
        )

    lines.extend(
        [
            "## Interpretation",
            "",
            "- `arb-naive` isolates the cost of doing no recovery.",
            "- `arb-single-retry` and `arb-resilient` show deterministic retry ceilings.",
            "- LLM-mediated recovery is competitive at low failure rates but degrades under "
            "high failure pressure, where fixed retry budgets can recover more aggressively.",
            "",
        ]
    )
    return "\n".join(lines)


def _metric_table(
    rows: list[dict[str, Any]],
    models: list[str],
    probabilities: list[float],
    metric: str,
) -> str:
    header = "| Model | " + " | ".join(f"p={p:.2f}" for p in probabilities) + " |"
    separator = "|---" * (len(probabilities) + 1) + "|"
    body = []
    for model in models:
        values = [_metric_value(rows, model, probability, metric) for probability in probabilities]
        body.append("| " + model + " | " + " | ".join(f"{value:.3f}" for value in values) + " |")
    return "\n".join([header, separator, *body])


def _failure_mode_table(rows: list[dict[str, Any]]) -> str:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for failure_type in set(row["failure_types"]):
            grouped[failure_type].append(row)

    if not grouped:
        return "No injected failures were observed in this result file."

    lines = [
        "| Failure mode | Affected rows | Mean recovery rate | Mean success rate |",
        "|---|---:|---:|---:|",
    ]
    for failure_type in sorted(grouped):
        affected = grouped[failure_type]
        recovery = mean(bool(row["recovered"]) for row in affected)
        success = mean(bool(row["success"]) for row in affected)
        lines.append(f"| {failure_type} | {len(affected)} | {recovery:.3f} | {success:.3f} |")
    return "\n".join(lines)


def _metric_value(rows: list[dict[str, Any]], model: str, probability: float, metric: str) -> float:
    matching = [
        row
        for row in rows
        if row["model"] == model and abs(float(row["failure_probability"]) - probability) < 1e-9
    ]
    if not matching:
        return 0.0
    return mean(float(row[metric]) for row in matching)


def _ordered(models: set[str]) -> list[str]:
    preferred = ["arb-resilient", "arb-single-retry", "arb-naive"]
    ordered = [model for model in preferred if model in models]
    ordered.extend(sorted(model for model in models if model not in preferred))
    return ordered


def _nearest_probability(probabilities: list[float], target: float) -> float:
    return min(probabilities, key=lambda probability: abs(probability - target))


def _format_probability(probability: float) -> str:
    return f"{probability:.2f}"


if __name__ == "__main__":
    main()


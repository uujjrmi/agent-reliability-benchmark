"""Metric aggregation for benchmark results."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from statistics import mean

from arb.types import TaskResult


def aggregate_results(results: Iterable[TaskResult]) -> dict[str, float]:
    """Compute aggregate benchmark statistics."""

    rows = list(results)
    if not rows:
        return {}
    injected = sum(row.injected_failures for row in rows)
    detected = sum(row.detected_failures for row in rows)
    return {
        "task_success_rate": mean(row.success for row in rows),
        "recovery_rate": mean(row.recovered for row in rows),
        "mean_retry_count": mean(row.retry_count for row in rows),
        "mean_tool_call_count": mean(row.tool_call_count for row in rows),
        "mean_latency_ms": mean(row.latency_ms for row in rows),
        "failure_detection_rate": detected / injected if injected else 1.0,
        "total_cost_estimate_usd": sum(row.cost_estimate_usd for row in rows),
    }


def aggregate_by_model(results: Iterable[TaskResult]) -> dict[str, dict[str, float]]:
    """Aggregate metrics independently for each model name."""

    grouped: dict[str, list[TaskResult]] = defaultdict(list)
    for row in results:
        grouped[row.model].append(row)
    return {model: aggregate_results(rows) for model, rows in grouped.items()}

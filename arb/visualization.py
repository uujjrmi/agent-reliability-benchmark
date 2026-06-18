"""Publication-style matplotlib visualizations for ARB results."""

from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "arb-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "arb-cache"))

import matplotlib

from arb.types import TaskResult

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def generate_figures(results: list[TaskResult], output_dir: Path) -> list[Path]:
    """Generate all standard benchmark figures."""

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _plot_success_vs_failure_probability(results, output_dir / "success_vs_failure_probability.png"),
        _plot_recovery_by_failure_type(results, output_dir / "recovery_by_failure_type.png"),
        _plot_latency(results, output_dir / "latency_distribution.png"),
        _plot_tool_calls(results, output_dir / "tool_reliability_analysis.png"),
    ]
    return paths


def _plot_success_vs_failure_probability(results: list[TaskResult], path: Path) -> Path:
    grouped: dict[str, dict[float, list[TaskResult]]] = defaultdict(lambda: defaultdict(list))
    for row in results:
        grouped[row.model][row.failure_probability].append(row)
    fig, ax = plt.subplots(figsize=(7, 4))
    for model, by_probability in grouped.items():
        probabilities = sorted(by_probability)
        values = [
            sum(row.success for row in by_probability[probability]) / len(by_probability[probability])
            for probability in probabilities
        ]
        ax.plot(probabilities, values, marker="o", linewidth=2, label=model)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Failure probability")
    ax.set_ylabel("Task success rate")
    ax.set_title("Success vs failure probability")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_recovery_by_failure_type(results: list[TaskResult], path: Path) -> Path:
    grouped: dict[str, list[TaskResult]] = defaultdict(list)
    for row in results:
        for failure_type in set(row.failure_types):
            grouped[failure_type].append(row)
    labels = list(grouped)
    values = [
        sum(row.recovered for row in grouped[label]) / len(grouped[label])
        for label in labels
    ] if labels else []
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, values, color="#2f7d5c")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recovery rate")
    ax.set_title("Recovery rate by failure type")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_latency(results: list[TaskResult], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist([row.latency_ms for row in results], bins=20, color="#6c5b7b", edgecolor="white")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Trial count")
    ax.set_title("Latency distribution")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_tool_calls(results: list[TaskResult], path: Path) -> Path:
    calls_by_tool: dict[str, int] = defaultdict(int)
    failures_by_tool: dict[str, int] = defaultdict(int)
    for row in results:
        for tool_name, count in row.tool_calls_by_tool.items():
            calls_by_tool[tool_name] += count
        for tool_name, count in row.failures_by_tool.items():
            failures_by_tool[tool_name] += count
    labels = sorted(calls_by_tool)
    values = [failures_by_tool[label] / calls_by_tool[label] for label in labels]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, values, color="#b45f3c")
    ax.set_ylim(0, max(values) * 1.2 if values else 1)
    ax.set_ylabel("Observed failure rate")
    ax.set_title("Tool reliability analysis")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _group_by_model(results: list[TaskResult]) -> dict[str, list[TaskResult]]:
    grouped: dict[str, list[TaskResult]] = defaultdict(list)
    for row in results:
        grouped[row.model].append(row)
    return grouped

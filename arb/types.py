"""Shared dataclasses used by the benchmark."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

TaskCategory = Literal[
    "multi_hop_reasoning",
    "information_retrieval",
    "numerical_reasoning",
    "planning",
    "tool_orchestration",
]


@dataclass(frozen=True)
class ToolRequest:
    """A request sent from an agent to a tool."""

    tool_name: str
    query: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResponse:
    """A normalized tool response, including failure-injection metadata."""

    tool_name: str
    content: Any
    latency_ms: float
    ok: bool = True
    failure_type: str | None = None
    malformed: bool = False
    partial: bool = False
    stale: bool = False


@dataclass(frozen=True)
class TaskStep:
    """One expected tool interaction in a synthetic benchmark task."""

    tool_name: str
    query: str
    expected: Any
    validator: Literal["exact", "numeric", "contains"] = "exact"


@dataclass(frozen=True)
class BenchmarkTask:
    """A synthetic task with a known answer and measurable intermediate steps."""

    task_id: str
    category: TaskCategory
    prompt: str
    steps: tuple[TaskStep, ...]
    expected_answer: Any


@dataclass
class TaskResult:
    """Result of a single task trial."""

    task_id: str
    category: str
    model: str
    trial: int
    failure_probability: float
    success: bool
    recovered: bool
    retry_count: int
    tool_call_count: int
    latency_ms: float
    injected_failures: int
    detected_failures: int
    failure_types: list[str]
    tool_calls_by_tool: dict[str, int]
    failures_by_tool: dict[str, int]
    cost_estimate_usd: float
    answer: Any
    expected_answer: Any

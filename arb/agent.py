"""Baseline agents used to evaluate failure recovery behavior."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from arb.environment import AgentEnvironment
from arb.types import BenchmarkTask, TaskResult, TaskStep, ToolRequest, ToolResponse


@dataclass(frozen=True)
class AgentPolicy:
    """Retry and validation policy for a benchmark agent."""

    name: str
    max_retries: int
    validate_intermediates: bool


class BenchmarkAgent:
    """Plan-following synthetic agent with configurable recovery behavior."""

    def __init__(self, policy: AgentPolicy) -> None:
        self.policy = policy

    async def run_task(
        self,
        task: BenchmarkTask,
        environment: AgentEnvironment,
        trial: int,
        failure_probability: float = 0.0,
    ) -> TaskResult:
        """Execute a benchmark task and return measurement data."""

        started = perf_counter()
        retry_count = 0
        tool_call_count = 0
        injected_failures = 0
        detected_failures = 0
        recovered = False
        answer: Any = None
        failure_types: list[str] = []
        tool_calls_by_tool: dict[str, int] = defaultdict(int)
        failures_by_tool: dict[str, int] = defaultdict(int)

        for step in task.steps:
            step_answer = None
            for attempt in range(self.policy.max_retries + 1):
                tool_call_count += 1
                tool_calls_by_tool[step.tool_name] += 1
                response = await environment.call_tool(ToolRequest(step.tool_name, step.query))
                if response.failure_type is not None:
                    injected_failures += 1
                    failure_types.append(response.failure_type)
                    failures_by_tool[response.tool_name] += 1

                detected = self._is_detected_failure(response, step)
                if detected:
                    detected_failures += 1
                    if attempt < self.policy.max_retries:
                        retry_count += 1
                        recovered = True
                        continue

                step_answer = response.content
                break

            answer = step_answer

        final_validator = "numeric" if isinstance(task.expected_answer, (int, float)) else "exact"
        success = self._values_match(answer, task.expected_answer, final_validator)
        latency_ms = (perf_counter() - started) * 1000
        return TaskResult(
            task_id=task.task_id,
            category=task.category,
            model=self.policy.name,
            trial=trial,
            failure_probability=failure_probability,
            success=success,
            recovered=recovered and success,
            retry_count=retry_count,
            tool_call_count=tool_call_count,
            latency_ms=latency_ms,
            injected_failures=injected_failures,
            detected_failures=detected_failures,
            failure_types=failure_types,
            tool_calls_by_tool=dict(tool_calls_by_tool),
            failures_by_tool=dict(failures_by_tool),
            cost_estimate_usd=self._estimate_cost(tool_call_count, len(task.prompt)),
            answer=answer,
            expected_answer=task.expected_answer,
        )

    def _is_detected_failure(self, response: ToolResponse, step: TaskStep) -> bool:
        if not self.policy.validate_intermediates:
            return not response.ok
        if not response.ok or response.malformed or response.partial:
            return True
        return not self._values_match(response.content, step.expected, step.validator)

    @staticmethod
    def _values_match(actual: Any, expected: Any, validator: str) -> bool:
        if validator == "contains":
            return isinstance(actual, str) and str(expected) in actual
        if validator == "numeric":
            return isinstance(actual, (int, float)) and abs(float(actual) - float(expected)) < 1e-9
        return actual == expected

    @staticmethod
    def _estimate_cost(tool_call_count: int, prompt_chars: int) -> float:
        return round((tool_call_count * 0.0002) + (prompt_chars * 0.00000001), 6)


def build_agent(model_name: str) -> BenchmarkAgent:
    """Create a named benchmark agent policy."""

    policies = {
        "arb-resilient": AgentPolicy("arb-resilient", max_retries=3, validate_intermediates=True),
        "arb-naive": AgentPolicy("arb-naive", max_retries=0, validate_intermediates=False),
        "arb-single-retry": AgentPolicy("arb-single-retry", max_retries=1, validate_intermediates=True),
    }
    if model_name not in policies:
        return BenchmarkAgent(AgentPolicy(model_name, max_retries=2, validate_intermediates=True))
    return BenchmarkAgent(policies[model_name])

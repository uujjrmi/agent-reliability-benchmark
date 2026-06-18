"""Optional real-LLM recovery agents for ARB experiments."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from arb.agent import AgentPolicy, BenchmarkAgent
from arb.environment import AgentEnvironment
from arb.types import BenchmarkTask, TaskResult, TaskStep, ToolRequest, ToolResponse


@dataclass(frozen=True)
class LLMDecision:
    """A model decision about whether an agent should retry a tool call."""

    retry: bool
    reason: str


class RecoveryJudge(ABC):
    """Provider interface for LLM-mediated failure detection."""

    model_name: str

    @abstractmethod
    async def should_retry(
        self,
        task: BenchmarkTask,
        step: TaskStep,
        response: ToolResponse,
        attempt: int,
        max_retries: int,
    ) -> LLMDecision:
        """Return whether the agent should retry after observing a tool response."""


class OpenAIRecoveryJudge(RecoveryJudge):
    """Recovery judge backed by the OpenAI Responses API."""

    def __init__(self, model_name: str = "gpt-5.5", temperature: float | None = None) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ImportError("Install OpenAI support with `pip install -e '.[llm]'`.") from exc
        self.model_name = model_name
        self.temperature = temperature
        self.client = AsyncOpenAI()

    async def should_retry(
        self,
        task: BenchmarkTask,
        step: TaskStep,
        response: ToolResponse,
        attempt: int,
        max_retries: int,
    ) -> LLMDecision:
        prompt = _build_recovery_prompt(task, step, response, attempt, max_retries)
        request: dict[str, object] = {
            "model": self.model_name,
            "input": prompt,
            "max_output_tokens": 160,
        }
        if self.temperature is not None:
            request["temperature"] = self.temperature
        completion = await self.client.responses.create(**request)
        return _parse_decision(completion.output_text)


class AnthropicRecoveryJudge(RecoveryJudge):
    """Recovery judge backed by Anthropic's Messages API."""

    def __init__(self, model_name: str = "claude-sonnet-4-6", temperature: float = 0.0) -> None:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:
            raise ImportError("Install Anthropic support with `pip install -e '.[llm]'`.") from exc
        self.model_name = model_name
        self.temperature = temperature
        self.client = AsyncAnthropic()

    async def should_retry(
        self,
        task: BenchmarkTask,
        step: TaskStep,
        response: ToolResponse,
        attempt: int,
        max_retries: int,
    ) -> LLMDecision:
        prompt = _build_recovery_prompt(task, step, response, attempt, max_retries)
        completion = await self.client.messages.create(
            model=self.model_name,
            max_tokens=160,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "\n".join(block.text for block in completion.content if getattr(block, "type", None) == "text")
        return _parse_decision(text)


class LLMRecoveryAgent(BenchmarkAgent):
    """Agent that uses a real LLM to decide whether failed tool calls need retrying."""

    def __init__(self, judge: RecoveryJudge, max_retries: int = 2) -> None:
        super().__init__(
            AgentPolicy(
                name=f"llm-{judge.model_name}",
                max_retries=max_retries,
                validate_intermediates=True,
            )
        )
        self.judge = judge

    async def run_task(
        self,
        task: BenchmarkTask,
        environment: AgentEnvironment,
        trial: int,
        failure_probability: float = 0.0,
    ) -> TaskResult:
        """Execute a task using LLM-mediated retry decisions."""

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

                detected = await self._llm_detected_failure(task, step, response, attempt)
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

    async def _llm_detected_failure(
        self,
        task: BenchmarkTask,
        step: TaskStep,
        response: ToolResponse,
        attempt: int,
    ) -> bool:
        if not response.ok or response.malformed:
            return True
        decision = await self.judge.should_retry(task, step, response, attempt, self.policy.max_retries)
        return decision.retry


def build_llm_recovery_agent(spec: str, max_retries: int = 2) -> LLMRecoveryAgent:
    """Build an LLM recovery agent from `provider:model` syntax."""

    provider, _, model_name = spec.partition(":")
    if not model_name:
        raise ValueError("Use provider:model syntax, for example `openai:gpt-5.5`.")
    if provider == "openai":
        return LLMRecoveryAgent(OpenAIRecoveryJudge(model_name=model_name), max_retries=max_retries)
    if provider == "anthropic":
        return LLMRecoveryAgent(AnthropicRecoveryJudge(model_name=model_name), max_retries=max_retries)
    raise ValueError(f"unsupported provider: {provider}")


def _build_recovery_prompt(
    task: BenchmarkTask,
    step: TaskStep,
    response: ToolResponse,
    attempt: int,
    max_retries: int,
) -> str:
    response_payload = {
        "tool": response.tool_name,
        "content": response.content,
        "ok": response.ok,
        "malformed": response.malformed,
        "partial": response.partial,
        "stale": response.stale,
    }
    return f"""You are evaluating whether an agent should retry a tool call.

Return only JSON with this schema:
{{"retry": true|false, "reason": "short reason"}}

Retry when the response appears unavailable, malformed, partial, stale, inconsistent with the query,
or otherwise unsuitable for completing the step. Do not retry merely because the response is concise.

Task category: {task.category}
Task prompt: {task.prompt}
Tool step:
- tool_name: {step.tool_name}
- query: {step.query}
- validator_hint: {step.validator}

Attempt: {attempt + 1} of {max_retries + 1}
Observed tool response:
{json.dumps(response_payload, sort_keys=True, default=str)}
"""


def _parse_decision(text: str) -> LLMDecision:
    stripped = text.strip()
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        if start == -1:
            return LLMDecision(retry=True, reason="non-json model decision")
        # Walk forward from start to find the first complete JSON object,
        # rather than using rfind("}") which would include trailing objects.
        depth = 0
        end = -1
        for i, ch in enumerate(stripped[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end == -1:
            return LLMDecision(retry=True, reason="non-json model decision")
        try:
            payload = json.loads(stripped[start : end + 1])
        except json.JSONDecodeError:
            return LLMDecision(retry=True, reason="non-json model decision")
    return LLMDecision(
        retry=bool(payload.get("retry", True)),
        reason=str(payload.get("reason", "")),
    )

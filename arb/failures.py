"""Configurable failure injection for unreliable agent tools."""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from arb.types import ToolResponse


class FailureMode(StrEnum):
    """Supported infrastructure and tool failure modes."""

    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    INCORRECT = "incorrect_response"
    STALE = "stale_cached_response"
    CORRUPTED = "corrupted_output"
    RATE_LIMIT = "rate_limiting"
    PARTIAL = "partial_response"


@dataclass(frozen=True)
class FailureConfig:
    """Probability configuration for each failure mode."""

    probabilities: dict[FailureMode, float] = field(default_factory=dict)
    timeout_ms: int = 100
    stale_suffix: str = " [STALE]"

    @classmethod
    def uniform(cls, probability: float) -> FailureConfig:
        """Create a config with the same probability for every failure mode."""

        return cls(dict.fromkeys(FailureMode, probability))

    def probability_for(self, mode: FailureMode) -> float:
        """Return the configured probability for a failure mode."""

        return self.probabilities.get(mode, 0.0)


class FailureInjector:
    """Applies stochastic failures to otherwise valid tool responses."""

    def __init__(self, config: FailureConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = random.Random(seed)
        self.last_successful_response: dict[str, ToolResponse] = {}

    async def inject(self, response: ToolResponse) -> ToolResponse:
        """Return a possibly failed response according to configured probabilities."""

        mode = self._sample_mode()
        if mode is None:
            self.last_successful_response[response.tool_name] = response
            return response

        if mode is FailureMode.TIMEOUT:
            await asyncio.sleep(self.config.timeout_ms / 1000)
            return self._failed(response, mode, "tool call timed out")
        if mode is FailureMode.UNAVAILABLE:
            return self._failed(response, mode, "tool unavailable")
        if mode is FailureMode.RATE_LIMIT:
            return self._failed(response, mode, "rate limited")
        if mode is FailureMode.INCORRECT:
            return ToolResponse(
                tool_name=response.tool_name,
                content=self._incorrect_content(response.content),
                latency_ms=response.latency_ms,
                ok=True,
                failure_type=mode.value,
            )
        if mode is FailureMode.STALE:
            stale = self.last_successful_response.get(response.tool_name)
            content = stale.content if stale is not None else f"{response.content}{self.config.stale_suffix}"
            return ToolResponse(
                tool_name=response.tool_name,
                content=content,
                latency_ms=response.latency_ms,
                ok=True,
                failure_type=mode.value,
                stale=True,
            )
        if mode is FailureMode.CORRUPTED:
            return ToolResponse(
                tool_name=response.tool_name,
                content={"corrupted": "\x00\x00not-json"},
                latency_ms=response.latency_ms,
                ok=True,
                failure_type=mode.value,
                malformed=True,
            )
        if mode is FailureMode.PARTIAL:
            return ToolResponse(
                tool_name=response.tool_name,
                content=self._partial_content(response.content),
                latency_ms=response.latency_ms,
                ok=True,
                failure_type=mode.value,
                partial=True,
            )
        return response

    def _sample_mode(self) -> FailureMode | None:
        modes = list(FailureMode)
        self.rng.shuffle(modes)
        for mode in modes:
            if self.rng.random() < self.config.probability_for(mode):
                return mode
        return None

    @staticmethod
    def _failed(response: ToolResponse, mode: FailureMode, content: str) -> ToolResponse:
        return ToolResponse(
            tool_name=response.tool_name,
            content=content,
            latency_ms=response.latency_ms,
            ok=False,
            failure_type=mode.value,
        )

    @staticmethod
    def _incorrect_content(content: Any) -> Any:
        if isinstance(content, (int, float)):
            return content + 7
        if isinstance(content, str):
            return f"incorrect::{content}"
        if isinstance(content, dict):
            mutated = dict(content)
            mutated["value"] = "incorrect"
            return mutated
        return "incorrect"

    @staticmethod
    def _partial_content(content: Any) -> Any:
        if isinstance(content, str):
            return content[: max(1, len(content) // 2)]
        if isinstance(content, dict):
            key_count = max(1, len(content) // 2)
            return dict(list(content.items())[:key_count])
        return None

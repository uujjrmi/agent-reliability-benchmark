"""Base classes for asynchronous tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from time import perf_counter

from arb.types import ToolRequest, ToolResponse


class BaseTool(ABC):
    """Interface implemented by all benchmark tools."""

    name: str

    async def __call__(self, request: ToolRequest) -> ToolResponse:
        started = perf_counter()
        content = await self.run(request)
        latency_ms = (perf_counter() - started) * 1000
        return ToolResponse(tool_name=self.name, content=content, latency_ms=latency_ms)

    @abstractmethod
    async def run(self, request: ToolRequest) -> object:
        """Execute the tool request."""


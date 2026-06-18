"""Async agent environment that mediates tool access and failure injection."""

from __future__ import annotations

from arb.failures import FailureConfig, FailureInjector
from arb.tools.base import BaseTool
from arb.types import ToolRequest, ToolResponse


class AgentEnvironment:
    """Lightweight environment containing tools and stochastic failures."""

    def __init__(
        self,
        tools: list[BaseTool],
        failure_config: FailureConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.tools = {tool.name: tool for tool in tools}
        self.injector = FailureInjector(failure_config or FailureConfig(), seed=seed)

    async def call_tool(self, request: ToolRequest) -> ToolResponse:
        """Call a registered tool and apply configured failure injection."""

        if request.tool_name not in self.tools:
            raise KeyError(f"unknown tool: {request.tool_name}")
        response = await self.tools[request.tool_name](request)
        return await self.injector.inject(response)


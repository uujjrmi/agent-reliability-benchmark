"""Structured lookup tool for deterministic records."""

from __future__ import annotations

from arb.tools.base import BaseTool
from arb.types import ToolRequest


class DatabaseTool(BaseTool):
    """Return records from an in-memory database."""

    name = "database"

    def __init__(self, records: dict[str, dict[str, object]]) -> None:
        self.records = records

    async def run(self, request: ToolRequest) -> dict[str, object]:
        return dict(self.records.get(request.query, {"error": "missing"}))


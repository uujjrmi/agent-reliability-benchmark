"""File retrieval tool backed by deterministic in-memory contents."""

from __future__ import annotations

from arb.tools.base import BaseTool
from arb.types import ToolRequest


class FileRetrievalTool(BaseTool):
    """Retrieve synthetic files by path."""

    name = "file"

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files

    async def run(self, request: ToolRequest) -> str:
        return self.files.get(request.query, "FILE_NOT_FOUND")


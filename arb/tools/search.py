"""In-memory search tool used by synthetic retrieval tasks."""

from __future__ import annotations

from arb.tools.base import BaseTool
from arb.types import ToolRequest


class SearchTool(BaseTool):
    """Return exact-match snippets from a deterministic corpus."""

    name = "search"

    def __init__(self, documents: dict[str, str]) -> None:
        self.documents = documents

    async def run(self, request: ToolRequest) -> str:
        if request.query in self.documents:
            return self.documents[request.query]
        matches = [value for key, value in self.documents.items() if request.query.lower() in key.lower()]
        return matches[0] if matches else "NO_RESULT"


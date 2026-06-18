"""Safe arithmetic calculator tool."""

from __future__ import annotations

import ast
import operator

from arb.tools.base import BaseTool
from arb.types import ToolRequest


class CalculatorTool(BaseTool):
    """Evaluate simple arithmetic expressions without using eval."""

    name = "calculator"
    _operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    async def run(self, request: ToolRequest) -> int | float:
        tree = ast.parse(request.query, mode="eval")
        return self._eval(tree.body)

    def _eval(self, node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            operator_fn = self._operators[type(node.op)]
            return operator_fn(self._eval(node.left), self._eval(node.right))
        if isinstance(node, ast.UnaryOp):
            operator_fn = self._operators[type(node.op)]
            return operator_fn(self._eval(node.operand))
        raise ValueError(f"unsupported calculator expression: {ast.dump(node)}")


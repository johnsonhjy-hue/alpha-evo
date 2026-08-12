from __future__ import annotations

import operator

import numpy as np
import pandas as pd

from alpha_evo.operators import DEFAULT_REGISTRY, OperatorRegistry
from .expression import ExpressionError, Node, parse_expression


class ExpressionCompiler:
    BINARY = {
        "+": operator.add, "-": operator.sub, "*": operator.mul,
        "/": lambda x, y: x / (y.where(y.abs() > 1e-12) if isinstance(y, pd.Series) else (np.nan if abs(y) <= 1e-12 else y)),
        "^": operator.pow, ">": operator.gt, "<": operator.lt,
        ">=": operator.ge, "<=": operator.le, "==": operator.eq, "!=": operator.ne,
    }

    def __init__(self, registry: OperatorRegistry = DEFAULT_REGISTRY) -> None:
        self.registry = registry

    def validate(self, node: Node, fields: set[str] | None = None) -> None:
        for item in node.walk():
            if item.kind == "field" and fields is not None and item.value not in fields:
                raise ExpressionError("unknown_field", item.position, f"Unknown field ${item.value}")
            if item.kind == "call":
                if str(item.value) not in self.registry:
                    raise ExpressionError("unknown_operator", item.position, f"Unknown operator {item.value}")
                expected = self.registry.get(str(item.value)).arity
                if len(item.children) != expected:
                    raise ExpressionError("arity_error", item.position, f"{item.value} expects {expected} arguments, got {len(item.children)}")

    def compile(self, expression: str | Node, panel: pd.DataFrame) -> pd.Series:
        node = parse_expression(expression) if isinstance(expression, str) else expression
        self.validate(node, set(panel.columns))
        result = self._evaluate(node, panel)
        if np.isscalar(result):
            result = pd.Series(float(result), index=panel.index)
        return pd.Series(result, index=panel.index, name=node.serialize()).replace([np.inf, -np.inf], np.nan)

    def _evaluate(self, node: Node, panel: pd.DataFrame):
        if node.kind == "number":
            return float(node.value)
        if node.kind == "field":
            return panel[str(node.value)].astype(float)
        if node.kind == "unary":
            value = self._evaluate(node.children[0], panel)
            return value if node.value == "+" else -value
        if node.kind == "binary":
            left, right = (self._evaluate(child, panel) for child in node.children)
            with np.errstate(all="ignore"):
                return self.BINARY[str(node.value)](left, right)
        arguments = [self._evaluate(child, panel) for child in node.children]
        with np.errstate(all="ignore"):
            return self.registry.get(str(node.value)).func(*arguments)


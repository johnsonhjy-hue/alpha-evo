from __future__ import annotations

from dataclasses import dataclass
import math

from .expression import Node, parse_expression


@dataclass(frozen=True)
class ConstraintReport:
    passed: bool
    expression_length: int
    base_features: tuple[str, ...]
    node_count: int
    parameter_count: int
    complexity: float
    violations: tuple[str, ...]


class ExpressionConstraints:
    def __init__(self, max_length: int = 250, max_base_features: int = 6, weights: tuple[float, float, float] = (0.01, 0.05, 0.01)) -> None:
        self.max_length = max_length
        self.max_base_features = max_base_features
        self.weights = weights

    def inspect(self, expression: str, node: Node | None = None) -> ConstraintReport:
        node = node or parse_expression(expression)
        nodes = tuple(node.walk())
        fields = tuple(sorted({str(item.value) for item in nodes if item.kind == "field"}))
        parameters = sum(item.kind == "number" for item in nodes)
        violations: list[str] = []
        if len(expression) > self.max_length:
            violations.append(f"expression_length>{self.max_length}")
        if len(fields) > self.max_base_features:
            violations.append(f"base_features>{self.max_base_features}")
        alpha1, alpha2, alpha3 = self.weights
        complexity = alpha1 * len(expression) + alpha2 * parameters + alpha3 * math.log1p(len(fields))
        return ConstraintReport(not violations, len(expression), fields, len(nodes), parameters, complexity, tuple(violations))


def subtree_hashes(node: Node) -> dict[str, int]:
    return {item.serialize(): sum(1 for _ in item.walk()) for item in node.walk()}


def maximum_common_subtree_size(left: Node, right: Node) -> int:
    lhs, rhs = subtree_hashes(left), subtree_hashes(right)
    return max((min(lhs[key], rhs[key]) for key in lhs.keys() & rhs.keys()), default=0)


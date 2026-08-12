from __future__ import annotations

import json
from typing import Any

from alpha_evo.factor import ExpressionCompiler, ExpressionConstraints, parse_expression
from .llm_client import LLMClient, load_prompt


class VerifierAgent:
    def __init__(self, client: LLMClient, compiler: ExpressionCompiler, constraints: ExpressionConstraints) -> None:
        self.client = client
        self.compiler = compiler
        self.constraints = constraints

    def verify(self, hypothesis: str, semantic_description: str, expression: str, fields: set[str]) -> dict[str, Any]:
        node = parse_expression(expression)
        self.compiler.validate(node, fields)
        report = self.constraints.inspect(expression, node)
        if not report.passed:
            return {"passed": False, "reason": ", ".join(report.violations), "constraints": report}
        prompt = load_prompt("verify", {"hypothesis": hypothesis, "semantic_description": semantic_description, "expression": expression})
        result = self.client.complete_json(prompt, "verification")
        if not isinstance(result, dict) or "passed" not in result:
            raise ValueError("Verification response must contain passed")
        result["constraints"] = report
        return result


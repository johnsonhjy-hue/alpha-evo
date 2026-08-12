from __future__ import annotations

from typing import Any
import json

from alpha_evo.factor import ExpressionCompiler, ExpressionError, parse_expression
from .llm_client import LLMClient, load_prompt


class FactorAgent:
    def __init__(self, client: LLMClient, compiler: ExpressionCompiler, repair_attempts: int = 3) -> None:
        self.client = client
        self.compiler = compiler
        self.repair_attempts = repair_attempts

    def generate(self, hypothesis: dict[str, Any], count: int = 3) -> tuple[str, list[str]]:
        hint = hypothesis.get("parametric_spec", {}).get("expression_hint", "RANK(TS_PCTCHANGE($close,5))")
        prompt = load_prompt("factor", {"hypothesis": json.dumps(hypothesis, ensure_ascii=False), "count": count, "expression_hint": hint})
        result = self.client.complete_json(prompt, "factors")
        if not isinstance(result, dict) or not isinstance(result.get("expressions"), list):
            raise ValueError("Factor response must contain expressions")
        return str(result.get("semantic_description", hypothesis["hypothesis"])), [str(item) for item in result["expressions"][:count]]

    def validate_or_repair(self, expression: str, fields: set[str], semantic_description: str) -> tuple[str, list[dict[str, Any]]]:
        history: list[dict[str, Any]] = []
        current = expression
        for attempt in range(self.repair_attempts + 1):
            try:
                self.compiler.validate(parse_expression(current), fields)
                return current, history
            except ExpressionError as exc:
                history.append({"attempt": attempt, "expression": current, "error": exc.as_dict()})
                if attempt >= self.repair_attempts:
                    raise
                prompt = load_prompt("repair", {"semantic_description": semantic_description, "expression": current, "error": json.dumps(exc.as_dict())})
                result = self.client.complete_json(prompt, "repair")
                if not isinstance(result, dict) or "expression" not in result:
                    raise ValueError("Repair response must contain expression")
                current = str(result["expression"])
        raise AssertionError("unreachable")

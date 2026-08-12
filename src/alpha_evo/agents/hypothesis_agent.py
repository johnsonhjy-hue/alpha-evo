from __future__ import annotations

from typing import Any
from .llm_client import LLMClient, load_prompt


class HypothesisAgent:
    REQUIRED = {"hypothesis", "observation", "justification", "domain_knowledge", "parametric_spec"}

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def generate(self, count: int, fields: set[str]) -> list[dict[str, Any]]:
        result = self.client.complete_json(load_prompt("hypothesis", {"count": count, "fields": sorted(fields)}), "hypotheses")
        if isinstance(result, dict):
            result = result.get("hypotheses", [])
        if not isinstance(result, list):
            raise ValueError("Hypothesis response must be a list")
        valid = [item for item in result if isinstance(item, dict) and self.REQUIRED <= item.keys()]
        if not valid:
            raise ValueError("Hypothesis response contains no valid entries")
        return valid[:count]


from __future__ import annotations

from typing import Any
import json

from .llm_client import LLMClient, load_prompt


class ReflectionAgent:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def reflect(self, trajectory: dict[str, Any]) -> dict[str, Any]:
        result = self.client.complete_json(load_prompt("reflect", {"trajectory": json.dumps(trajectory, ensure_ascii=False)}), "reflection")
        if not isinstance(result, dict):
            raise ValueError("Reflection response must be an object")
        return result

    def mutate(self, trajectory: dict[str, Any]) -> dict[str, Any]:
        result = self.client.complete_json(load_prompt("mutate", {"trajectory": json.dumps(trajectory, ensure_ascii=False)}), "mutation")
        if not isinstance(result, dict) or "expression" not in result:
            raise ValueError("Mutation response must contain expression")
        return result

    def crossover(self, left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
        result = self.client.complete_json(load_prompt("crossover", {"left": json.dumps(left, ensure_ascii=False), "right": json.dumps(right, ensure_ascii=False)}), "crossover")
        if not isinstance(result, dict) or not {"hypothesis", "semantic_description", "expression"} <= result.keys():
            raise ValueError("Crossover response is incomplete")
        return result


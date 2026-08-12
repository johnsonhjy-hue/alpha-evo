from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable
import json
import os
import time


class LLMError(RuntimeError):
    pass


class LLMClient(ABC):
    def __init__(self, model: str, max_retries: int = 3, temperature: float = 0.2) -> None:
        self.model = model
        self.max_retries = max_retries
        self.temperature = temperature

    @abstractmethod
    def complete_json(self, prompt: str, schema_name: str) -> dict[str, Any] | list[dict[str, Any]]:
        raise NotImplementedError


class MockLLMClient(LLMClient):
    """Deterministic provider used for tests and no-key local runs."""

    def complete_json(self, prompt: str, schema_name: str) -> dict[str, Any] | list[dict[str, Any]]:
        if schema_name == "hypotheses":
            mechanisms = [
                ("short-term reversal", "Recent losers may mean-revert", "RANK(-TS_PCTCHANGE($close,5))"),
                ("price-volume confirmation", "Volume confirms directional price moves", "RANK(TS_CORR(TS_PCTCHANGE($close,1),TS_PCTCHANGE($volume,1),10))"),
                ("intraday strength", "Close location captures demand", "RANK(($close-$open)/($high-$low))"),
                ("liquidity shock", "Abnormal turnover precedes repricing", "RANK(TS_ZSCORE($volume,20))"),
                ("trend persistence", "Medium-term trend continues", "RANK(TS_PCTCHANGE($close,20))"),
                ("volatility compression", "Low volatility precedes expansion", "RANK(-TS_STD(TS_PCTCHANGE($close,1),20))"),
                ("vwap pressure", "Price above VWAP signals demand", "RANK(($close-$vwap)/$vwap)"),
                ("overnight gap", "Opening gaps partially persist", "RANK(($open-DELAY($close,1))/DELAY($close,1))"),
                ("cash-flow yield", "Cash generation relative to value is rewarded", "RANK($cash_flow_ttm/$market_cap)"),
                ("size effect", "Smaller firms can earn a premium", "RANK(-LOG($market_cap))"),
            ]
            return [
                {"hypothesis": name, "observation": description, "justification": description,
                 "domain_knowledge": "market microstructure and behavioral finance",
                 "parametric_spec": {"expression_hint": expression}}
                for name, description, expression in mechanisms
            ]
        if schema_name == "factors":
            marker = "EXPRESSION_HINT="
            hint = prompt.split(marker, 1)[1].splitlines()[0].strip() if marker in prompt else "RANK(TS_PCTCHANGE($close,5))"
            return {"semantic_description": "Cross-sectionally ranked signal", "expressions": [hint, f"ZSCORE({hint})", f"TS_MEAN({hint},3)"]}
        if schema_name == "verification":
            return {"passed": True, "reason": "Expression is directionally aligned with its stated mechanism."}
        if schema_name == "reflection":
            return {"observation": "Signal quality can be improved by smoothing", "hypothesis_evaluation": "partially_supported", "decision": "mutate", "improvement_suggestions": ["add short smoothing"]}
        if schema_name == "mutation":
            expression = _extract_json_field(prompt, "expression", "RANK(TS_PCTCHANGE($close,5))")
            return {"hypothesis": "Smoothed " + _extract_json_field(prompt, "hypothesis", "signal"), "semantic_description": "Smoothed parent signal", "expression": f"TS_MEAN({expression},3)"}
        if schema_name == "crossover":
            return {"hypothesis": "Complementary mechanism fusion", "semantic_description": "Average of two complementary ranked mechanisms", "expression": "RANK(TS_PCTCHANGE($close,20)-TS_STD(TS_PCTCHANGE($close,1),10))"}
        if schema_name == "repair":
            return {"expression": "RANK(TS_PCTCHANGE($close,5))", "reason": "Replaced invalid expression with a valid semantic proxy"}
        raise LLMError(f"Mock response is not defined for schema {schema_name!r}")


def _extract_json_field(prompt: str, field: str, default: str) -> str:
    try:
        start = prompt.index("{")
        payload, _ = json.JSONDecoder().raw_decode(prompt[start:])
        return str(payload.get(field, default))
    except (AttributeError, ValueError, json.JSONDecodeError):
        return default


class OpenAIResponsesClient(LLMClient):
    def __init__(self, model: str, max_retries: int = 3, temperature: float = 0.2, api_key_env: str = "OPENAI_API_KEY") -> None:
        super().__init__(model, max_retries, temperature)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMError("Install the optional LLM dependencies with: pip install -e .[llm]") from exc
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise LLMError(f"Environment variable {api_key_env} is not set")
        self.client = OpenAI(api_key=api_key)

    def complete_json(self, prompt: str, schema_name: str) -> dict[str, Any] | list[dict[str, Any]]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.responses.create(
                    model=self.model,
                    input=[{"role": "system", "content": "Return only valid JSON matching the requested contract."}, {"role": "user", "content": prompt}],
                    text={"format": {"type": "json_object"}},
                )
                return json.loads(response.output_text)
            except Exception as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2**attempt)
        raise LLMError(f"LLM request failed after {self.max_retries} attempts: {last_error}")


def build_llm_client(config: dict[str, Any]) -> LLMClient:
    backend = config.get("backend", "mock").lower()
    common = {"model": config.get("model", "gpt-5.6-terra"), "max_retries": int(config.get("max_retries", 3)), "temperature": float(config.get("temperature", 0.2))}
    if backend == "mock":
        return MockLLMClient(**common)
    if backend == "openai":
        return OpenAIResponsesClient(**common, api_key_env=config.get("api_key_env", "OPENAI_API_KEY"))
    raise ValueError(f"Unsupported LLM backend: {backend}")


def load_prompt(name: str, variables: dict[str, Any], prompt_dir: str | Path | None = None) -> str:
    root = Path(prompt_dir) if prompt_dir else Path(__file__).resolve().parents[1] / "prompts"
    template = (root / f"{name}.txt").read_text(encoding="utf-8")
    return template.format(**variables)

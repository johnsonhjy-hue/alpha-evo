from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import json
import logging
import random

import numpy as np
import pandas as pd

from alpha_evo.agents import FactorAgent, HypothesisAgent, ReflectionAgent, VerifierAgent, build_llm_client
from alpha_evo.backtest import TopKDropoutStrategy, evaluate_factor
from alpha_evo.config import ProjectConfig, load_config
from alpha_evo.data import DataGuard, DataRequest, MarketDataLoader, build_data_manager, cross_sectional_zscore
from alpha_evo.data.seed_factors import compatible_seed_factors
from alpha_evo.evolution import FactorCandidate, FactorPool, Trajectory, TrajectoryArchive
from alpha_evo.evolution.crossover import CrossoverEngine
from alpha_evo.evolution.mutation import MutationEngine
from alpha_evo.factor import ExpressionCompiler, ExpressionConstraints, ExpressionError, parse_expression
from alpha_evo.model import FactorSynthesizer

LOGGER = logging.getLogger("alpha_evo")


class AlphaEvolutionPipeline:
    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        data_config = config.section("data")
        self.manager = build_data_manager(data_config)
        self.source_name = data_config.get("source", "market")
        self.loader = MarketDataLoader(self.manager.source(self.source_name), data_config.get("label"))
        self.guard = DataGuard(data_config["splits"])
        self.compiler = ExpressionCompiler()
        expression_config = config.section("expression")
        weights = tuple(config.get("evaluation.complexity_weights", [0.01, 0.05, 0.01]))
        self.constraints = ExpressionConstraints(int(expression_config["max_length"]), int(expression_config["max_base_features"]), weights)  # type: ignore[arg-type]
        client = build_llm_client(config.section("llm"))
        self.hypothesis_agent = HypothesisAgent(client)
        self.factor_agent = FactorAgent(client, self.compiler, int(config.get("evolution.repair_attempts", 3)))
        self.verifier_agent = VerifierAgent(client, self.compiler, self.constraints)
        self.reflection_agent = ReflectionAgent(client)
        self.mutation_engine = MutationEngine(self.reflection_agent)
        self.crossover_engine = CrossoverEngine(self.reflection_agent)
        artifact_dir = Path(config.get("project.artifact_dir", "artifacts"))
        if not artifact_dir.is_absolute():
            artifact_dir = config.source_path.parent / artifact_dir
        self.artifact_dir = artifact_dir
        self.archive = TrajectoryArchive(artifact_dir / "trajectories")
        self.pool = FactorPool(float(config.get("evaluation.correlation_threshold", 0.7)), int(config.get("evolution.pool_max_size", 150)), float(config.get("evolution.pool_fraction", 0.5)))

    def _request(self, include_test: bool = False) -> DataRequest:
        data = self.config.section("data")
        end = data.get("end_date") or data["splits"]["test" if include_test else "valid"][1]
        instruments = tuple(data["instruments"]) if data.get("instruments") else None
        return DataRequest(data.get("start_date") or data["splits"]["train"][0], end, instruments, options={"max_instruments": data.get("max_instruments")})

    def _evaluate(self, trajectory: Trajectory, panel: pd.DataFrame, label: pd.Series) -> FactorCandidate | None:
        try:
            verification = self.verifier_agent.verify(trajectory.hypothesis, trajectory.semantic_description, trajectory.expression, set(panel.columns))
            if not verification["passed"]:
                return None
            values = self.compiler.compile(trajectory.expression, panel)
            values = cross_sectional_zscore(values)
            metrics = evaluate_factor(values, label, int(self.config.get("evaluation.min_cross_section", 5)))
            if not np.isfinite(metrics.rank_ic):
                LOGGER.warning("Rejected expression %s: RankIC is not finite", trajectory.expression)
                return None
            constraint_report = verification["constraints"]
            trajectory.ast = parse_expression(trajectory.expression).to_dict()
            trajectory.code = trajectory.expression
            trajectory.backtest_metrics = metrics.to_dict()
            trajectory.reward = float(metrics.rank_ic) - float(self.config.get("evaluation.complexity_penalty", 0.01)) * constraint_report.complexity
            trajectory.reflection_summary = self.reflection_agent.reflect(trajectory.to_dict())
            self.archive.save(trajectory)
            return FactorCandidate(trajectory, values)
        except (ExpressionError, ValueError, KeyError, TypeError) as exc:
            LOGGER.warning("Rejected expression %s: %s", trajectory.expression, exc)
            return None

    def _initial_candidates(self, panel: pd.DataFrame, label: pd.Series) -> list[FactorCandidate]:
        fields = set(panel.columns)
        candidates: list[FactorCandidate] = []
        for name, expression in compatible_seed_factors(fields).items():
            candidate = self._evaluate(Trajectory(name, f"Deterministic seed factor: {name}", expression), panel, label)
            if candidate:
                candidates.append(candidate)
        hypotheses = self.hypothesis_agent.generate(int(self.config.get("evolution.initial_hypotheses", 10)), fields)
        for hypothesis in hypotheses:
            description, expressions = self.factor_agent.generate(hypothesis, int(self.config.get("evolution.expressions_per_hypothesis", 3)))
            for expression in expressions:
                try:
                    repaired, history = self.factor_agent.validate_or_repair(expression, fields, description)
                except ExpressionError:
                    continue
                trajectory = Trajectory(str(hypothesis["hypothesis"]), description, repaired, repair_history=history)
                candidate = self._evaluate(trajectory, panel, label)
                if candidate:
                    candidates.append(candidate)
        return candidates

    def mine(self, *, rounds: int | None = None) -> dict[str, Any]:
        seed = int(self.config.get("project.seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        bundle = self.loader.load_panel(self._request(False), normalize=True)
        with self.guard.phase("evolution"):
            valid_panel = self.guard.select(bundle.features, "valid")
            valid_label = self.guard.select(bundle.label, "valid")
            initial = self._initial_candidates(valid_panel, valid_label)
            self.pool.update(initial)
            total_rounds = int(self.config.get("evolution.rounds", 5) if rounds is None else rounds)
            for round_number in range(1, total_rounds + 1):
                parents = sorted(self.pool.candidates, key=lambda item: item.trajectory.reward, reverse=True)
                generated: list[FactorCandidate] = []
                for parent in parents[: min(5, len(parents))]:
                    candidate = self._evaluate(self.mutation_engine.propose(parent.trajectory, round_number), valid_panel, valid_label)
                    if candidate:
                        generated.append(candidate)
                for index in range(0, min(6, len(parents) - 1), 2):
                    candidate = self._evaluate(self.crossover_engine.propose(parents[index].trajectory, parents[index + 1].trajectory, round_number), valid_panel, valid_label)
                    if candidate:
                        generated.append(candidate)
                self.pool.update(generated)
                LOGGER.info("Round %d: generated=%d pool=%d", round_number, len(generated), len(self.pool.candidates))
        summary = {
            "loaded_rows": len(bundle.features),
            "instruments": int(bundle.features.index.get_level_values("instrument").nunique()),
            "pool_size": len(self.pool.candidates),
            "factors": [{"trajectory_id": item.trajectory.trajectory_id, "expression": item.trajectory.expression, "rank_ic": item.rank_ic, "reward": item.trajectory.reward} for item in self.pool.candidates],
        }
        self._write_json("mining_summary.json", summary)
        return summary

    def final_report(self) -> dict[str, Any]:
        if not self.pool.candidates:
            self.mine()
        bundle = self.loader.load_panel(self._request(True), normalize=True)
        expressions = {item.trajectory.trajectory_id: item.trajectory.expression for item in self.pool.candidates}
        factor_frame = pd.DataFrame({name: self.compiler.compile(expression, bundle.features) for name, expression in expressions.items()})
        with self.guard.phase("final_report"):
            train = self.guard.select(factor_frame, "train")
            train_label = self.guard.select(bundle.label, "train")
            valid = self.guard.select(factor_frame, "valid")
            valid_label = self.guard.select(bundle.label, "valid")
            test = self.guard.select(factor_frame, "test")
            test_market = self.guard.select(bundle.features, "test")
            synthesizer = FactorSynthesizer(int(self.config.get("project.seed", 42))).fit(pd.concat([train, valid]), pd.concat([train_label, valid_label]))
            model_result = synthesizer.predict(test)
            strategy_config = self.config.section("strategy")
            strategy = TopKDropoutStrategy(**strategy_config).run(model_result.predictions, test_market)
        report = {"model_backend": model_result.backend, "factors": len(expressions), "strategy": strategy.summary(), "feature_importance": model_result.feature_importance}
        self._write_json("final_report.json", report)
        strategy.daily_returns.to_csv(self.artifact_dir / "test_daily_returns.csv", encoding="utf-8")
        return report

    def _write_json(self, name: str, payload: dict[str, Any]) -> None:
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        (self.artifact_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-driven evolutionary alpha mining")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--final-report", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    arguments = parser.parse_args()
    logging.basicConfig(level=getattr(logging, arguments.log_level.upper()), format="%(asctime)s %(levelname)s %(message)s")
    pipeline = AlphaEvolutionPipeline(load_config(arguments.config))
    result = pipeline.final_report() if arguments.final_report else pipeline.mine(rounds=arguments.rounds)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()

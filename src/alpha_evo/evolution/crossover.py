from __future__ import annotations

from alpha_evo.agents import ReflectionAgent
from .trajectory import Trajectory


class CrossoverEngine:
    def __init__(self, reflection_agent: ReflectionAgent) -> None:
        self.agent = reflection_agent

    def propose(self, left: Trajectory, right: Trajectory, round_number: int) -> Trajectory:
        result = self.agent.crossover(left.to_dict(), right.to_dict())
        return Trajectory(
            hypothesis=result["hypothesis"], semantic_description=result["semantic_description"],
            expression=result["expression"], parent_ids=[left.trajectory_id, right.trajectory_id],
            round=round_number, phase="crossover",
        )


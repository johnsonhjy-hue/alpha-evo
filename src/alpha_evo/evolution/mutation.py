from __future__ import annotations

from alpha_evo.agents import ReflectionAgent
from .trajectory import Trajectory


class MutationEngine:
    def __init__(self, reflection_agent: ReflectionAgent) -> None:
        self.agent = reflection_agent

    def propose(self, parent: Trajectory, round_number: int) -> Trajectory:
        result = self.agent.mutate(parent.to_dict())
        return Trajectory(
            hypothesis=result.get("hypothesis", parent.hypothesis),
            semantic_description=result.get("semantic_description", parent.semantic_description),
            expression=result["expression"],
            parent_ids=[parent.trajectory_id], round=round_number, phase="mutation",
        )


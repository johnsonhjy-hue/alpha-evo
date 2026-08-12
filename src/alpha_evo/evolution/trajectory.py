from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import json
import uuid


@dataclass
class Trajectory:
    hypothesis: str
    semantic_description: str
    expression: str
    trajectory_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    parent_ids: list[str] = field(default_factory=list)
    round: int = 0
    phase: str = "init"
    ast: dict[str, Any] | None = None
    code: str | None = None
    repair_history: list[dict[str, Any]] = field(default_factory=list)
    backtest_metrics: dict[str, Any] = field(default_factory=dict)
    reflection_summary: dict[str, Any] = field(default_factory=dict)
    reward: float = float("-inf")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrajectoryArchive:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def save(self, trajectory: Trajectory) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{trajectory.trajectory_id}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(trajectory.to_dict(), ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
        temporary.replace(path)
        return path

    def load_all(self) -> list[Trajectory]:
        if not self.directory.exists():
            return []
        return [Trajectory(**json.loads(path.read_text(encoding="utf-8"))) for path in sorted(self.directory.glob("*.json"))]


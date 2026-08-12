from __future__ import annotations

from dataclasses import dataclass
import math

import pandas as pd

from .trajectory import Trajectory


@dataclass
class FactorCandidate:
    trajectory: Trajectory
    values: pd.Series

    @property
    def rank_ic(self) -> float:
        return float(self.trajectory.backtest_metrics.get("rank_ic", float("-inf")))


class FactorPool:
    def __init__(self, correlation_threshold: float = 0.7, max_size: int = 150, fraction: float = 0.5) -> None:
        self.correlation_threshold = correlation_threshold
        self.max_size = max_size
        self.fraction = fraction
        self.candidates: list[FactorCandidate] = []
        self.seen = 0

    def update(self, candidates: list[FactorCandidate]) -> list[FactorCandidate]:
        self.seen += len(candidates)
        all_candidates = sorted(self.candidates + candidates, key=lambda item: item.rank_ic, reverse=True)
        limit = min(self.max_size, max(1, math.ceil(self.seen * self.fraction)))
        selected: list[FactorCandidate] = []
        for candidate in all_candidates:
            if len(selected) >= limit:
                break
            redundant = False
            for existing in selected:
                aligned = pd.concat([candidate.values, existing.values], axis=1).dropna()
                correlation = aligned.iloc[:, 0].corr(aligned.iloc[:, 1]) if len(aligned) > 1 else float("nan")
                if pd.notna(correlation) and abs(correlation) >= self.correlation_threshold:
                    redundant = True
                    break
            if not redundant:
                selected.append(candidate)
        self.candidates = selected
        return list(self.candidates)


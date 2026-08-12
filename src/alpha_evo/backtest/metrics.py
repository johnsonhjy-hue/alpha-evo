from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorMetrics:
    ic: float
    rank_ic: float
    icir: float
    rank_icir: float
    observations: int
    periods: int
    coverage: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _daily_correlation(factor: pd.Series, label: pd.Series, method: str, min_cross_section: int) -> pd.Series:
    frame = pd.concat({"factor": factor, "label": label}, axis=1).dropna()

    def correlate(group: pd.DataFrame) -> float:
        if len(group) < min_cross_section or group["factor"].nunique() < 2 or group["label"].nunique() < 2:
            return np.nan
        if method == "spearman":
            return float(group["factor"].rank().corr(group["label"].rank()))
        return float(group["factor"].corr(group["label"]))

    return frame.groupby(level="datetime").apply(correlate).dropna()


def _information_ratio(values: pd.Series) -> float:
    std = values.std(ddof=1)
    return float(values.mean() / std * np.sqrt(252)) if len(values) > 1 and std > 0 else np.nan


def evaluate_factor(factor: pd.Series, label: pd.Series, min_cross_section: int = 5) -> FactorMetrics:
    aligned_factor, aligned_label = factor.align(label, join="inner")
    ic = _daily_correlation(aligned_factor, aligned_label, "pearson", min_cross_section)
    rank_ic = _daily_correlation(aligned_factor, aligned_label, "spearman", min_cross_section)
    valid = pd.concat([aligned_factor, aligned_label], axis=1).dropna()
    return FactorMetrics(
        ic=float(ic.mean()) if len(ic) else np.nan,
        rank_ic=float(rank_ic.mean()) if len(rank_ic) else np.nan,
        icir=_information_ratio(ic),
        rank_icir=_information_ratio(rank_ic),
        observations=len(valid),
        periods=int(valid.index.get_level_values("datetime").nunique()),
        coverage=float(len(valid) / max(1, len(aligned_factor))),
    )

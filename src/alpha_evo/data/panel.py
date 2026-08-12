from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


INDEX_NAMES = ("datetime", "instrument")


def validate_panel(frame: pd.DataFrame, required_fields: tuple[str, ...] = ()) -> None:
    if not isinstance(frame.index, pd.MultiIndex) or tuple(frame.index.names) != INDEX_NAMES:
        raise ValueError(f"Panel index must be MultiIndex{INDEX_NAMES}")
    missing = sorted(set(required_fields) - set(frame.columns))
    if missing:
        raise ValueError(f"Panel is missing required fields: {missing}")
    if not frame.index.is_unique:
        raise ValueError("Panel index contains duplicate (datetime, instrument) rows")


def cross_sectional_zscore(values: pd.Series, min_count: int = 2) -> pd.Series:
    def normalize(group: pd.Series) -> pd.Series:
        valid = group.dropna()
        if len(valid) < min_count:
            return pd.Series(np.nan, index=group.index)
        std = valid.std(ddof=0)
        if not np.isfinite(std) or std <= 0:
            return pd.Series(0.0, index=group.index).where(group.notna())
        return (group - valid.mean()) / std

    return values.groupby(level="datetime", group_keys=False).apply(normalize).sort_index()


@dataclass
class PanelBundle:
    features: pd.DataFrame
    label: pd.Series

    def __post_init__(self) -> None:
        validate_panel(self.features)
        if not self.label.index.equals(self.features.index):
            raise ValueError("Feature and label indexes must match")
        self.label.name = self.label.name or "label"

    def subset(self, start: str | pd.Timestamp, end: str | pd.Timestamp) -> "PanelBundle":
        dates = self.features.index.get_level_values("datetime")
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        return PanelBundle(self.features.loc[mask].copy(), self.label.loc[mask].copy())


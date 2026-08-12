from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd


@dataclass(frozen=True)
class DataRequest:
    start: str | pd.Timestamp | None = None
    end: str | pd.Timestamp | None = None
    instruments: tuple[str, ...] | None = None
    fields: tuple[str, ...] | None = None
    options: dict[str, Any] = field(default_factory=dict)


class DataSource(ABC):
    """Provider contract for data indexed by (datetime, instrument)."""

    namespace = "features"

    @abstractmethod
    def load(self, request: DataRequest) -> pd.DataFrame:
        raise NotImplementedError

    def available_fields(self) -> set[str]:
        return set()


class FeatureDataSource(DataSource):
    """Marker interface for point-in-time features such as fundamentals."""

    namespace = "features"


class PointInTimeDataSource(FeatureDataSource):
    """Contract for sparse features that become known on an effective date."""

    effective_date_field = "effective_datetime"


def point_in_time_join(
    market: pd.DataFrame,
    features: pd.DataFrame,
    *,
    effective_date_field: str = "effective_datetime",
) -> pd.DataFrame:
    """Backward as-of join per instrument, never using future feature releases."""
    if effective_date_field in features.columns:
        sparse = features.reset_index(drop=False)
        sparse["datetime"] = pd.to_datetime(sparse[effective_date_field])
    else:
        sparse = features.reset_index()
    base = market.reset_index()
    base["datetime"] = pd.to_datetime(base["datetime"])
    sparse["datetime"] = pd.to_datetime(sparse["datetime"])
    overlapping = [column for column in sparse.columns if column in base.columns and column not in {"datetime", "instrument"}]
    sparse = sparse.drop(columns=overlapping)
    merged: list[pd.DataFrame] = []
    for instrument, market_group in base.groupby("instrument", sort=False):
        feature_group = sparse.loc[sparse["instrument"] == instrument].sort_values("datetime")
        market_group = market_group.sort_values("datetime")
        if feature_group.empty:
            merged.append(market_group)
            continue
        merged.append(pd.merge_asof(market_group, feature_group.drop(columns="instrument"), on="datetime", direction="backward", allow_exact_matches=True))
        merged[-1]["instrument"] = instrument
    return pd.concat(merged, ignore_index=True).set_index(["datetime", "instrument"]).sort_index()


class DataManager:
    """Registry and merger for independently replaceable data providers."""

    def __init__(self) -> None:
        self._sources: dict[str, DataSource] = {}

    def register(self, name: str, source: DataSource, *, replace: bool = False) -> None:
        if name in self._sources and not replace:
            raise ValueError(f"Data source already registered: {name}")
        self._sources[name] = source

    def source(self, name: str) -> DataSource:
        try:
            return self._sources[name]
        except KeyError as exc:
            raise KeyError(f"Unknown data source {name!r}; available={sorted(self._sources)}") from exc

    def load(self, name: str, request: DataRequest) -> pd.DataFrame:
        return self.source(name).load(request)

    def merge(
        self,
        names: Iterable[str],
        request: DataRequest,
        *,
        namespace_columns: bool = True,
    ) -> pd.DataFrame:
        frames: list[tuple[DataSource, pd.DataFrame]] = []
        for name in names:
            source = self.source(name)
            frame = source.load(request)
            if namespace_columns:
                protected = {source.effective_date_field} if isinstance(source, PointInTimeDataSource) else set()
                frame = frame.rename(
                    columns={column: f"{source.namespace}.{column}" for column in frame.columns if column not in protected}
                )
            frames.append((source, frame))
        if not frames:
            return pd.DataFrame()
        merged = frames[0][1]
        for source, frame in frames[1:]:
            if isinstance(source, PointInTimeDataSource):
                merged = point_in_time_join(merged, frame, effective_date_field=source.effective_date_field)
            else:
                merged = merged.join(frame, how="left")
        return merged.sort_index()

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._sources))

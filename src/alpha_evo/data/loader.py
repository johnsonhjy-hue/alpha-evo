from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .panel import PanelBundle, cross_sectional_zscore, validate_panel
from .sources import DataManager, DataRequest, DataSource


@dataclass
class CsvDirectorySource(DataSource):
    root: Path
    field_mapping: dict[str, str]
    file_pattern: str = "*.csv"
    encoding: str = "gb18030"
    skip_rows: int = 1
    required_fields: tuple[str, ...] = ("open", "high", "low", "close", "volume")
    namespace: str = "market"
    default_max_instruments: int | None = None

    def __post_init__(self) -> None:
        self.root = Path(self.root).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Market data directory does not exist: {self.root}")

    def available_fields(self) -> set[str]:
        return set(self.field_mapping.values())

    def _paths(self, request: DataRequest) -> list[Path]:
        if request.instruments:
            paths = [self.root / f"{instrument}.csv" for instrument in request.instruments]
            missing = [path.stem for path in paths if not path.exists()]
            if missing:
                raise FileNotFoundError(f"Missing instrument files: {missing[:10]}")
        else:
            paths = sorted(self.root.glob(self.file_pattern))
        maximum = request.options.get("max_instruments", self.default_max_instruments)
        if not maximum or request.instruments:
            return paths[: int(maximum)] if maximum else paths
        buckets: dict[str, list[Path]] = {}
        for path in paths:
            prefix = path.stem[:2].lower()
            buckets.setdefault(prefix, []).append(path)
        selected: list[Path] = []
        ordered_prefixes = [prefix for prefix in ("sh", "sz", "bj") if prefix in buckets]
        ordered_prefixes.extend(sorted(set(buckets) - set(ordered_prefixes)))
        while len(selected) < int(maximum):
            added = False
            for prefix in ordered_prefixes:
                if buckets[prefix]:
                    selected.append(buckets[prefix].pop(0))
                    added = True
                    if len(selected) >= int(maximum):
                        break
            if not added:
                break
        return selected

    def _load_one(self, path: Path, request: DataRequest) -> pd.DataFrame:
        raw = pd.read_csv(
            path,
            encoding=self.encoding,
            skiprows=self.skip_rows,
            low_memory=False,
        )
        selected_source_fields = [field for field in self.field_mapping if field in raw.columns]
        frame = raw.loc[:, selected_source_fields].rename(columns=self.field_mapping)
        if "instrument" not in frame:
            frame["instrument"] = path.stem
        if "datetime" not in frame:
            raise ValueError(f"No datetime field found in {path.name}")
        frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
        frame["instrument"] = frame["instrument"].fillna(path.stem).astype(str).str.lower()
        if request.start is not None:
            frame = frame.loc[frame["datetime"] >= pd.Timestamp(request.start)]
        if request.end is not None:
            frame = frame.loc[frame["datetime"] <= pd.Timestamp(request.end)]
        numeric = [column for column in frame if column not in {"datetime", "instrument"}]
        frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
        if request.fields:
            requested = set(request.fields) | {"datetime", "instrument"}
            frame = frame[[column for column in frame.columns if column in requested]]
        return frame

    def load(self, request: DataRequest) -> pd.DataFrame:
        paths = self._paths(request)
        if not paths:
            raise FileNotFoundError(f"No files matching {self.file_pattern!r} in {self.root}")
        frames = [frame for path in paths if not (frame := self._load_one(path, request)).empty]
        if not frames:
            empty_index = pd.MultiIndex.from_arrays([[], []], names=["datetime", "instrument"])
            return pd.DataFrame(index=empty_index)
        panel = pd.concat(frames, ignore_index=True)
        panel = panel.dropna(subset=["datetime", "instrument"])
        panel = panel.drop_duplicates(["datetime", "instrument"], keep="last")
        panel = panel.set_index(["datetime", "instrument"]).sort_index()
        panel = panel.replace([np.inf, -np.inf], np.nan)
        panel = panel.groupby(level="instrument", group_keys=False).ffill()
        if "vwap" not in panel:
            if {"amount", "volume"}.issubset(panel.columns):
                panel["vwap"] = panel["amount"].div(panel["volume"].replace(0, np.nan))
            elif {"high", "low", "close"}.issubset(panel.columns):
                panel["vwap"] = panel[["high", "low", "close"]].mean(axis=1)
        validate_panel(panel, tuple(field for field in self.required_fields if not request.fields or field in request.fields))
        return panel


class MarketDataLoader:
    def __init__(self, source: DataSource, label_config: dict[str, Any] | None = None) -> None:
        self.source = source
        self.label_config = label_config or {"price_field": "close", "entry_lag": 1, "exit_lag": 2}

    def load_panel(self, request: DataRequest, *, normalize: bool = True) -> PanelBundle:
        panel = self.source.load(request)
        price_field = self.label_config.get("price_field", "close")
        entry_lag = int(self.label_config.get("entry_lag", 1))
        exit_lag = int(self.label_config.get("exit_lag", 2))
        if price_field not in panel:
            raise ValueError(f"Cannot build label without price field {price_field!r}")
        grouped = panel[price_field].groupby(level="instrument", group_keys=False)
        label = grouped.shift(-exit_lag).div(grouped.shift(-entry_lag)).sub(1.0).rename("label")
        valid = label.notna()
        panel, label = panel.loc[valid], label.loc[valid]
        if normalize:
            label = cross_sectional_zscore(label)
        return PanelBundle(panel, label)


def build_data_manager(data_config: dict[str, Any]) -> DataManager:
    source_name = data_config.get("source", "market")
    source = CsvDirectorySource(
        root=Path(data_config["path"]),
        field_mapping=dict(data_config.get("fields", {})),
        file_pattern=data_config.get("file_pattern", "*.csv"),
        encoding=data_config.get("encoding", "gb18030"),
        skip_rows=int(data_config.get("skip_rows", 0)),
        required_fields=tuple(data_config.get("required_fields", ())),
        namespace=data_config.get("feature_namespace", "market"),
        default_max_instruments=data_config.get("max_instruments"),
    )
    manager = DataManager()
    manager.register(source_name, source)
    return manager

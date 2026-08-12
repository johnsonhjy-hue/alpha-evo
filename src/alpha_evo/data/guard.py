from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator, Mapping, Sequence

import pandas as pd


class DataLeakageError(RuntimeError):
    """Raised when test data is accessed before the final reporting phase."""


_phase: ContextVar[str] = ContextVar("alpha_evo_phase", default="development")


@dataclass(frozen=True)
class DateRange:
    start: pd.Timestamp
    end: pd.Timestamp


class DataGuard:
    ALLOWED_BY_PHASE: Mapping[str, frozenset[str]] = {
        "development": frozenset({"train", "valid"}),
        "evolution": frozenset({"valid"}),
        "training": frozenset({"train", "valid"}),
        "final_report": frozenset({"train", "valid", "test"}),
    }

    def __init__(self, splits: Mapping[str, Sequence[str]]) -> None:
        self.splits = {
            name: DateRange(pd.Timestamp(bounds[0]), pd.Timestamp(bounds[1]))
            for name, bounds in splits.items()
        }
        required = {"train", "valid", "test"}
        if set(self.splits) != required:
            raise ValueError(f"Splits must contain exactly {sorted(required)}")
        ordered = [self.splits[name] for name in ("train", "valid", "test")]
        if not (ordered[0].end < ordered[1].start and ordered[1].end < ordered[2].start):
            raise ValueError("train, valid and test date ranges must be ordered and non-overlapping")

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        if name not in self.ALLOWED_BY_PHASE:
            raise ValueError(f"Unknown data access phase: {name}")
        token = _phase.set(name)
        try:
            yield
        finally:
            _phase.reset(token)

    def assert_access(self, split: str) -> None:
        phase = _phase.get()
        if split not in self.ALLOWED_BY_PHASE[phase]:
            raise DataLeakageError(f"Split {split!r} is forbidden during phase {phase!r}")

    def select(self, obj: pd.DataFrame | pd.Series, split: str) -> pd.DataFrame | pd.Series:
        self.assert_access(split)
        bounds = self.splits[split]
        if isinstance(obj.index, pd.MultiIndex):
            dates = obj.index.get_level_values("datetime")
        else:
            dates = pd.DatetimeIndex(obj.index)
        return obj.loc[(dates >= bounds.start) & (dates <= bounds.end)].copy()


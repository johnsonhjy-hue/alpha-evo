from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

Series = pd.Series


def _by_instrument(value: Series):
    return value.groupby(level="instrument", group_keys=False)


def _by_date(value: Series):
    return value.groupby(level="datetime", group_keys=False)


def _window(value: float) -> int:
    result = int(value)
    if result <= 0:
        raise ValueError("Window must be a positive integer")
    return result


def _rolling(value: Series, window: float, method: str, *args) -> Series:
    grouped = _by_instrument(value)
    rolling = grouped.rolling(_window(window), min_periods=max(2, _window(window) // 3))
    result = getattr(rolling, method)(*args)
    return result.droplevel(0).reindex(value.index)


def _rolling_pair(left: Series, right: Series, window: float, covariance: bool = False) -> Series:
    frame = pd.concat({"left": left, "right": right}, axis=1)
    method = "cov" if covariance else "corr"
    periods = _window(window)
    pieces: list[Series] = []
    for instrument, group in frame.groupby(level="instrument", sort=False):
        dates = group.index.get_level_values("datetime")
        lhs = Series(group["left"].to_numpy(), index=dates)
        rhs = Series(group["right"].to_numpy(), index=dates)
        values = getattr(lhs.rolling(periods, min_periods=max(2, periods // 3)), method)(rhs)
        index = pd.MultiIndex.from_arrays(
            [dates, np.repeat(instrument, len(dates))], names=["datetime", "instrument"]
        )
        pieces.append(Series(values.to_numpy(), index=index))
    return pd.concat(pieces).reindex(left.index) if pieces else Series(np.nan, index=left.index)


def _rank_last(values: np.ndarray) -> float:
    valid = pd.Series(values).dropna()
    return np.nan if valid.empty else float(valid.rank(pct=True).iloc[-1])


def _arg(values: np.ndarray, maximum: bool) -> float:
    if np.all(np.isnan(values)):
        return np.nan
    return float(np.nanargmax(values) if maximum else np.nanargmin(values))


def _safe_div(left, right):
    denominator = right.where(right.abs() > 1e-12) if isinstance(right, Series) else (np.nan if abs(right) <= 1e-12 else right)
    return left / denominator


@dataclass(frozen=True)
class Operator:
    name: str
    arity: int
    func: Callable
    category: str


class OperatorRegistry:
    def __init__(self) -> None:
        self._operators: dict[str, Operator] = {}

    def register(self, name: str, arity: int, func: Callable, category: str) -> None:
        key = name.upper()
        if key in self._operators:
            raise ValueError(f"Duplicate operator: {key}")
        self._operators[key] = Operator(key, arity, func, category)

    def get(self, name: str) -> Operator:
        try:
            return self._operators[name.upper()]
        except KeyError as exc:
            raise KeyError(f"Unknown operator: {name}") from exc

    def __contains__(self, name: str) -> bool:
        return name.upper() in self._operators

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._operators))


def _build_registry() -> OperatorRegistry:
    registry = OperatorRegistry()
    add = registry.register
    add("DELTA", 2, lambda x, n: _by_instrument(x).diff(_window(n)), "time_series")
    add("DELAY", 2, lambda x, n: _by_instrument(x).shift(_window(n)), "time_series")
    for name, method in (("TS_MEAN", "mean"), ("TS_STD", "std"), ("TS_VAR", "var"), ("TS_MAX", "max"), ("TS_MIN", "min"), ("TS_SUM", "sum"), ("TS_SKEW", "skew"), ("TS_KURT", "kurt")):
        add(name, 2, lambda x, n, method=method: _rolling(x, n, method), "time_series")
    add("TS_RANK", 2, lambda x, n: _rolling(x, n, "apply", _rank_last, True), "time_series")
    add("TS_CORR", 3, lambda x, y, n: _rolling_pair(x, y, n), "time_series")
    add("TS_COVARIANCE", 3, lambda x, y, n: _rolling_pair(x, y, n, True), "time_series")
    add("TS_ARGMAX", 2, lambda x, n: _rolling(x, n, "apply", lambda a: _arg(a, True), True), "time_series")
    add("TS_ARGMIN", 2, lambda x, n: _rolling(x, n, "apply", lambda a: _arg(a, False), True), "time_series")
    add("TS_PCTCHANGE", 2, lambda x, n: _by_instrument(x).pct_change(_window(n)), "time_series")
    add("TS_ZSCORE", 2, lambda x, n: _safe_div(x - _rolling(x, n, "mean"), _rolling(x, n, "std")), "time_series")
    add("TS_QUANTILE", 3, lambda x, n, q: _rolling(x, n, "quantile", float(q)), "time_series")

    add("RANK", 1, lambda x: _by_date(x).rank(pct=True), "cross_section")
    add("ZSCORE", 1, lambda x: _by_date(x).transform(lambda g: _safe_div(g - g.mean(), pd.Series(g.std(ddof=0), index=g.index))), "cross_section")
    add("SCALE", 1, lambda x: _by_date(x).transform(lambda g: _safe_div(g, pd.Series(g.abs().sum(), index=g.index))), "cross_section")
    for name, method in (("MEAN", "mean"), ("STD", "std"), ("MEDIAN", "median"), ("MAX", "max"), ("MIN", "min"), ("SKEW", "skew")):
        add(name, 1, lambda x, method=method: _by_date(x).transform(method), "cross_section")
    add("KURT", 1, lambda x: _by_date(x).transform(lambda g: g.kurt()), "cross_section")

    add("ABS", 1, np.abs, "math")
    add("SIGN", 1, np.sign, "math")
    add("LOG", 1, lambda x: np.log(x.where(x > 0)) if isinstance(x, Series) else (np.log(x) if x > 0 else np.nan), "math")
    add("EXP", 1, lambda x: np.exp(np.clip(x, -50, 50)), "math")
    add("SQRT", 1, lambda x: np.sqrt(x.where(x >= 0)) if isinstance(x, Series) else (np.sqrt(x) if x >= 0 else np.nan), "math")
    add("POW", 2, lambda x, y: np.power(x, y), "math")
    add("INV", 1, lambda x: _safe_div(1.0, x), "math")

    add("SMA", 2, lambda x, n: _rolling(x, n, "mean"), "technical")
    add("EMA", 2, lambda x, n: _by_instrument(x).transform(lambda g: g.ewm(span=_window(n), adjust=False).mean()), "technical")
    add("WMA", 2, lambda x, n: _rolling(x, n, "apply", lambda a: np.average(a, weights=np.arange(1, len(a) + 1)), True), "technical")
    add("MACD", 3, lambda x, fast, slow: _by_instrument(x).transform(lambda g: g.ewm(span=_window(fast), adjust=False).mean() - g.ewm(span=_window(slow), adjust=False).mean()), "technical")
    add("RSI", 2, lambda x, n: 100 - _safe_div(100, 1 + _safe_div(_rolling(_by_instrument(x).diff().clip(lower=0), n, "mean"), _rolling(-_by_instrument(x).diff().clip(upper=0), n, "mean"))), "technical")
    add("BB_UPPER", 3, lambda x, n, k: _rolling(x, n, "mean") + float(k) * _rolling(x, n, "std"), "technical")
    add("BB_LOWER", 3, lambda x, n, k: _rolling(x, n, "mean") - float(k) * _rolling(x, n, "std"), "technical")
    add("DECAYLINEAR", 2, lambda x, n: _rolling(x, n, "apply", lambda a: np.average(a, weights=np.arange(1, len(a) + 1)), True), "technical")
    add("REGBETA", 3, lambda y, x, n: _safe_div(_rolling_pair(y, x, n, True), _rolling(x, n, "var")), "technical")
    add("REGRESI", 3, lambda y, x, n: y - _safe_div(_rolling_pair(y, x, n, True), _rolling(x, n, "var")) * x, "technical")

    for name, func in (("GT", lambda x, y: x > y), ("LT", lambda x, y: x < y), ("GE", lambda x, y: x >= y), ("LE", lambda x, y: x <= y), ("AND", lambda x, y: x.astype(bool) & y.astype(bool)), ("OR", lambda x, y: x.astype(bool) | y.astype(bool))):
        add(name, 2, func, "logic")
    add("WHERE", 3, lambda cond, yes, no: yes.where(cond.astype(bool), no) if isinstance(yes, Series) else np.where(cond, yes, no), "logic")

    add("COUNT", 2, lambda cond, n: _rolling(cond.astype(float), n, "sum"), "auxiliary")
    add("SUMIF", 3, lambda x, cond, n: _rolling(x.where(cond.astype(bool), 0.0), n, "sum"), "auxiliary")
    add("FILTER", 2, lambda x, cond: x.where(cond.astype(bool)), "auxiliary")
    add("PROD", 2, lambda x, n: _rolling(x, n, "apply", np.prod, True), "auxiliary")
    add("HIGHDAY", 2, lambda x, n: _window(n) - 1 - _rolling(x, n, "apply", lambda a: _arg(a, True), True), "auxiliary")
    add("LOWDAY", 2, lambda x, n: _window(n) - 1 - _rolling(x, n, "apply", lambda a: _arg(a, False), True), "auxiliary")
    return registry


DEFAULT_REGISTRY = _build_registry()

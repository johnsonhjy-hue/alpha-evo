from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class StrategyResult:
    daily_returns: pd.Series
    equity_curve: pd.Series
    annualized_return: float
    information_ratio: float
    max_drawdown: float
    average_turnover: float

    def summary(self) -> dict[str, float]:
        return {
            "annualized_return": self.annualized_return,
            "information_ratio": self.information_ratio,
            "max_drawdown": self.max_drawdown,
            "average_turnover": self.average_turnover,
        }


class TopKDropoutStrategy:
    def __init__(self, top_k: int = 50, n_drop: int = 5, buy_cost: float = 0.0005, sell_cost: float = 0.0015) -> None:
        self.top_k = top_k
        self.n_drop = n_drop
        self.buy_cost = buy_cost
        self.sell_cost = sell_cost

    def run(
        self,
        scores: pd.Series,
        market: pd.DataFrame,
        *,
        tradable: Callable[[pd.Timestamp, str, str], bool] | None = None,
        benchmark: pd.Series | None = None,
    ) -> StrategyResult:
        if "open" not in market:
            raise ValueError("Strategy requires market.open")
        opens = market["open"].unstack("instrument").sort_index()
        forward_returns = opens.shift(-2).div(opens.shift(-1)).sub(1.0)
        score_table = scores.unstack("instrument").reindex(opens.index)
        holdings: set[str] = set()
        daily: dict[pd.Timestamp, float] = {}
        turnovers: list[float] = []
        for date, row in score_table.iterrows():
            if date not in forward_returns.index or not forward_returns.loc[date].notna().any():
                continue
            ranking = row.dropna().sort_values(ascending=False)
            if ranking.empty:
                continue
            held_ranked = [item for item in ranking.index if item in holdings]
            sell_candidates = held_ranked[-self.n_drop :] if self.n_drop else []
            sells = {item for item in sell_candidates if tradable is None or tradable(date, item, "sell")}
            remaining = holdings - sells
            buy_candidates = [item for item in ranking.index[: self.top_k] if item not in remaining]
            needed = max(0, self.top_k - len(remaining))
            ordered_buys = [item for item in buy_candidates if tradable is None or tradable(date, item, "buy")][:needed]
            buys = set(ordered_buys)
            next_holdings = remaining | buys
            realized = forward_returns.loc[date, list(next_holdings)].dropna() if next_holdings else pd.Series(dtype=float)
            gross = float(realized.mean()) if len(realized) else 0.0
            cost = len(buys) / max(1, self.top_k) * self.buy_cost + len(sells) / max(1, self.top_k) * self.sell_cost
            daily[date] = gross - cost
            turnovers.append((len(buys) + len(sells)) / max(1, 2 * self.top_k))
            holdings = next_holdings
        returns = pd.Series(daily, name="strategy_return").sort_index().dropna()
        if benchmark is not None:
            returns = returns.sub(benchmark.reindex(returns.index).fillna(0.0))
        equity = (1.0 + returns).cumprod()
        years = max(len(returns) / 252, 1 / 252)
        annualized = float(equity.iloc[-1] ** (1 / years) - 1) if len(equity) else np.nan
        std = returns.std(ddof=1)
        ir = float(returns.mean() / std * np.sqrt(252)) if len(returns) > 1 and std > 0 else np.nan
        drawdown = equity.div(equity.cummax()).sub(1.0)
        return StrategyResult(returns, equity, annualized, ir, float(drawdown.min()) if len(drawdown) else np.nan, float(np.mean(turnovers)) if turnovers else 0.0)

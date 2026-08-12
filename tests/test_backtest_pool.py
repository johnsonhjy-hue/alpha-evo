import numpy as np
import pandas as pd

from alpha_evo.backtest import evaluate_factor
from alpha_evo.evolution import FactorCandidate, FactorPool, Trajectory


def test_metrics_and_pool_remove_functional_duplicates():
    index = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=10), list("abcdef")], names=["datetime", "instrument"])
    factor = pd.Series(np.tile(np.arange(6), 10), index=index, dtype=float)
    label = factor + np.random.default_rng(1).normal(0, 0.01, len(index))
    metrics = evaluate_factor(factor, label)
    assert metrics.rank_ic > 0.99
    high = Trajectory("h", "h", "$close", backtest_metrics={"rank_ic": 0.2})
    low = Trajectory("l", "l", "$open", backtest_metrics={"rank_ic": 0.1})
    pool = FactorPool(correlation_threshold=0.7, max_size=10, fraction=1.0)
    selected = pool.update([FactorCandidate(low, factor * 2), FactorCandidate(high, factor)])
    assert [item.trajectory.hypothesis for item in selected] == ["h"]


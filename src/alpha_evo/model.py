from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ModelResult:
    predictions: pd.Series
    backend: str
    feature_importance: dict[str, float]


class FactorSynthesizer:
    """LightGBM factor synthesis with a sklearn fallback for local smoke runs."""

    def __init__(self, seed: int = 42, params: dict[str, Any] | None = None) -> None:
        self.seed = seed
        self.params = params or {}
        self.model: Any = None
        self.backend = ""

    def fit(self, features: pd.DataFrame, label: pd.Series) -> "FactorSynthesizer":
        x, y = features.align(label, join="inner", axis=0)
        valid = y.notna() & x.notna().any(axis=1)
        x, y = x.loc[valid].replace([np.inf, -np.inf], np.nan).fillna(0.0), y.loc[valid]
        try:
            from lightgbm import LGBMRegressor

            defaults = {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 31, "random_state": self.seed, "verbosity": -1}
            self.model = LGBMRegressor(**(defaults | self.params))
            self.backend = "lightgbm"
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingRegressor

            allowed = {key: value for key, value in self.params.items() if key in {"learning_rate", "max_iter", "max_leaf_nodes", "l2_regularization"}}
            self.model = HistGradientBoostingRegressor(random_state=self.seed, **allowed)
            self.backend = "sklearn_hist_gradient_boosting"
        self.model.fit(x, y)
        self.columns_ = list(x.columns)
        return self

    def predict(self, features: pd.DataFrame) -> ModelResult:
        if self.model is None:
            raise RuntimeError("Synthesizer must be fitted before prediction")
        x = features.reindex(columns=self.columns_).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        predictions = pd.Series(self.model.predict(x), index=x.index, name="model_score")
        values = getattr(self.model, "feature_importances_", np.zeros(len(self.columns_)))
        importance = {name: float(value) for name, value in zip(self.columns_, values)}
        return ModelResult(predictions, self.backend, importance)


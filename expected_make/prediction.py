"""Prediction helpers shared by the expected-make stage model families."""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class ProbabilityEstimator(Protocol):
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


def predict_proba_safe(model: ProbabilityEstimator, X: pd.DataFrame) -> np.ndarray:
    """Predict complete rows; leave rows with missing features as NaN."""
    mask = ~X.isna().any(axis=1)
    out = np.full(len(X), np.nan)
    if mask.any():
        out[mask.to_numpy()] = model.predict_proba(X.loc[mask].to_numpy(dtype=float))[:, 1]
    return out

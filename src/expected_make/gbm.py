"""
Advanced model: gradient-boosted trees.

Deliberately conservative -- this sample is tiny (141 shots
on 1 game right now; ~1,000-1,500 once all games are available). No
hyperparameter grid search. A small, fixed, shallow-tree configuration is
used throughout; the only thing that varies between calls is the feature
set (B0 vs B1), never the hyperparameters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from .prediction import predict_proba_safe as _predict_proba_safe

# Fixed, conservative hyperparameters -- chosen once, not tuned, per
#.
GBM_PARAMS = dict(
    n_estimators=100,
    max_depth=2,
    learning_rate=0.05,
    subsample=0.8,
    min_samples_leaf=10,
    random_state=20260916,
)


def fit_gbm(X: pd.DataFrame, y: np.ndarray) -> GradientBoostingClassifier:
    """Fit on rows with complete features; sklearn's GradientBoostingClassifier
    cannot handle NaNs, so (as with the logistic baseline) rows with any
    missing feature are dropped, explicitly, rather than imputed.
    """
    mask = ~X.isna().any(axis=1)
    gbm = GradientBoostingClassifier(**GBM_PARAMS)
    gbm.fit(X.loc[mask].to_numpy(dtype=float), np.asarray(y)[mask.to_numpy()])
    return gbm


def predict_proba_safe(gbm: GradientBoostingClassifier, X: pd.DataFrame) -> np.ndarray:
    return _predict_proba_safe(gbm, X)


def feature_importance_table(gbm: GradientBoostingClassifier, feature_names) -> pd.DataFrame:
    imp = gbm.feature_importances_
    return pd.DataFrame({"feature": feature_names, "importance": imp}).sort_values(
        "importance", ascending=False).reset_index(drop=True)

"""
Baseline interpretable logistic model.

`statsmodels` is not installed in this environment and there is no network
access to install it (same documented constraint as the ingest stage's
pyarrow/pytest substitutions). Rather than lose the interpretable
coefficient table (standard errors, z, p-values) that statsmodels would
normally give for free, we fit with sklearn's unpenalized LogisticRegression
and compute the classical maximum-likelihood covariance matrix ourselves
from the Fisher information (X^T W X, W = diag(p(1-p))) -- this is the
textbook formula and reproduces statsmodels' output for a plain (non-
regularized) logistic fit up to solver tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import warnings
warnings.filterwarnings("ignore", message="Setting penalty=None.*")
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from .prediction import predict_proba_safe as _predict_proba_safe


@dataclass
class LogisticFitResult:
    model: LogisticRegression
    feature_names: List[str]
    coef_table: pd.DataFrame  # feature, coef, se, z, p_value
    used_rows: np.ndarray     # boolean mask into the original X of rows actually fit (missing-safe)


def fit_interpretable_logistic(X: pd.DataFrame, y: np.ndarray, add_intercept: bool = True) -> LogisticFitResult:
    """Fit an unpenalized logistic regression and return a full coefficient
    table with classical (non-robust) standard errors and Wald p-values.

    Rows with ANY missing feature value are dropped for this fit (missing-
    value behavior is explicit, not imputed) -- `used_rows` records which.
    """
    mask = ~X.isna().any(axis=1)
    X_used = X.loc[mask].to_numpy(dtype=float)
    y_used = np.asarray(y)[mask.to_numpy()]

    lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=2000)
    lr.fit(X_used, y_used)

    p = lr.predict_proba(X_used)[:, 1]
    W = p * (1 - p)

    design = X_used
    names = list(X.columns)
    if add_intercept:
        design = np.column_stack([np.ones(len(X_used)), X_used])
        names = ["intercept"] + names

    # Fisher information: X^T diag(W) X
    WX = design * W[:, None]
    fisher = design.T @ WX
    try:
        cov = np.linalg.inv(fisher)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(fisher)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))

    coefs = np.concatenate([[lr.intercept_[0]], lr.coef_[0]]) if add_intercept else lr.coef_[0]
    z = coefs / np.where(se == 0, np.nan, se)
    p_value = 2 * (1 - stats.norm.cdf(np.abs(z)))

    coef_table = pd.DataFrame({"feature": names, "coef": coefs, "se": se, "z": z, "p_value": p_value})
    return LogisticFitResult(model=lr, feature_names=list(X.columns), coef_table=coef_table, used_rows=mask.to_numpy())


def predict_proba_safe(fit: LogisticFitResult, X: pd.DataFrame) -> np.ndarray:
    """Predict on new data. Rows with missing features get NaN (never a
    fabricated default probability) -- callers must decide how to handle
    that explicitly (e.g. drop, or use the intercept-only rate).
    """
    return _predict_proba_safe(fit.model, X)


def fit_intercept_only(y: np.ndarray) -> float:
    """The simplest possible reference model:
    predicts the empirical make rate for every shot, always.
    """
    return float(np.mean(y))

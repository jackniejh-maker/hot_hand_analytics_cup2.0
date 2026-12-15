"""
Evaluation metrics for the expected-make stage.

Primary: log loss, Brier score.
Calibration: reliability table, calibration intercept/slope (Cox
calibration -- fit Y ~ logit(p_hat) and read off the intercept/slope),
expected calibration error (ECE).
Secondary: ROC-AUC, PR-AUC, predicted-probability distribution.
"""
from __future__ import annotations

from typing import Dict, Optional

import warnings
warnings.filterwarnings("ignore", message="Setting penalty=None.*")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                              roc_auc_score)

EPS = 1e-6


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, EPS, 1 - EPS)


def _logit(p: np.ndarray) -> np.ndarray:
    p = _clip(p)
    return np.log(p / (1 - p))


def calibration_intercept_slope(y_true: np.ndarray, p_hat: np.ndarray) -> Dict[str, float]:
    """Cox calibration: fit y ~ a + b * logit(p_hat) via unpenalized
    logistic regression. Perfect calibration -> intercept ~ 0, slope ~ 1.
    Slope < 1 => predictions too extreme (overconfident); slope > 1 =>
    predictions too moderate (underconfident). Intercept != 0 => systematic
    over/under-prediction on average (calibration-in-the-large).
    """
    x = _logit(np.asarray(p_hat)).reshape(-1, 1)
    y = np.asarray(y_true)
    if y.min() == y.max():
        return {"intercept": float("nan"), "slope": float("nan"),
                "note": "y_true has only one class in this sample; calibration slope/intercept undefined."}
    lr = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000)
    lr.fit(x, y)
    return {"intercept": float(lr.intercept_[0]), "slope": float(lr.coef_[0, 0])}


def reliability_table(y_true: np.ndarray, p_hat: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p_hat)})
    try:
        df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    except ValueError:
        df["bin"] = pd.cut(df["p"], bins=min(n_bins, df["p"].nunique()))
    out = df.groupby("bin", observed=True).agg(
        n=("y", "size"), mean_predicted=("p", "mean"), mean_observed=("y", "mean")
    ).reset_index()
    out["abs_gap"] = (out["mean_observed"] - out["mean_predicted"]).abs()
    return out


def expected_calibration_error(y_true: np.ndarray, p_hat: np.ndarray, n_bins: int = 10) -> float:
    tbl = reliability_table(y_true, p_hat, n_bins=n_bins)
    n_total = tbl["n"].sum()
    return float((tbl["n"] / n_total * tbl["abs_gap"]).sum())


def compute_all_metrics(y_true: np.ndarray, p_hat: np.ndarray, n_bins: int = 10) -> Dict:
    y_true = np.asarray(y_true)
    p_hat = _clip(np.asarray(p_hat))
    out: Dict = {
        "n": int(len(y_true)),
        "log_loss": float(log_loss(y_true, p_hat, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, p_hat)),
        "mean_predicted": float(p_hat.mean()),
        "mean_observed": float(y_true.mean()),
    }
    out.update(calibration_intercept_slope(y_true, p_hat))
    out["ece"] = expected_calibration_error(y_true, p_hat, n_bins=n_bins)
    if y_true.min() != y_true.max():
        out["roc_auc"] = float(roc_auc_score(y_true, p_hat))
        out["pr_auc"] = float(average_precision_score(y_true, p_hat))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out


def metrics_by_group(y_true: pd.Series, p_hat: pd.Series, group: pd.Series) -> pd.DataFrame:
    """Log loss / Brier / mean predicted vs observed, computed within each
    level of `group` -- used for the by-game and residual-diagnostic
    breakdowns.
    """
    df = pd.DataFrame({"y": y_true.to_numpy(), "p": np.asarray(p_hat), "g": group.to_numpy()})
    rows = []
    for g, sub in df.groupby("g"):
        if sub["y"].nunique() < 2:
            ll = np.nan
        else:
            ll = log_loss(sub["y"], _clip(sub["p"].to_numpy()), labels=[0, 1])
        rows.append({
            "group": g, "n": len(sub),
            "mean_observed": sub["y"].mean(), "mean_predicted": sub["p"].mean(),
            "residual_mean": (sub["y"] - sub["p"]).mean(),
            "log_loss": ll, "brier": brier_score_loss(sub["y"], _clip(sub["p"].to_numpy())),
        })
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)

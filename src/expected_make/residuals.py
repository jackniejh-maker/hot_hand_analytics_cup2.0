"""
Residual diagnostics.

r_i = Y_i - p_hat_i, examined for systematic patterns by game, player,
shot type, zone, distance bucket, contest level, shot-clock bucket,
quarter, and transition status. These are DIAGNOSTIC only at this stage
-- not yet the hotness measure itself (that is explicitly deferred to the
next stage.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .metrics import metrics_by_group


def compute_residuals(y_true: pd.Series, p_hat: pd.Series) -> pd.Series:
    return y_true.astype(float) - pd.Series(p_hat, index=y_true.index).astype(float)


def _bucket_distance(distance: pd.Series) -> pd.Series:
    return pd.cut(distance, bins=[-0.01, 5, 10, 15, 22, 100],
                   labels=["0-5ft", "5-10ft", "10-15ft", "15-22ft", "22ft+"])


def _bucket_shotclock(sc: pd.Series) -> pd.Series:
    return pd.cut(sc, bins=[-0.01, 4, 8, 14, 24],
                   labels=["0-4s", "4-8s", "8-14s", "14-24s"])


def residual_diagnostics(df: pd.DataFrame, p_hat: pd.Series, y_col: str = "Y_raw") -> Dict[str, pd.DataFrame]:
    """Returns a dict of small tables, one per grouping dimension, each
    with n / mean_observed / mean_predicted / residual_mean / log_loss /
    brier -- so systematic misspecification jumps out as a nonzero
    residual_mean in some subgroup rather than requiring a single p-value.
    """
    y = df[y_col]
    out: Dict[str, pd.DataFrame] = {}
    out["by_game"] = metrics_by_group(y, p_hat, df["gameId"])
    out["by_player"] = metrics_by_group(y, p_hat, df["canonical_player_id"])
    out["by_shotType"] = metrics_by_group(y, p_hat, df["shotType"].fillna("unknown"))
    out["by_zone"] = metrics_by_group(y, p_hat, df["region"].fillna("unknown"))
    out["by_distance_bucket"] = metrics_by_group(y, p_hat, _bucket_distance(df["distance"]).astype(str))
    out["by_contestLevel"] = metrics_by_group(y, p_hat, df["contestLevel"].fillna("unknown"))
    out["by_shotclock_bucket"] = metrics_by_group(y, p_hat, _bucket_shotclock(df["shotClock"]).astype(str))
    out["by_period"] = metrics_by_group(y, p_hat, df["period"])
    out["by_transition"] = metrics_by_group(y, p_hat, df["chance_transition"])
    return out


def flag_systematic_misspecification(diag: Dict[str, pd.DataFrame], min_n: int = 10,
                                       residual_threshold: float = 0.15) -> pd.DataFrame:
    """Surface any subgroup (with at least `min_n` shots) whose mean
    residual exceeds `residual_threshold` in absolute value -- a quick
    triage list, not a formal test (the sample is far too small per
    subgroup for that to mean much yet; see caveats in the report).
    """
    rows = []
    for dim, tbl in diag.items():
        flagged = tbl[(tbl["n"] >= min_n) & (tbl["residual_mean"].abs() >= residual_threshold)]
        for _, r in flagged.iterrows():
            rows.append({"dimension": dim, "group": r["group"], "n": r["n"],
                         "residual_mean": r["residual_mean"]})
    return pd.DataFrame(rows)

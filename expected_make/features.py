"""
Feature engineering for the expected-make stage difficulty models.

Two staged feature sets, per :
  * B0 -- the interpretable baseline: distance, three, shotType,
          catchAndShoot, dribblesBefore, contestLevel, closestDefDist,
          shotClock, transition, period, score-margin bucket.
  * B1 -- B0 + structured preceding-action context.
  * B2 (matchup/defender quality) is explicitly NOT built at this stage --
    see NOTES.md / the modeling-readiness report for why (sample size and
    the matchups join's 25.5% unmatched/ambiguous rate, documented in
    The ingest stage's VALIDATION_REPORT.md).

Every function here takes the ingest stage table (with targets/margin already
attached via expected_make.data) and returns (X, feature_names, encoders) --
never mutates the input in place, and never reaches for a column in
data.FORBIDDEN_AS_PREDICTOR.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .data import FORBIDDEN_AS_PREDICTOR, score_margin_bucket


def _assert_no_forbidden_columns(cols: List[str]) -> None:
    hits = [c for c in cols if c in FORBIDDEN_AS_PREDICTOR]
    if hits:
        raise ValueError(f"Refusing to build a feature matrix containing forbidden (leakage) columns: {hits}")


def _coarse_zone(region: pd.Series) -> pd.Series:
    """Collapse the 14-value `region` vocabulary into a small number of
    buckets so a 141-shot logistic model isn't asked to estimate 13 dummy
    coefficients. Mirrors the aggregate tables' coarser zone grouping
    (see aggregates_columns.md) rather than inventing a new one.
    """
    mapping = {
        "ra": "rim", "key": "paint_non_ra",
        "left corner two": "midrange", "right corner two": "midrange",
        "left wing two": "midrange", "right wing two": "midrange", "middle two": "midrange",
        "left corner three": "corner_three", "right corner three": "corner_three",
        "left wing three": "above_break_three", "right wing three": "above_break_three",
        "middle three": "above_break_three",
        "backcourt": "other", "far": "other",
    }
    return region.map(mapping).fillna("other")


def _dribbles_bucket(x: pd.Series) -> pd.Series:
    return pd.cut(x.fillna(-1), bins=[-2, -0.5, 0.5, 2.5, np.inf],
                   labels=["missing", "0", "1-2", "3plus"])


def _categorical_with_explicit_missing(s: pd.Series) -> pd.Series:
    """`pd.get_dummies` silently encodes a NaN row as all-zeros, which is
    indistinguishable from a real observation of the dropped reference
    category -- exactly the kind of "missing value converted into a
    misleading default" the plan says never to do. Give missingness its
    own explicit dummy level instead.
    """
    s = s.astype("category")
    if s.isna().any():
        if "missing" not in s.cat.categories:
            s = s.cat.add_categories(["missing"])
        s = s.fillna("missing")
    return s


def _bool_object_to_float(s: pd.Series) -> pd.Series:
    """Several object-dtype boolean-ish ingest stage columns (e.g. catchAndShoot)
    can hold Python True/False/None straight from the source JSON. A plain
    `.astype(float)` throws on None; this maps True/False to 1.0/0.0 and
    leaves genuine missingness as NaN (never fabricated as 0).
    """
    return s.map({True: 1.0, False: 0.0}).astype(float)


def build_baseline_features(df: pd.DataFrame, standardize: bool = True
                             ) -> Tuple[pd.DataFrame, List[str], Dict]:
    """Model B0: the interpretable baseline logistic feature set.

    Continuous predictors get BOTH a linear and a quadratic term (a simple,
    transparent way to let distance / defender distance / shot clock bend,
    per the analysis plan's instruction to at least investigate nonlinearity,
    without resorting to a spline basis that would cost degrees of freedom
    this sample (141 shots on 1 game) cannot afford). `standardize=True`
    z-scores continuous features before squaring, so the linear and
    quadratic terms aren't wildly different in scale (helps the solver and
    coefficient interpretability).
    """
    d = df.copy()

    cont_cols = ["distance", "closestDefDist", "shotClock"]
    encoders: Dict = {"continuous_scalers": {}, "categories": {}}
    feat = pd.DataFrame(index=d.index)

    for col in cont_cols:
        x = d[col].astype(float)
        if standardize:
            scaler = StandardScaler()
            x_arr = x.to_numpy()
            mask = ~np.isnan(x_arr)
            x_scaled = np.full_like(x_arr, np.nan, dtype=float)
            if mask.sum() > 1:
                scaler.fit(x_arr[mask].reshape(-1, 1))
                x_scaled[mask] = scaler.transform(x_arr[mask].reshape(-1, 1)).ravel()
            encoders["continuous_scalers"][col] = scaler
            x = pd.Series(x_scaled, index=d.index)
        feat[f"{col}_lin"] = x
        feat[f"{col}_sq"] = x ** 2

    feat["dribbles_bucket"] = _dribbles_bucket(d["dribblesBefore"])
    feat["three"] = d["three"].astype(float)
    feat["catchAndShoot"] = _categorical_with_explicit_missing(
        _bool_object_to_float(d["catchAndShoot"]).map({1.0: "yes", 0.0: "no"})
    )
    feat["contestLevel"] = _categorical_with_explicit_missing(d["contestLevel"])
    feat["shotType"] = _categorical_with_explicit_missing(d["shotType"])
    feat["transition"] = d["chance_transition"].astype(float)
    feat["period"] = _categorical_with_explicit_missing(np.minimum(d["period"], 4))  # OT (5+) folded into "4+"
    margin_bucket = score_margin_bucket(d["score_margin_for_shooter"])
    feat["score_margin_bucket"] = _categorical_with_explicit_missing(margin_bucket)

    cat_cols = ["dribbles_bucket", "contestLevel", "shotType", "period", "score_margin_bucket", "catchAndShoot"]
    feat = pd.get_dummies(feat, columns=cat_cols, drop_first=True, dummy_na=False)

    feature_names = list(feat.columns)
    _assert_no_forbidden_columns(feature_names)
    encoders["feature_names"] = feature_names
    return feat, feature_names, encoders


def build_extended_features(df: pd.DataFrame, standardize: bool = True) -> Tuple[pd.DataFrame, List[str], Dict]:
    """Model B1: B0 + structured preceding-action / court-location context.

    Adds: coarse shot zone (full region, coarsened), createdFromPaint,
    the chance's startType, and the touch's primary preceding-action
    category (`primary_action_source`, from ingest.actions -- "none" when
    the shot's touch had no preceding pick/handoff/drive/etc. event).
    Matchup/defender-quality features (B2) are deliberately NOT added here
    -- see module docstring.
    """
    base_feat, base_names, encoders = build_baseline_features(df, standardize=standardize)
    d = df.copy()

    feat = base_feat.copy()
    feat["zone"] = _coarse_zone(d["region"]).astype("category")
    feat["createdFromPaint"] = _bool_object_to_float(d["createdFromPaint"]) if d["createdFromPaint"].dtype == object \
        else d["createdFromPaint"].astype(float)
    feat["primary_action"] = d["primary_action_source"].fillna("none").astype("category")

    feat = pd.get_dummies(feat, columns=["zone", "primary_action"], drop_first=True, dummy_na=False)

    feature_names = list(feat.columns)
    _assert_no_forbidden_columns(feature_names)
    encoders["feature_names"] = feature_names
    return feat, feature_names, encoders

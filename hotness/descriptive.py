"""
Hotness stage, Part 3 -- descriptive analysis.

Explicitly NOT inferential: every table here is a descriptive summary with
a plain-vanilla confidence interval (Wilson for proportions, normal
approximation for means), meant to establish whether there's enough
structure to justify the later permutation test -- not to make a causal or
even a confidently-inferential claim. A `MIN_CELL_N` rule flags (never
silently hides) small cells.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

MIN_CELL_N = 20
Z = 1.959963984540054  # 95%


def wilson_ci(successes: float, n: float, z: float = Z):
    if n == 0 or pd.isna(n):
        return (np.nan, np.nan)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (center - half, center + half)


def mean_ci(values: pd.Series, z: float = Z):
    v = values.dropna()
    n = len(v)
    if n == 0:
        return (np.nan, np.nan, np.nan, np.nan, 0)
    m = v.mean()
    se = v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return (m, m - z * se if pd.notna(se) else np.nan, m + z * se if pd.notna(se) else np.nan, se, n)


# ---------------------------------------------------------------------------
#overall baseline
# ---------------------------------------------------------------------------

def overall_baseline(d: pd.DataFrame) -> Dict:
    n = len(d)
    return {
        "total_shots": n,
        "makes": int(d["Y_raw"].sum()),
        "misses": int((1 - d["Y_raw"]).sum()),
        "fg_pct": round(float(d["Y_raw"].mean()), 4),
        "mean_p_hat": round(float(d["p_primary"].mean()), 4),
        "total_observed_minus_expected": round(float(d["residual_primary"].sum()), 2),
        "n_valid_ability_prior": int(d["player_prior_fg_pct"].notna().sum()) if "player_prior_fg_pct" in d else None,
        "n_valid_prev_shot": int(d["prev_shot_make"].notna().sum()),
        "n_valid_prior3": int((d["prior3_attempts"] > 0).sum()),
        "n_valid_prior5": int((d["prior5_attempts"] > 0).sum()),
        "n_missing_p_hat": int(d["p_primary"].isna().sum()),
    }


# ---------------------------------------------------------------------------
#previous make vs. previous miss
# ---------------------------------------------------------------------------

def prev_make_vs_miss(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, sub in [("prev_make", d[d["prev_shot_make"] == 1]), ("prev_miss", d[d["prev_shot_make"] == 0])]:
        n = len(sub)
        makes = sub["Y_raw"].sum()
        lo, hi = wilson_ci(makes, n)
        r_mean, r_lo, r_hi, r_se, r_n = mean_ci(sub["residual_primary"])
        rows.append({"group": label, "n": n, "makes": int(makes), "fg_pct": makes / n if n else np.nan,
                     "fg_pct_ci_lo": lo, "fg_pct_ci_hi": hi,
                     "mean_residual": r_mean, "residual_ci_lo": r_lo, "residual_ci_hi": r_hi,
                     "flag_low_n": n < MIN_CELL_N})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Sections 23-24 / 26: streak analysis, raw and adjusted, make and miss
# ---------------------------------------------------------------------------

def streak_bucket_table(d: pd.DataFrame, bucket_col: str) -> pd.DataFrame:
    rows = []
    order = ["0", "1", "2", "3", "4+"]
    for b in order:
        sub = d[d[bucket_col] == b]
        n = len(sub)
        makes = sub["Y_raw"].sum()
        lo, hi = wilson_ci(makes, n)
        r_mean, r_lo, r_hi, r_se, r_n = mean_ci(sub["residual_primary"])
        rows.append({
            "bucket": b, "n": n, "raw_fg_pct": makes / n if n else np.nan,
            "raw_fg_pct_ci_lo": lo, "raw_fg_pct_ci_hi": hi,
            "mean_p_hat": sub["p_primary"].mean() if n else np.nan,
            "mean_residual": r_mean, "residual_ci_lo": r_lo, "residual_ci_hi": r_hi,
            "flag_low_n": n < MIN_CELL_N,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
#ability-stratified previous-shot effect
# ---------------------------------------------------------------------------

def ability_stratified_prev_shot_effect(d: pd.DataFrame, n_groups: int = 3) -> pd.DataFrame:
    dd = d.dropna(subset=["player_prior_fg_pct", "prev_shot_make"]).copy()
    if dd.empty:
        return pd.DataFrame()
    labels = ["low", "mid", "high"][:n_groups]
    dd["ability_group"] = pd.qcut(dd["player_prior_fg_pct"], q=n_groups, labels=labels, duplicates="drop")
    rows = []
    for grp, sub in dd.groupby("ability_group", observed=True):
        for prev_label, prev_val in [("prev_make", 1), ("prev_miss", 0)]:
            s2 = sub[sub["prev_shot_make"] == prev_val]
            n = len(s2)
            makes = s2["Y_raw"].sum()
            r_mean, *_ = mean_ci(s2["residual_primary"])
            rows.append({"ability_group": grp, "prev_result": prev_label, "n": n,
                         "raw_fg_pct": makes / n if n else np.nan, "mean_residual": r_mean,
                         "flag_low_n": n < MIN_CELL_N})
    out = pd.DataFrame(rows)
    # convenience: diff (prev_make - prev_miss) per ability group
    piv_raw = out.pivot(index="ability_group", columns="prev_result", values="raw_fg_pct")
    piv_res = out.pivot(index="ability_group", columns="prev_result", values="mean_residual")
    out.attrs["raw_fg_pct_diff_by_group"] = (piv_raw["prev_make"] - piv_raw["prev_miss"]).to_dict()
    out.attrs["mean_residual_diff_by_group"] = (piv_res["prev_make"] - piv_res["prev_miss"]).to_dict()
    return out


# ---------------------------------------------------------------------------
#shot-selection diagnostics after streaks
# ---------------------------------------------------------------------------

def shot_selection_by_streak(d: pd.DataFrame) -> pd.DataFrame:
    groups = {
        "streak_0": d["prior_make_streak"] == 0,
        "streak_1plus": d["prior_make_streak"] >= 1,
        "streak_2plus": d["prior_make_streak"] >= 2,
        "streak_3plus": d["prior_make_streak"] >= 3,
    }
    rows = []
    for label, mask in groups.items():
        sub = d[mask.fillna(False)]
        n = len(sub)
        rows.append({
            "group": label, "n": n,
            "mean_p_hat": sub["p_primary"].mean(),
            "mean_distance": sub["distance"].mean(),
            "three_rate": sub["three"].mean(),
            "catch_and_shoot_rate": sub["catchAndShoot"].map({True: 1.0, False: 0.0}).mean(),
            "pct_contest_open": (sub["contestLevel"] == "open").mean(),
            "pct_contest_plus_or_blocked": sub["contestLevel"].isin(["plus", "blocked"]).mean(),
            "flag_low_n": n < MIN_CELL_N,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
#catch-and-shoot directionality
# ---------------------------------------------------------------------------

def _as_bool(series: pd.Series) -> pd.Series:
    """Normalize real CSV/object booleans and common serialized boolean values."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    text = series.astype("string").str.strip().str.lower()
    return text.isin(["true", "1", "yes", "y"])


def _proportion_row(label: str, values: pd.Series) -> Dict:
    values = values.dropna()
    n = int(len(values))
    rate = float(values.mean()) if n else np.nan
    lo, hi = wilson_ci(int(values.sum()), n)
    return {
        "n": n,
        "rate": rate,
        "ci_lo": lo,
        "ci_hi": hi,
    }


def catch_shoot_directional_analysis(d: pd.DataFrame) -> pd.DataFrame:
    """Separate the two possible catch-and-shoot claims.

    1. Streak direction: do prior make streaks predict current C&S selection?
    2. Shot-type-direction: do C&S shots tend to follow C&S shots?
    3. Outcome direction: is serial dependence stronger within C&S shots?

    All prior-shot fields are derived from strictly earlier shots in the same
    player-game. This function is descriptive; it makes no causal claim.
    """
    dd = d.copy()
    dd["_is_cs"] = _as_bool(dd["catchAndShoot"])

    rows: List[Dict] = []

    # Direction A: entering make streak -> current C&S selection.
    for label, mask in [
        ("make_streak_0", dd["prior_make_streak"].eq(0)),
        ("make_streak_1", dd["prior_make_streak"].eq(1)),
        ("make_streak_2plus", dd["prior_make_streak"].ge(2)),
    ]:
        sub = dd[mask.fillna(False)]
        row = {"analysis": "make_streak_to_current_catch_shoot",
               "group": label, "count": len(sub)}
        row.update(_proportion_row(label, sub["_is_cs"]))
        rows.append(row)

    # Direction B: previous C&S -> current C&S transition.
    prev = dd[[ "shotId", "_is_cs"]].rename(
        columns={"shotId": "prev_shot_id", "_is_cs": "prev_is_cs"}
    )
    trans = dd[dd["prev_shot_id"].notna()].merge(
        prev, on="prev_shot_id", how="left", validate="many_to_one"
    )
    for label, mask in [
        ("previous_not_catch_shoot", trans["prev_is_cs"].eq(False)),
        ("previous_catch_shoot", trans["prev_is_cs"].eq(True)),
    ]:
        sub = trans[mask]
        row = {"analysis": "previous_catch_shoot_to_current_catch_shoot",
               "group": label, "count": len(sub)}
        row.update(_proportion_row(label, sub["_is_cs"]))
        rows.append(row)

    # Direction C: serial outcome dependence within current C&S/non-C&S shots.
    pair = dd[dd["prev_shot_make"].notna()]
    for cs_label, cs_mask in [
        ("current_catch_shoot", pair["_is_cs"].eq(True)),
        ("current_not_catch_shoot", pair["_is_cs"].eq(False)),
    ]:
        sub = pair[cs_mask]
        for prev_label, prev_mask in [
            ("after_miss", sub["prev_shot_make"].eq(0)),
            ("after_make", sub["prev_shot_make"].eq(1)),
        ]:
            group = sub[prev_mask]
            row = {"analysis": "previous_make_to_current_outcome",
                   "group": f"{cs_label}_{prev_label}", "count": len(group)}
            row.update(_proportion_row(f"{cs_label}_{prev_label}", group["Y_raw"]))
            rows.append(row)

    # Direction D: incoming C&S streak -> current outcome.
    chrono = dd.sort_values(["gameId", "canonical_player_id", "startFrame"], kind="mergesort")
    prior_cs_streak: List[float] = []
    for _, group in chrono.groupby(["gameId", "canonical_player_id"], sort=False):
        run = 0
        for is_cs in group["_is_cs"].tolist():
            prior_cs_streak.append(float(run))
            run = run + 1 if bool(is_cs) else 0
    chrono["_prior_cs_streak"] = prior_cs_streak
    for label, mask in [
        ("catch_shoot_streak_0", chrono["_prior_cs_streak"].eq(0)),
        ("catch_shoot_streak_1", chrono["_prior_cs_streak"].eq(1)),
        ("catch_shoot_streak_2plus", chrono["_prior_cs_streak"].ge(2)),
    ]:
        sub = chrono[mask]
        row = {"analysis": "incoming_catch_shoot_streak_to_outcome",
               "group": label, "count": len(sub)}
        row.update(_proportion_row(label, sub["Y_raw"]))
        rows.append(row)

    # Direction E: previous C&S -> current outcome, independent of current type.
    for label, mask in [
        ("previous_not_catch_shoot", trans["prev_is_cs"].eq(False)),
        ("previous_catch_shoot", trans["prev_is_cs"].eq(True)),
    ]:
        sub = trans[mask]
        row = {"analysis": "previous_catch_shoot_to_current_outcome",
               "group": label, "count": len(sub)}
        row.update(_proportion_row(label, sub["Y_raw"]))
        rows.append(row)

    out = pd.DataFrame(rows)
    out["count"] = out["count"].astype(int)
    out["low_n"] = out["count"] < MIN_CELL_N
    return out


# ---------------------------------------------------------------------------
#defensive-response diagnostics after streaks
# ---------------------------------------------------------------------------

def defensive_response_by_streak(d: pd.DataFrame) -> pd.DataFrame:
    groups = {
        "streak_0": d["prior_make_streak"] == 0,
        "streak_1plus": d["prior_make_streak"] >= 1,
        "streak_2plus": d["prior_make_streak"] >= 2,
        "streak_3plus": d["prior_make_streak"] >= 3,
    }
    rows = []
    for label, mask in groups.items():
        sub = d[mask.fillna(False)]
        n = len(sub)
        rows.append({
            "group": label, "n": n,
            "mean_closestDefDist": sub["closestDefDist"].mean(),
            "pct_contested": sub["contested"].map({True: 1.0, False: 0.0}).mean(),
            "pct_contest_blocked": (sub["contestLevel"] == "blocked").mean(),
            "flag_low_n": n < MIN_CELL_N,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
#contestLevel == blocked report
# ---------------------------------------------------------------------------

def blocked_shots_report(d: pd.DataFrame) -> Dict:
    sub = d[d["contestLevel"] == "blocked"]
    n = len(sub)
    return {
        "n": n,
        "raw_make_rate": float(sub["Y_raw"].mean()) if n else None,
        "mean_p_hat": float(sub["p_primary"].mean()) if n else None,
        "mean_residual": float(sub["residual_primary"].mean()) if n else None,
    }

"""Separate descriptive analysis of defender distance vs. prior game FG%."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .descriptive import mean_ci

PLAYER_GAME_KEYS = ["gameId", "canonical_player_id"]


def build_defender_distance_analysis(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Relate current-shot nearest-defender distance to prior player-game FG%.

    The prior FG% uses only the same player's earlier shots in the same game.
    The current shot is never included. Returns the eligible shot-level data,
    summaries by prior-FG% band and previous-shot result, and overall
    descriptive correlations.
    """
    required = {
        "gameId", "canonical_player_id", "startFrame", "shotId", "Y_raw",
        "closestDefDist", "prev_shot_make",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Defender-distance analysis is missing columns: {missing}")

    ordered = df.sort_values(
        PLAYER_GAME_KEYS + ["startFrame"], kind="mergesort"
    ).copy()
    grouped = ordered.groupby(PLAYER_GAME_KEYS, sort=False)
    ordered["prior_game_attempts"] = grouped.cumcount()
    ordered["prior_game_makes"] = grouped["Y_raw"].transform(
        lambda outcomes: outcomes.shift(1).fillna(0).cumsum()
    )
    ordered["prior_game_fg_pct"] = (
        ordered["prior_game_makes"]
        .div(ordered["prior_game_attempts"].replace(0, np.nan))
    )

    shots = ordered.loc[
        (ordered["prior_game_attempts"] > 0) & ordered["closestDefDist"].notna()
    ].copy()
    shots["prior_fg_pct_band"] = pd.cut(
        shots["prior_game_fg_pct"],
        bins=[0, 0.25, 0.5, 0.75, 1.0],
        labels=["0-25%", "25-50%", "50-75%", "75-100%"],
        include_lowest=True,
        right=True,
    )

    rows = []
    for band, subset in shots.groupby("prior_fg_pct_band", observed=True):
        mean, lo, hi, _, n = mean_ci(subset["closestDefDist"])
        rows.append({
            "analysis": "prior_game_fg_pct_band",
            "group": str(band),
            "n": n,
            "mean_prior_game_fg_pct": float(subset["prior_game_fg_pct"].mean()),
            "mean_closest_defender_distance": mean,
            "distance_ci_lo": lo,
            "distance_ci_hi": hi,
        })

    for label, value in [("previous_miss", 0), ("previous_make", 1)]:
        subset = shots[shots["prev_shot_make"] == value]
        mean, lo, hi, _, n = mean_ci(subset["closestDefDist"])
        rows.append({
            "analysis": "previous_shot_result",
            "group": label,
            "n": n,
            "mean_prior_game_fg_pct": float(subset["prior_game_fg_pct"].mean()) if n else np.nan,
            "mean_closest_defender_distance": mean,
            "distance_ci_lo": lo,
            "distance_ci_hi": hi,
        })

    summary = pd.DataFrame(rows)
    stats = {
        "n_input_shots": int(len(df)),
        "n_shots_with_prior_shot_and_defender_distance": int(len(shots)),
        "n_excluded_first_shots": int((ordered["prior_game_attempts"] == 0).sum()),
        "n_missing_defender_distance": int(ordered["closestDefDist"].isna().sum()),
        "pearson_r_prior_fg_pct_vs_defender_distance": (
            float(shots["prior_game_fg_pct"].corr(shots["closestDefDist"], method="pearson"))
            if len(shots) > 1 else None
        ),
        "spearman_r_prior_fg_pct_vs_defender_distance": (
            float(shots["prior_game_fg_pct"].corr(shots["closestDefDist"], method="spearman"))
            if len(shots) > 1 else None
        ),
        "interpretation": "Descriptive association only; not a causal estimate.",
    }
    return shots, summary, stats


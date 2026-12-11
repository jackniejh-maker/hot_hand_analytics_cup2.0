"""
Hotness stage -- coverage/validation report for the hotness dataset (companion to
the mechanical leakage PROOFS in tests/test_hotness.py, which are the real
guarantee; this module just summarizes how much data each variable has).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def hotness_coverage_report(d: pd.DataFrame) -> Dict:
    n = len(d)
    first_shot_mask = d["player_game_shot_index"] == 1
    report = {
        "n_shots": n,
        "n_player_games": int(d.groupby(["gameId", "canonical_player_id"]).ngroups),
        "n_first_shots_of_player_game": int(first_shot_mask.sum()),
        "pct_valid_prev_shot_info": round(100 * (~first_shot_mask).mean(), 1),
        "pct_valid_prior3": round(100 * (d["prior3_attempts"] > 0).mean(), 1),
        "pct_valid_prior5": round(100 * (d["prior5_attempts"] > 0).mean(), 1),
        "pct_valid_prior7": round(100 * (d["prior7_attempts"] > 0).mean(), 1),
        "pct_valid_ewma": round(100 * d["hot_ewma_resid"].notna().mean(), 1),
        "pct_valid_time300s": round(100 * (d["time300s_attempts"] > 0).mean(), 1),
        "first_shots_have_null_prev_info": bool(
            d.loc[first_shot_mask, ["prev_shot_make", "prior_make_streak", "prior_miss_streak"]].isna().all().all()
        ),
        "prior_make_streak_bucket_counts": d["prior_make_streak_bucket"].value_counts(dropna=False).to_dict(),
        "prior_miss_streak_bucket_counts": d["prior_miss_streak_bucket"].value_counts(dropna=False).to_dict(),
        "quarter_third_counts": d["quarter_third"].value_counts(dropna=False).to_dict(),
        "possible_rest_share": round(100 * d["possible_rest_since_prev_shot"].mean(skipna=True), 1),
    }
    return report

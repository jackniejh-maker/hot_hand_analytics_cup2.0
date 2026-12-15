"""
Hotness stage -- load the frozen expected-make stage output and re-attach the ingest stage shot
context needed for hotness construction and descriptive analysis
(region, contestLevel, closestDefDist, period/game-clock, chance context,
...). The frozen expected-make stage file itself intentionally carries only the
modeling-relevant columns (expected-make stage); the hotness stage
needs more context than that for shot-selection / defensive diagnostics
 and quarter position, so it is re-joined
here, once, with an explicit integrity check -- never by silently
recomputing anything expected-make stage already froze.
"""
from __future__ import annotations

import os
from typing import Optional

import pandas as pd
from ingest.config import find_file

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INGEST_CANDIDATE_DIRS = [os.path.join(PROJECT_ROOT, "output", "ingest")]
EXPECTED_MAKE_CANDIDATE_DIRS = [os.path.join(PROJECT_ROOT, "output/expected_make")]


def load_frozen_and_context(ingest_path: Optional[str] = None, expected_make_path: Optional[str] = None) -> pd.DataFrame:
    """Returns one row per shot: every ingest stage context column, plus the
    frozen expected-make stage columns (p_intercept, p_shotquality_*, p_logit_b0,
    p_gbm_b0/b1, p_primary, residual_primary, primary_model_spec,
    stage3_status), joined on (gameId, shotId) with a strict 1:1 check.
    """
    s1_path = find_file(INGEST_CANDIDATE_DIRS, "stage1_shots.pkl", ingest_path)
    s3_path = find_file(EXPECTED_MAKE_CANDIDATE_DIRS, "stage3_expected_make_dataset.pkl", expected_make_path)

    s1 = pd.read_pickle(s1_path)
    s3 = pd.read_pickle(s3_path)

    expected_make_status = s3["stage3_status"].unique().tolist()

    keep_from_s3 = ["gameId", "shotId", "p_intercept", "p_shotquality_raw", "p_shotquality_platt",
                     "p_shotquality_isotonic", "p_logit_b0", "p_gbm_b0", "p_gbm_b1",
                     "p_primary", "residual_primary", "model_version", "primary_model_spec", "cv_scheme"]
    s3_sub = s3[keep_from_s3]

    n_s1, n_s3 = len(s1), len(s3_sub)
    merged = s1.merge(s3_sub, on=["gameId", "shotId"], how="inner", validate="one_to_one")

    if len(merged) != n_s1 or len(merged) != n_s3:
        raise ValueError(
            f"Ingest/expected-make merge did not produce a clean 1:1 match: "
            f"stage1 rows={n_s1}, stage3 rows={n_s3}, merged rows={len(merged)}. "
            "Refusing to proceed with a silently partial join."
        )

    merged["Y_raw"] = merged["outcome"].astype(int)
    merged.attrs["stage3_status"] = expected_make_status
    return merged.reset_index(drop=True)


def modeling_readiness_check(df: pd.DataFrame) -> dict:
    """Input checks, re-verified here rather than
    assumed just because the ingest and expected-make stages reported success previously.
    """
    out = {
        "n_rows": len(df),
        "shot_uid_unique": bool(df["shot_uid"].is_unique),
        "n_games": int(df["gameId"].nunique()),
        "missing_gameId": int(df["gameId"].isna().sum()),
        "missing_canonical_player_id": int(df["canonical_player_id"].isna().sum()),
        "missing_startFrame": int(df["startFrame"].isna().sum()),
        "outcome_dtype": str(df["outcome"].dtype),
        "n_missing_p_primary": int(df["p_primary"].isna().sum()),
        "primary_model_spec": df["primary_model_spec"].unique().tolist(),
        "stage3_status": df.attrs.get("stage3_status"),
        "games": sorted(df["gameId"].unique().tolist()),
    }
    return out

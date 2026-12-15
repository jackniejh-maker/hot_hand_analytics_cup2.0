"""
Expected-make stage -- data loading, target definition, and modeling-readiness checks.

This module NEVER assumes the ingest stage schema from the research plan is
exactly what got built -- it inspects the actual `stage1_shots` table
(loaded from the .pkl ingest stage produced) and reports what it finds.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ingest import opendata

# Ingest stage outputs are generated within this project; callers may still pass
# an explicit file path when using a non-default output directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANDIDATE_INGEST_DIRS = [os.path.join(PROJECT_ROOT, "output", "ingest")]


def find_ingest_table(explicit_path: Optional[str] = None) -> str:
    if explicit_path:
        if not os.path.isfile(explicit_path):
            raise FileNotFoundError(f"Ingest stage table not found at explicit path: {explicit_path}")
        return explicit_path
    for d in CANDIDATE_INGEST_DIRS:
        candidate = os.path.join(d, "stage1_shots.pkl")
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not find stage1_shots.pkl in any of: " + ", ".join(CANDIDATE_INGEST_DIRS) +
        ". Pass an explicit path, or re-run the ingest stage pipeline first."
    )


def load_ingest_table(explicit_path: Optional[str] = None) -> pd.DataFrame:
    path = find_ingest_table(explicit_path)
    df = pd.read_pickle(path)
    return df


# ---------------------------------------------------------------------------
# Home/away and score-margin (not present on the ingest stage table as delivered --
# chance_homeStartScore/awayStartScore are there, but not which side the
# SHOOTER's team is on. Reconstructed here from game_data.json's team ids,
# never fabricated.)
# ---------------------------------------------------------------------------

def _find_game_data_dirs() -> List[str]:
    from ingest.config import CANDIDATE_RAW_DIRS
    return CANDIDATE_RAW_DIRS


def attach_score_margin(df: pd.DataFrame) -> pd.DataFrame:
    """Adds `off_team_is_home` and `score_margin_for_shooter` (shooter's
    team score minus opponent score, at the START of the chance -- i.e.
    strictly pre-shot game state, safe to use as a feature).

    Requires {gameId}_game_data.json for every game in df to determine
    which team is home. If a game's game_data.json cannot be found, the
    margin is left null for that game's rows (reported, not guessed).
    """
    df = df.copy()
    home_team_by_game: Dict[int, int] = {}
    for gid in df["gameId"].unique():
        found = None
        for d in _find_game_data_dirs():
            # Per-game files live in matches/<gameId>/; also accept a flat layout.
            for p in (os.path.join(d, str(gid), f"{gid}_game_data.json"),
                      os.path.join(d, f"{gid}_game_data.json")):
                if opendata.isfile(p):
                    break
            else:
                continue
            gd = opendata.read_json(p)
            found = gd["homeTeam"]["teamId"]
            break
        home_team_by_game[gid] = found  # may be None

    df["_home_team_id"] = df["gameId"].map(home_team_by_game)
    df["off_team_is_home"] = np.where(
        df["_home_team_id"].isna(), np.nan,
        (df["offTeamId"] == df["_home_team_id"]).astype(float)
    )
    home_margin = df["chance_homeStartScore"] - df["chance_awayStartScore"]
    away_margin = -home_margin
    df["score_margin_for_shooter"] = np.where(
        df["off_team_is_home"] == 1, home_margin,
        np.where(df["off_team_is_home"] == 0, away_margin, np.nan)
    )
    df = df.drop(columns=["_home_team_id"])
    return df


def score_margin_bucket(margin: pd.Series) -> pd.Series:
    """Bucket score margin (shooter's team perspective) into interpretable
    bins for the baseline logistic model, per the analysis plan's "score-margin
    bucket" suggestion.
    """
    bins = [-np.inf, -10, -1, 0, 10, np.inf]
    labels = ["down_10plus", "down_1to9", "tied", "up_1to9", "up_10plus"]
    return pd.cut(margin, bins=bins, labels=labels, right=True, include_lowest=True)


# ---------------------------------------------------------------------------
# Target definition
# ---------------------------------------------------------------------------

def define_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Adds:
      * Y_raw       = shots.outcome (make/miss), on ALL shot rows, including
                       fouled-and-missed events -- this is the PRIMARY target,
                       matching the ingest stage "raw" shot-attempt convention.
      * Y_fiba_mask = boolean mask selecting the FIBA/box-score-convention
                       subset (is_fiba_fga == True), for the robustness
                       re-fit the plan asks expected-make stage to retain the ability to
                       produce. This is a MASK, not a second target column --
                       Y_raw is identical on the kept rows.
    Neither definition is silently substituted for the other; both are
    always available from this one call.
    """
    df = df.copy()
    df["Y_raw"] = df["outcome"].astype(int)
    df["Y_fiba_mask"] = df["is_fiba_fga"].astype(bool)
    return df


# ---------------------------------------------------------------------------
# Modeling-readiness report (expected-make stage)
# ---------------------------------------------------------------------------

# Candidate predictors from the analysis plan, mapped to the ACTUAL ingest stage
# column that carries them (verified against DATA_DICTIONARY.md, not assumed).
CANDIDATE_PREDICTORS = {
    "distance": "distance",
    "region": "region",
    "three": "three",
    "shotType": "shotType",
    "complexShotType": "complexShotType",
    "catchAndShoot": "catchAndShoot",
    "dribblesBefore": "dribblesBefore",
    "contestLevel": "contestLevel",
    "closestDefDist": "closestDefDist",
    "shotClock": "shotClock",
    "transition": "chance_transition",
    "period": "period",
    "score_margin_bucket": "score_margin_for_shooter",  # built by attach_score_margin, then bucketed
}

# Fields that must NEVER enter the difficulty-model predictor set at this
# stage (they encode outcome / future information) --
# used by a test to assert the built feature matrix never includes them.
FORBIDDEN_AS_PREDICTOR = [
    "outcome", "Y_raw", "assisted", "assistOpp", "blocked", "blockerId",
    "fouled", "foulId", "foul_foulType", "foul_isBonus",
    "linked_ft_attempts", "linked_ft_makes", "is_fiba_fga",
    "shot_index_game", "shot_index_player_game", "shot_index_player_quarter",  # chronological indices, not features
    "shotQuality",  # handled separately as its OWN calibrated model, never mixed into the baseline logistic feature set
]

# Fields flagged as potential MEDIATORS: valid predictors of
# *this shot's* difficulty, but plausibly downstream of "was the player
# hot a moment ago" (defenses react to hot shooters). Not excluded, just
# flagged in documentation and in the readiness report.
POTENTIAL_MEDIATORS = ["contestLevel", "closestDefDist", "matchupDefId", "primary_action_source"]


def modeling_readiness_report(df: pd.DataFrame) -> Dict:
    n = len(df)
    report: Dict = {}

    report["n_rows"] = n
    report["n_games"] = int(df["gameId"].nunique())
    report["games"] = sorted(df["gameId"].unique().tolist())
    report["n_unique_players"] = int(df["canonical_player_id"].nunique())

    # grain check: one row per FGA
    report["shot_uid_unique"] = bool(df["shot_uid"].is_unique)

    # valid game identifier / startFrame checks
    report["missing_gameId"] = int(df["gameId"].isna().sum())
    report["missing_startFrame"] = int(df["startFrame"].isna().sum())
    non_monotonic = []
    for gid, g in df.groupby("gameId"):
        f = g.sort_values("startFrame")["startFrame"].to_numpy()
        # actually check as-stored order too
        stored = g["startFrame"].to_numpy()
        if not (stored[:-1] <= stored[1:]).all():
            non_monotonic.append(int(gid))
    report["games_not_pre_sorted_by_startFrame"] = non_monotonic

    # target
    report["outcome_dtype"] = str(df["outcome"].dtype)
    report["n_makes"] = int(df["outcome"].sum())
    report["n_misses"] = int((~df["outcome"]).sum())
    report["overall_fg_pct_raw"] = round(float(df["outcome"].mean()), 4)
    report["n_fouled_and_missed"] = int((df["fouled"] & ~df["outcome"]).sum())
    report["n_fiba_fga"] = int(df["is_fiba_fga"].sum())
    report["overall_fg_pct_fiba"] = round(float(df.loc[df["is_fiba_fga"], "outcome"].mean()), 4)

    # predictor availability + missingness
    pred_report = {}
    for name, col in CANDIDATE_PREDICTORS.items():
        if col not in df.columns:
            pred_report[name] = {"column": col, "found": False}
            continue
        s = df[col]
        entry = {"column": col, "found": True, "dtype": str(s.dtype),
                 "n_missing": int(s.isna().sum()), "pct_missing": round(100 * s.isna().mean(), 1)}
        if pd.api.types.is_numeric_dtype(s) and s.dtype != bool:
            entry.update({"min": float(np.nanmin(s)) if s.notna().any() else None,
                          "max": float(np.nanmax(s)) if s.notna().any() else None,
                          "mean": float(np.nanmean(s)) if s.notna().any() else None,
                          "median": float(np.nanmedian(s)) if s.notna().any() else None})
        else:
            entry["value_counts"] = s.value_counts(dropna=False).to_dict()
        pred_report[name] = entry
    report["predictors"] = pred_report

    # post-shot-info leak check: verify none of the CANDIDATE_PREDICTORS
    # resolve to a column also listed in FORBIDDEN_AS_PREDICTOR
    leak_hits = [name for name, col in CANDIDATE_PREDICTORS.items() if col in FORBIDDEN_AS_PREDICTOR]
    report["candidate_predictors_that_are_actually_forbidden"] = leak_hits

    report["potential_mediators_present"] = [c for c in POTENTIAL_MEDIATORS if c in df.columns]

    # LOGO CV feasibility -- THE headline finding
    report["logo_cv_feasible"] = report["n_games"] >= 2
    report["logo_cv_note"] = (
        "OK: >=2 games available, leave-one-game-out CV can run as specified."
        if report["logo_cv_feasible"] else
        f"BLOCKED: only {report['n_games']} game(s) available in this environment. "
        "Leave-one-game-out CV is structurally "
        "impossible with fewer than 2 games -- there is no 'other games' to train on."
    )
    return report

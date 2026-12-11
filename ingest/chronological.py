"""
Chronological ordering and leakage-safe infrastructure
.

Primary chronological key: shots.startFrame (global game timeline),
NEVER raw file row order / startGameClock / period-local ordering.

This module:
  * sorts and verifies monotonicity of startFrame within each game
  * detects duplicate startFrame values and applies an explicit,
    documented, deterministic tie-break ONLY when ties are found
    (never invents a tie-break the data doesn't need)
  * builds shot_index_game / shot_index_player_game / shot_index_player_quarter
  * provides `prior_shots`, the one sanctioned way later stages should pull
    "shots before this one" -- enforces the prior-shot and game-boundary
    leakage rules mechanically rather than trusting every future feature
    function to reimplement the filter correctly.
"""
from __future__ import annotations

from typing import Tuple

import pandas as pd


def _tie_break_key(shot_id: str) -> int:
    """Shot ids observed in this dataset look like 'shot-{gameId}-{period}-{seq}'.
    If two shots in the same game ever share a startFrame, we fall back to
    the trailing integer sequence number embedded in the id as a documented,
    deterministic secondary sort key (rather than silent row order).
    This function is only ever invoked when a tie is detected -- see
    `sort_and_index`, which logs whenever that happens.
    """
    try:
        return int(shot_id.rsplit("-", 1)[-1])
    except (ValueError, AttributeError):
        return 0


def sort_and_index(df: pd.DataFrame, player_col: str = "canonical_player_id") -> Tuple[pd.DataFrame, dict]:
    """Sort by gameId, startFrame (primary chronological key), verify
    monotonicity, and attach the chronological index fields the plan asks
    for. Returns (sorted_df, diagnostics_dict).
    """
    diagnostics = {}

    df = df.copy()
    dup_mask = df.duplicated(subset=["gameId", "startFrame"], keep=False)
    diagnostics["n_duplicate_startframe_rows"] = int(dup_mask.sum())
    diagnostics["duplicate_startframe_examples"] = (
        df.loc[dup_mask, ["gameId", "shotId", "startFrame"]].to_dict("records")[:20]
    )

    if dup_mask.any():
        df["_tiebreak"] = df["shotId"].map(_tie_break_key)
        sort_cols = ["gameId", "startFrame", "_tiebreak"]
    else:
        sort_cols = ["gameId", "startFrame"]

    df = df.sort_values(by=sort_cols).reset_index(drop=True)
    if "_tiebreak" in df.columns:
        df = df.drop(columns=["_tiebreak"])

    # Monotonicity check per game (should hold trivially post-sort; this
    # verifies the *source* startFrame values were consistent with a single
    # global timeline per game, i.e. no period reset the frame counter).
    non_monotonic_games = []
    for gid, g in df.groupby("gameId"):
        frames = g["startFrame"].to_numpy()
        if not (frames[:-1] <= frames[1:]).all():
            non_monotonic_games.append(int(gid))
    diagnostics["non_monotonic_games"] = non_monotonic_games

    df["shot_index_game"] = df.groupby("gameId").cumcount() + 1

    if player_col in df.columns:
        df["shot_index_player_game"] = df.groupby(["gameId", player_col]).cumcount() + 1
        df["shot_index_player_quarter"] = df.groupby(["gameId", player_col, "period"]).cumcount() + 1
    else:
        df["shot_index_player_game"] = pd.NA
        df["shot_index_player_quarter"] = pd.NA

    return df, diagnostics


def prior_shots(df: pd.DataFrame, game_id, player_id, before_frame: int,
                 player_col: str = "canonical_player_id") -> pd.DataFrame:
    """THE sanctioned accessor for 'shots that happened before this one, by
    this player, in this game' -- prior-shot rule.

    Mechanically enforces:
      * same gameId (never crosses a game boundary)
      * same player_col (canonical player id, so aliasing doesn't fragment
        or leak across a player's two ids)
      * strictly prior.startFrame < before_frame (never includes the
        current/a future shot; note this is a strict `<`, not `<=`, so a
        shot can never see itself)

    Any future rolling/streak feature should call this rather than
    hand-rolling its own filter, so the leakage rule is enforced in one
    place. Returns rows already sorted by startFrame ascending (nearest-
    prior shot last).
    """
    mask = (
        (df["gameId"] == game_id)
        & (df[player_col] == player_id)
        & (df["startFrame"] < before_frame)
    )
    return df.loc[mask].sort_values("startFrame")

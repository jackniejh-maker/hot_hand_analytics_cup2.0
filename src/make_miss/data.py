"""
Make-vs-miss stage -- load the validated hotness stage dataset and build the low-level
group/pair structures the permutation engine operates on.

The permutation test never touches the ingest, expected-make or hotness code paths for the null
distribution -- it works on plain numpy arrays extracted once here, sorted
by (gameId, canonical_player_id, startFrame), so that "within a player-game,
in chronological order" is simply "a contiguous block of this array" for
every downstream computation. This is what makes Sections 3/5's guarantees
(only the outcome moves; identity, game, timing, difficulty are all fixed)
mechanically true rather than merely intended.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from ingest.config import find_file

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOTNESS_CANDIDATE_DIRS = [os.path.join(PROJECT_ROOT, "output/hotness")]


def load_hotness_dataset(explicit_path: Optional[str] = None) -> pd.DataFrame:
    path = find_file(HOTNESS_CANDIDATE_DIRS, "stage4_hotness_dataset.pkl", explicit_path)
    df = pd.read_pickle(path)
    return df


def verify_hotness_input(df: pd.DataFrame) -> dict:
    """The confirmation checks -- run every time, never assumed
    from a prior stage's report alone."""
    required = ["shot_uid", "gameId", "canonical_player_id", "startFrame", "Y_raw",
                "p_primary", "residual_primary", "prior_make_streak", "prior3_residual_mean",
                "player_prior_fg_pct", "distance", "contestLevel"]
    missing_cols = [c for c in required if c not in df.columns]
    return {
        "n_rows": len(df),
        "shot_uid_unique": bool(df["shot_uid"].is_unique),
        "n_games": int(df["gameId"].nunique()),
        "missing_required_columns": missing_cols,
        "n_missing_p_primary": int(df["p_primary"].isna().sum()),
        "primary_model_spec": df["primary_model_spec"].unique().tolist() if "primary_model_spec" in df else None,
    }


@dataclass
class PermutationData:
    """Everything the permutation engine needs, as plain numpy arrays,
    sorted by (gameId, canonical_player_id, startFrame). Row i here
    corresponds to a fixed chronological shot position -- p_hat[i],
    distance, contest, etc. NEVER move; only the outcome assigned to
    position i is ever permuted (and only within its own group).
    """
    n: int
    y: np.ndarray                  # (n,) float64, 0/1, the REAL observed outcome
    phat: np.ndarray               # (n,) float64, may contain NaN
    valid_phat: np.ndarray         # (n,) bool
    group_id: np.ndarray           # (n,) int, one id per (gameId, canonical_player_id)
    group_start: np.ndarray        # (n_groups,) int, first row index of each group
    group_size: np.ndarray         # (n_groups,) int
    pair_prev_idx: np.ndarray      # (n_pairs,) int, row index of the earlier shot in a within-group consecutive pair
    pair_cur_idx: np.ndarray       # (n_pairs,) int, row index of the later shot in that pair
    df_sorted: pd.DataFrame        # the sorted dataframe itself, for anything context-specific (figures, tables)


def build_permutation_data(df: pd.DataFrame) -> PermutationData:
    d = df.sort_values(["gameId", "canonical_player_id", "startFrame"], kind="mergesort").reset_index(drop=True)

    # global monotonicity re-check (independent of the hotness stage's own claim)
    for gid, g in d.sort_values(["gameId", "startFrame"]).groupby("gameId"):
        f = g["startFrame"].to_numpy()
        if not (f[:-1] <= f[1:]).all():
            raise ValueError(f"startFrame not monotonic within game {gid} -- refusing to build permutation data.")

    n = len(d)
    y = d["Y_raw"].to_numpy().astype(float)
    phat = d["p_primary"].to_numpy().astype(float)
    valid_phat = ~np.isnan(phat)

    group_key = list(zip(d["gameId"].to_numpy(), d["canonical_player_id"].to_numpy()))
    group_id = np.zeros(n, dtype=int)
    group_start_list, group_size_list = [], []
    cur_key = None
    gid_counter = -1
    for i, k in enumerate(group_key):
        if k != cur_key:
            gid_counter += 1
            cur_key = k
            group_start_list.append(i)
            group_size_list.append(0)
        group_id[i] = gid_counter
        group_size_list[-1] += 1
    group_start = np.array(group_start_list, dtype=int)
    group_size = np.array(group_size_list, dtype=int)

    pair_prev, pair_cur = [], []
    for gs, gn in zip(group_start, group_size):
        for t in range(1, gn):
            pair_prev.append(gs + t - 1)
            pair_cur.append(gs + t)
    pair_prev_idx = np.array(pair_prev, dtype=int)
    pair_cur_idx = np.array(pair_cur, dtype=int)

    return PermutationData(
        n=n, y=y, phat=phat, valid_phat=valid_phat, group_id=group_id,
        group_start=group_start, group_size=group_size,
        pair_prev_idx=pair_prev_idx, pair_cur_idx=pair_cur_idx, df_sorted=d,
    )


def shot_count_distribution_report(pdata: PermutationData) -> dict:
    """player-game shot-count distribution, before running
    anything."""
    sizes = pdata.group_size
    return {
        "n_player_games": int(len(sizes)),
        "n_player_games_0_or_1_shots": int((sizes <= 1).sum()),
        "n_player_games_contributing_pairs": int((sizes >= 2).sum()),
        "n_shots_total": int(pdata.n),
        "n_pairs_total": int(len(pdata.pair_prev_idx)),
        "shot_count_distribution": {
            "min": int(sizes.min()), "p25": float(np.percentile(sizes, 25)),
            "median": float(np.median(sizes)), "p75": float(np.percentile(sizes, 75)),
            "max": int(sizes.max()), "mean": float(sizes.mean()),
        },
    }

"""
Hotness stage, Part 2 -- hotness construction.

Single governing rule, enforced mechanically throughout this module: for a
shot at row t, EVERY hotness quantity may only look at rows satisfying
`same gameId AND same canonical_player_id AND startFrame < startFrame_t`.
This is implemented by (a) sorting once by (gameId, canonical_player_id,
startFrame), (b) grouping by (gameId, canonical_player_id), and (c) always
`.shift(1)`-ing (or otherwise strictly excluding row t) before any
rolling/cumulative/EWMA operation, so the current shot can never
contribute to its own feature. `tests/test_hotness.py` checks this
mechanically (leakage tests A-G), not just by code review.

First-shot-of-a-player-game rows get explicit NaN/pd.NA on every hotness
field -- never a fabricated 0 or league-average default.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

SORT_KEYS = ["gameId", "canonical_player_id", "startFrame"]
GROUP_KEYS = ["gameId", "canonical_player_id"]

EWMA_HALFLIFE_SHOTS = 3.0  # documented, fixed -- no hyperparameter search
TIME_WINDOW_SECONDS = 300  # 5 minutes; one defensible window, not a grid
LONG_GAP_SECONDS = 180     # proxy threshold for "possible rest/substitution interval"


def sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """The one and only sort used for every hotness construction below:
    (gameId, canonical_player_id, startFrame) -- this groups each player's
    shots together IN chronological order within the group, which is what
    every groupby().shift()/rolling()/ewm() call below relies on.

    Global chronology (startFrame monotonic within each game, across ALL
    players, per the ingest stage's own convention) is verified independently on a
    (gameId, startFrame)-sorted view -- not on the player-grouped view,
    which is intentionally NOT globally monotonic in startFrame (it's
    monotonic within each player, interleaved across players).
    """
    game_order_check = df.sort_values(["gameId", "startFrame"], kind="mergesort")
    for gid, g in game_order_check.groupby("gameId"):
        f = g["startFrame"].to_numpy()
        if not (f[:-1] <= f[1:]).all():
            raise ValueError(f"startFrame not monotonic within game {gid} in the underlying data -- upstream problem.")

    d = df.sort_values(SORT_KEYS, kind="mergesort").reset_index(drop=True)
    return d


def add_prior_shot_info(df: pd.DataFrame) -> pd.DataFrame:
    """previous-shot identity/outcome and the player-within-game
    shot index (reusing ingest stage's `shot_index_player_game` where present,
    since it's built the same way -- recomputed here too as
    `player_game_shot_index` so this module doesn't silently depend on an
    upstream column existing under a particular name).
    """
    d = df.copy()
    g = d.groupby(GROUP_KEYS, sort=False)
    d["player_game_shot_index"] = g.cumcount() + 1
    d["player_game_n_shots"] = g["shotId"].transform("size")

    d["prev_shot_id"] = g["shotId"].shift(1)
    d["prev_shot_startFrame"] = g["startFrame"].shift(1)
    prev_y = g["Y_raw"].shift(1)
    d["prev_shot_make"] = prev_y  # NaN for the first shot of a player-game -- not fabricated as 0
    d["prev_shot_miss"] = np.where(prev_y.isna(), np.nan, 1 - prev_y)
    return d


def _streak_before(y_seq: List[int]) -> Tuple[List[float], List[float]]:
    """Given a player-game's Y_raw sequence in chronological order, return
    (make_streak_before, miss_streak_before): the length of the
    consecutive-make / consecutive-miss run immediately preceding each
    shot (0 if the immediately preceding shot broke that streak or was the
    other outcome; NaN for the first shot -- no prior shot exists at all).
    Pure Python loop -- ~1,500 rows total across ~200 player-games, no
    performance concern, and far easier to verify correct than a vectorized
    trick for a genuinely sequential definition.
    """
    make_before, miss_before = [], []
    cur_make_run, cur_miss_run = 0, 0
    for i, y in enumerate(y_seq):
        if i == 0:
            make_before.append(np.nan)
            miss_before.append(np.nan)
        else:
            make_before.append(cur_make_run)
            miss_before.append(cur_miss_run)
        if y == 1:
            cur_make_run += 1
            cur_miss_run = 0
        else:
            cur_miss_run += 1
            cur_make_run = 0
    return make_before, miss_before


def _cap_bucket(x: pd.Series, cap: int = 4) -> pd.Series:
    capped = x.clip(upper=cap)
    labels = {i: str(i) for i in range(cap)}
    labels[cap] = f"{cap}+"
    return capped.map(lambda v: labels[int(v)] if pd.notna(v) else np.nan)


def add_streaks(df: pd.DataFrame) -> pd.DataFrame:
    """Sections 8-9: consecutive make/miss streak length entering the
    current shot (uncapped + capped-categorical, 0/1/2/3/4+).
    """
    d = df.copy()
    make_before_all = np.full(len(d), np.nan)
    miss_before_all = np.full(len(d), np.nan)
    for _, idx in d.groupby(GROUP_KEYS, sort=False).indices.items():
        idx = sorted(idx)  # positional indices, already chronological within group post-sort
        y_seq = d.loc[idx, "Y_raw"].tolist()
        mb, sb = _streak_before(y_seq)
        for j, pos in enumerate(idx):
            make_before_all[pos] = mb[j]
            miss_before_all[pos] = sb[j]
    d["prior_make_streak"] = make_before_all
    d["prior_miss_streak"] = miss_before_all
    d["prior_make_streak_bucket"] = _cap_bucket(d["prior_make_streak"])
    d["prior_miss_streak_bucket"] = _cap_bucket(d["prior_miss_streak"])
    return d


def add_fixed_windows(df: pd.DataFrame, windows: Tuple[int, ...] = (3, 5, 7)) -> pd.DataFrame:
    """Raw and adjusted (adjusted, same windows): for each
    window size N, the makes/attempts/FG% over the up-to-N shots strictly
    before the current one, PLUS the mean/sum of the difficulty-adjusted
    residual over that same set of shots. `priorN_attempts` doubles as the
    "number of observations contributing" the plan asks to preserve --
    it is never silently forced to N if fewer than N prior shots exist,
    and it is 0 (not NaN) only when the player has taken >=1 prior shot in
    total elsewhere -- the FG%/residual fields are NaN whenever
    priorN_attempts == 0, never fabricated as 0.
    """
    d = df.copy()
    y = d.groupby(GROUP_KEYS, sort=False)["Y_raw"]
    r = d.groupby(GROUP_KEYS, sort=False)["residual_primary"]

    for N in windows:
        # shift(1) first so the current shot is excluded, THEN roll over the
        # preceding N -- min_periods=1 so partial history (e.g. 2nd shot of
        # a player-game with only 1 prior shot) still gets a value from
        # whatever is actually available, not a forced full window.
        shifted_y = y.shift(1)
        shifted_r = r.shift(1)
        makes = shifted_y.groupby([d["gameId"], d["canonical_player_id"]]).rolling(N, min_periods=1).sum()
        attempts = shifted_y.groupby([d["gameId"], d["canonical_player_id"]]).rolling(N, min_periods=1).count()
        resid_mean = shifted_r.groupby([d["gameId"], d["canonical_player_id"]]).rolling(N, min_periods=1).mean()
        resid_sum = shifted_r.groupby([d["gameId"], d["canonical_player_id"]]).rolling(N, min_periods=1).sum()

        # the groupby-rolling above returns a MultiIndex-aligned series; reset
        # to plain positional alignment with d
        makes = makes.reset_index(level=[0, 1], drop=True)
        attempts = attempts.reset_index(level=[0, 1], drop=True)
        resid_mean = resid_mean.reset_index(level=[0, 1], drop=True)
        resid_sum = resid_sum.reset_index(level=[0, 1], drop=True)

        d[f"prior{N}_attempts"] = attempts.fillna(0).astype(int)
        d[f"prior{N}_makes"] = np.where(d[f"prior{N}_attempts"] > 0, makes, np.nan)
        d[f"prior{N}_fg_pct"] = np.where(d[f"prior{N}_attempts"] > 0, makes / d[f"prior{N}_attempts"].replace(0, np.nan), np.nan)
        d[f"prior{N}_residual_mean"] = np.where(d[f"prior{N}_attempts"] > 0, resid_mean, np.nan)
        d[f"prior{N}_residual_sum"] = np.where(d[f"prior{N}_attempts"] > 0, resid_sum, np.nan)

    # explicit aliases for "the primary adjusted hotness measure"
    d["hot_adj_resid_mean_3"] = d["prior3_residual_mean"]
    d["hot_adj_resid_mean_5"] = d["prior5_residual_mean"]
    return d


def add_ewma(df: pd.DataFrame, halflife_shots: float = EWMA_HALFLIFE_SHOTS) -> pd.DataFrame:
    """EWMA of the difficulty-adjusted residual, recent shots
    weighted more heavily. Decay: half-life = {halflife_shots} shots
    (documented, fixed). Normalization: pandas' `.ewm(adjust=True)`, which
    normalizes by the sum of weights actually present -- so a shot with
    only 1 prior observation gets that observation's raw value, not a
    value shrunk toward 0 by missing "phantom" history. Minimum history:
    1 prior shot (else NaN). The current shot is excluded by shifting
    BEFORE calling `.ewm()`.
    """
    d = df.copy()
    shifted_r = d.groupby(GROUP_KEYS, sort=False)["residual_primary"].shift(1)
    ewma = shifted_r.groupby([d["gameId"], d["canonical_player_id"]]).apply(
        lambda s: s.ewm(halflife=halflife_shots, adjust=True, min_periods=1).mean()
    )
    d["hot_ewma_resid"] = ewma.reset_index(level=[0, 1], drop=True)
    return d


def add_cumulative_residual(df: pd.DataFrame) -> pd.DataFrame:
    """cumulative within-game adjusted performance -- sum (and
    mean) of every STRICTLY PRIOR residual by this player in this game.
    """
    d = df.copy()
    shifted_r = d.groupby(GROUP_KEYS, sort=False)["residual_primary"].shift(1)
    cum_sum = shifted_r.groupby([d["gameId"], d["canonical_player_id"]]).cumsum()
    n_prior = d["player_game_shot_index"] - 1
    d["cum_resid_within_game"] = cum_sum
    d["cum_resid_n_prior_shots"] = n_prior
    d["cum_resid_mean_within_game"] = np.where(n_prior > 0, cum_sum / n_prior.replace(0, np.nan), np.nan)
    return d


def add_time_window_hotness(df: pd.DataFrame, window_seconds: int = TIME_WINDOW_SECONDS) -> pd.DataFrame:
    """one trailing elapsed-time window (documented, fixed --
    not a grid), using `startWallClock` (continuous elapsed video time in
    ms, per PRIMER.md) rather than `startGameClock` (which resets every
    period and stops on every whistle) -- exactly the distinction PRIMER.md
    draws between the two clocks, and the one that actually lets "3 shots
    in 20 seconds" read differently from "3 shots in 5 minutes."
    """
    d = df.copy()
    d["_wallClockSec"] = d["startWallClock"] / 1000.0

    rows_makes, rows_attempts, rows_resid_mean, rows_span = [], [], [], []
    for _, idx in d.groupby(GROUP_KEYS, sort=False).indices.items():
        idx = sorted(idx)
        times = d.loc[idx, "_wallClockSec"].to_numpy()
        ys = d.loc[idx, "Y_raw"].to_numpy()
        rs = d.loc[idx, "residual_primary"].to_numpy()
        for i in range(len(idx)):
            lo = times[i] - window_seconds
            # strictly prior shots (j < i) within the trailing window
            mask = (np.arange(len(idx)) < i) & (times > lo) & (times < times[i])
            n = int(mask.sum())
            if n == 0:
                rows_makes.append(np.nan); rows_attempts.append(0)
                rows_resid_mean.append(np.nan); rows_span.append(np.nan)
            else:
                rows_makes.append(float(np.nansum(ys[mask])))
                rows_attempts.append(n)
                resid_slice = rs[mask]
                rows_resid_mean.append(float(np.nanmean(resid_slice)) if np.isfinite(resid_slice).any() else np.nan)
                rows_span.append(float(times[i] - times[mask].min()))

    order = [p for idx in d.groupby(GROUP_KEYS, sort=False).indices.values() for p in sorted(idx)]
    tmp = pd.DataFrame({"makes": rows_makes, "attempts": rows_attempts,
                         "resid_mean": rows_resid_mean, "span": rows_span}, index=order).sort_index()
    d[f"time{window_seconds}s_attempts"] = tmp["attempts"].astype(int)
    d[f"time{window_seconds}s_makes"] = tmp["makes"]
    d[f"time{window_seconds}s_fg_pct"] = np.where(tmp["attempts"] > 0, tmp["makes"] / tmp["attempts"].replace(0, np.nan), np.nan)
    d[f"time{window_seconds}s_residual_mean"] = tmp["resid_mean"]
    d[f"time{window_seconds}s_span_seconds"] = tmp["span"]
    d = d.drop(columns=["_wallClockSec"])
    return d


# ACB / FIBA quarter length assumption -- periods 1-4 are 10-minute quarters
# (startGameClock counts down from 600s), overtime periods are 5 minutes
# (300s). Verified empirically below in `verify_quarter_length_assumption`
# rather than only asserted from general basketball knowledge.
QUARTER_LENGTH_SECONDS = {"regulation": 600.0, "ot": 300.0}


def verify_quarter_length_assumption(df: pd.DataFrame) -> dict:
    reg = df[df["period"] <= 4]
    ot = df[df["period"] > 4]
    return {
        "max_startGameClock_period_1to4": float(reg["chance_startGameClock"].max()) if len(reg) else None,
        "max_startGameClock_period_5plus": float(ot["chance_startGameClock"].max()) if len(ot) else None,
        "n_ot_shots": int(len(ot)),
        "assumption": "regulation periods = 600s, OT periods = 300s (standard FIBA/ACB rules)",
    }


def add_quarter_context(df: pd.DataFrame) -> pd.DataFrame:
    """period, normalized position in quarter, shot index
    within quarter (global -- all players) and player-within-quarter shot
    index, and the analysis plan's fixed opening/middle/closing thirds (600-400 /
    400-200 / 200-0 seconds remaining) -- regulation periods only; OT
    periods are labeled "OT", not force-fit into a scheme built for a
    10-minute quarter.
    """
    d = df.copy()
    qlen = np.where(d["period"] <= 4, QUARTER_LENGTH_SECONDS["regulation"], QUARTER_LENGTH_SECONDS["ot"])
    # startGameClock = seconds REMAINING in the period; elapsed = qlen - remaining
    elapsed = qlen - d["startGameClock"]
    d["quarter_position_normalized"] = elapsed / qlen  # 0 = start of quarter, 1 = end

    def _third(row):
        if row["period"] > 4:
            return "OT"
        gc = row["startGameClock"]
        if gc > 400:
            return "opening"
        elif gc > 200:
            return "middle"
        else:
            return "closing"
    d["quarter_third"] = d.apply(_third, axis=1)

    d["shot_index_in_quarter_global"] = d.groupby(["gameId", "period"], sort=False)["shotId"].transform(
        lambda s: pd.Series(range(1, len(s) + 1), index=s.index)
    )
    # player-within-quarter index: reuse ingest stage's shot_index_player_quarter
    # if present and consistent; else compute directly here so this module
    # doesn't silently depend on the ingest stage column naming.
    d["player_shot_index_in_quarter"] = d.groupby(["gameId", "canonical_player_id", "period"], sort=False)["shotId"] \
        .transform(lambda s: pd.Series(range(1, len(s) + 1), index=s.index))
    return d


def add_rest_boundary_info(df: pd.DataFrame, long_gap_seconds: int = LONG_GAP_SECONDS) -> pd.DataFrame:
    """infrastructure only, explicitly a PROXY: elapsed
    wall-clock time since the player's own previous SHOT in this game
    (not full on/off-court tracking -- that would need `chance_players`
    rotation data cross-referenced with bench time, which is not attempted
    here). `long_gap_since_prev_shot` flags a gap over `long_gap_seconds`
    as a *possible* rest/substitution interval -- descriptive infra for a
    later stage, not a claim that a substitution actually happened.
    """
    d = df.copy()
    prev_wall = d.groupby(GROUP_KEYS, sort=False)["startWallClock"].shift(1)
    d["seconds_since_prev_shot"] = (d["startWallClock"] - prev_wall) / 1000.0
    d["possible_rest_since_prev_shot"] = np.where(
        d["seconds_since_prev_shot"].isna(), np.nan, d["seconds_since_prev_shot"] > long_gap_seconds
    )
    return d


def build_hotness_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Runs every construction step above, in a fixed order, on a single
    chronologically-sorted copy of the input.
    """
    d = sort_chronologically(df)
    d = add_prior_shot_info(d)
    d = add_streaks(d)
    d = add_fixed_windows(d)
    d = add_ewma(d)
    d = add_cumulative_residual(d)
    d = add_time_window_hotness(d)
    d = add_quarter_context(d)
    d = add_rest_boundary_info(d)
    return d

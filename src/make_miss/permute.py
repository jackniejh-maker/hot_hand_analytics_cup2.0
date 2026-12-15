"""
Make-vs-miss stage -- the permutation engine.

Design principle that makes this trustworthy: EVERY statistic function
below (primary, adjusted, and the rolling secondary stats) takes a
`y_matrix` of shape (B, n) and is applied IDENTICALLY whether B=1 (the
real observed outcome vector, as its own "permutation") or B=10000 (the
null draws). There is no separate code path for "the real result" --
`compute_primary_and_adjusted(y_matrix=data.y[None, :], ...)` with B=1 IS
how the observed statistic is computed, so the observed and permuted statistics
share one code path by construction rather than promised.

Only `y` ever varies across the B rows of `y_matrix`; `phat`/`valid_phat`/
the group structure are fixed 1-D arrays, identical for every row, and are
never reassigned per shot -- see `generate_permutations`, which shuffles
strictly WITHIN each (gameId, canonical_player_id) group's own column
block and never touches any other array.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .data import PermutationData


def generate_permutations(pdata: PermutationData, B: int, rng: np.random.Generator,
                           include_observed_as_row0: bool = True) -> np.ndarray:
    """Returns a (B [+1], n) matrix. If `include_observed_as_row0`, row 0 is
    the REAL observed outcome vector (unpermuted) and rows 1..B are random
    within-group permutations -- so the observed statistic and the B null
    draws are always produced by literally the same downstream code, and
    the real data is included exactly once (Test H).

    Within each group, every one of that group's `group_size!` orderings of
    its own fixed multiset of 0/1 outcomes is equally likely (standard
    "shuffle via argsort of random keys" method) -- the number of makes in
    the group is preserved exactly (Test A), the number of shots is
    preserved exactly (Test B), and no value ever moves across a group
    boundary (Test E), since each group's block is shuffled independently
    and only within its own columns.
    """
    total_rows = B + 1 if include_observed_as_row0 else B
    out = np.empty((total_rows, pdata.n), dtype=np.float64)
    if include_observed_as_row0:
        out[0, :] = pdata.y
        perm_rows = total_rows - 1
        offset = 1
    else:
        perm_rows = total_rows
        offset = 0

    for gs, gn in zip(pdata.group_start, pdata.group_size):
        y_g = pdata.y[gs:gs + gn]
        if gn <= 1:
            out[offset:offset + perm_rows, gs:gs + gn] = y_g
            continue
        keys = rng.random((perm_rows, gn))
        idx = np.argsort(keys, axis=1)
        out[offset:offset + perm_rows, gs:gs + gn] = y_g[idx]
    return out


def compute_primary_and_adjusted(y_matrix: np.ndarray, pdata: PermutationData) -> Dict[str, np.ndarray]:
    """T_raw = P(Y_t=1|Y_{t-1}=1) - P(Y_t=1|Y_{t-1}=0), and the
    secondary T_adj using the FIXED original p_hat (never
    permuted) for the residual at the current position. Pooled over every
    within-group consecutive pair, across every player-game at once.
    """
    prev = y_matrix[:, pdata.pair_prev_idx]          # (B, n_pairs)
    cur = y_matrix[:, pdata.pair_cur_idx]             # (B, n_pairs)
    phat_cur = pdata.phat[pdata.pair_cur_idx]         # (n_pairs,) fixed
    valid_cur = pdata.valid_phat[pdata.pair_cur_idx]  # (n_pairs,) fixed

    is_prev1 = prev == 1
    is_prev0 = prev == 0  # equivalent to ~is_prev1 since y in {0,1}, kept explicit for clarity

    n1 = is_prev1.sum(axis=1)
    n0 = is_prev0.sum(axis=1)
    t_raw = (cur * is_prev1).sum(axis=1) / n1 - (cur * is_prev0).sum(axis=1) / n0

    resid_cur = cur - phat_cur[None, :]
    prev1_valid = is_prev1 & valid_cur[None, :]
    prev0_valid = is_prev0 & valid_cur[None, :]
    n1v = prev1_valid.sum(axis=1)
    n0v = prev0_valid.sum(axis=1)
    resid_filled = np.where(valid_cur[None, :], resid_cur, 0.0)
    t_adj = (resid_filled * prev1_valid).sum(axis=1) / n1v - (resid_filled * prev0_valid).sum(axis=1) / n0v

    return {"t_raw": t_raw, "n_prev1": n1, "n_prev0": n0,
            "t_adj": t_adj, "n_prev1_valid": n1v, "n_prev0_valid": n0v}


def compute_streak_stat(y_matrix: np.ndarray, pdata: PermutationData, min_streak: int) -> np.ndarray:
    """Secondary: P(make | prior make-streak >= min_streak) -
    P(make | prior make-streak < min_streak), recomputing the streak from
    the (possibly permuted) outcome sequence every time -- never reusing
    the observed streak column.
    """
    B, n = y_matrix.shape
    streak = np.zeros((B, n), dtype=np.int32)
    for gs, gn in zip(pdata.group_start, pdata.group_size):
        if gn < 2:
            continue
        run = np.zeros(B, dtype=np.int32)
        for t in range(gn):
            pos = gs + t
            if t == 0:
                streak[:, pos] = -1  # sentinel: no prior shot, excluded below
            else:
                streak[:, pos] = run
            run = np.where(y_matrix[:, pos] == 1, run + 1, 0)

    prev_valid = streak >= 0
    hot = (streak >= min_streak) & prev_valid
    cold = (streak < min_streak) & prev_valid
    n_hot = hot.sum(axis=1)
    n_cold = cold.sum(axis=1)
    stat = (y_matrix * hot).sum(axis=1) / n_hot - (y_matrix * cold).sum(axis=1) / n_cold
    return stat


def _rolling_window_hotness(y_matrix: np.ndarray, pdata: PermutationData, window: int) -> np.ndarray:
    """Per-permutation rolling mean residual over up to `window` immediately
    prior shots (by position, matching hotness.hotness's prior-N definition
    exactly): NaN wherever zero of those prior positions have a valid
    p_hat. The validity PATTERN (which positions are NaN) is identical
    across every row of y_matrix -- only the numeric values differ -- since
    it depends solely on `pdata.valid_phat`, never on the permutation.
    """
    B, n = y_matrix.shape
    resid = y_matrix - pdata.phat[None, :]
    resid_filled = np.where(pdata.valid_phat[None, :], resid, 0.0)
    out = np.full((B, n), np.nan, dtype=np.float64)

    for gs, gn in zip(pdata.group_start, pdata.group_size):
        r_block = resid_filled[:, gs:gs + gn]                 # (B, gn)
        valid_block = pdata.valid_phat[gs:gs + gn].astype(np.float64)  # (gn,)
        cumsum_r = np.cumsum(r_block, axis=1)
        cumsum_v = np.cumsum(valid_block)
        for t in range(gn):
            if t == 0:
                continue
            lo = t - 1 - window
            sum_r = cumsum_r[:, t - 1] - (cumsum_r[:, lo] if lo >= 0 else 0.0)
            cnt = cumsum_v[t - 1] - (cumsum_v[lo] if lo >= 0 else 0.0)
            if cnt > 0:
                out[:, gs + t] = sum_r / cnt
    return out


def _ewma_hotness(y_matrix: np.ndarray, pdata: PermutationData, halflife: float) -> np.ndarray:
    """Per-permutation EWMA of strictly-prior residuals, matching
    pandas' `.ewm(halflife=halflife, adjust=True, min_periods=1)` exactly
    (verified numerically in tests/test_make_miss.py against hotness stage's own
    `hot_ewma_resid` column on the unpermuted data) -- but implemented as
    an explicit recursion so it can be vectorized over B permutations at
    once instead of looped in Python per permutation.
    """
    beta = 0.5 ** (1.0 / halflife)
    B, n = y_matrix.shape
    resid = y_matrix - pdata.phat[None, :]
    out = np.full((B, n), np.nan, dtype=np.float64)

    for gs, gn in zip(pdata.group_start, pdata.group_size):
        numer = np.zeros(B, dtype=np.float64)
        denom = np.zeros(B, dtype=np.float64)
        for t in range(gn):
            pos = gs + t
            if denom[0] > 0 or (denom > 0).any():
                out[:, pos] = np.where(denom > 0, numer / np.where(denom > 0, denom, 1.0), np.nan)
            if pdata.valid_phat[pos]:
                numer = beta * numer + resid[:, pos]
                denom = beta * denom + 1.0
    return out


ROLLING_SPECS = {"prior3": 3, "prior5": 5, "prior7": 7}


def compute_rolling_secondary_stats(y_matrix: np.ndarray, pdata: PermutationData,
                                     ewma_halflife: float = 3.0) -> Dict[str, np.ndarray]:
    """for prior3/5/7 and EWMA, the OLS slope of (a) the
    current shot's raw outcome and (b) the current shot's residual, on the
    hotness measure -- pooled across every shot with a defined hotness
    value (and, for the residual target, a defined p_hat), computed
    identically for the observed row and every permuted row.
    """
    out: Dict[str, np.ndarray] = {}
    for name, window in ROLLING_SPECS.items():
        hotness = _rolling_window_hotness(y_matrix, pdata, window)
        out.update(_slopes_for_hotness(hotness, y_matrix, pdata, name))
    ewma = _ewma_hotness(y_matrix, pdata, ewma_halflife)
    out.update(_slopes_for_hotness(ewma, y_matrix, pdata, "ewma"))
    return out


def _slopes_for_hotness(hotness: np.ndarray, y_matrix: np.ndarray, pdata: PermutationData, name: str) -> Dict[str, np.ndarray]:
    # validity mask is IDENTICAL for every row (see docstring above) -- use row 0 to derive it
    valid_hot = ~np.isnan(hotness[0, :])
    mask_raw = valid_hot
    mask_adj = valid_hot & pdata.valid_phat

    def slope(mask, target_matrix):
        h = hotness[:, mask]
        t = target_matrix[:, mask]
        mh = h.mean(axis=1, keepdims=True)
        mt = t.mean(axis=1, keepdims=True)
        cov = ((h - mh) * (t - mt)).mean(axis=1)
        var = ((h - mh) ** 2).mean(axis=1)
        return cov / var

    resid_matrix = y_matrix - pdata.phat[None, :]
    return {
        f"{name}_slope_raw": slope(mask_raw, y_matrix),
        f"{name}_slope_adj": slope(mask_adj, resid_matrix),
        f"{name}_n_raw": int(mask_raw.sum()),
        f"{name}_n_adj": int(mask_adj.sum()),
    }

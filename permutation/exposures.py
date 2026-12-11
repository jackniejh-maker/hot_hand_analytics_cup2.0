"""Leakage-safe hotness exposures computed from a shot sequence.

One implementation serves every consumer:

* the observed shot-level data (element ``k = t`` for the t-th shot),
* permuted shot orders (permutation inference), and
* tracking chances/touches (element ``k`` = number of the player's shots
  strictly before the reference frame).

``as_of_exposures`` returns arrays of length ``n + 1``. Element ``k`` uses
only the first ``k`` shots of the player-game, so the shot at slot ``t``
reads element ``t`` and can never see itself. The definitions reproduce
``hotness.hotness`` exactly (``tests/test_permutation.py`` checks every row of
the hotness stage dataset).
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

HOTNESS_MEASURES = [
    "prev_shot_make",
    "prior_make_streak",
    "prior3_fg_pct",
    "prior5_fg_pct",
    "prior3_residual_mean",
    "hot_ewma_resid",
]

# Must match hotness.hotness.EWMA_HALFLIFE_SHOTS.
EWMA_HALFLIFE_SHOTS = 3.0


def as_of_exposures(
    y: Sequence[float],
    resid: Sequence[float],
    halflife: float = EWMA_HALFLIFE_SHOTS,
) -> Dict[str, np.ndarray]:
    """Hotness measures available before each of ``n + 1`` reference points.

    ``y`` is the 0/1 make sequence and ``resid`` the difficulty-adjusted
    residual (``Y - p_primary``, possibly NaN) in chronological order.
    Element ``k`` of every returned array is NaN when no usable prior shot
    exists (``k == 0``, or no finite residual yet for the residual measures).
    """
    y = np.asarray(y, dtype=float)
    resid = np.asarray(resid, dtype=float)
    n = len(y)
    out = {name: np.full(n + 1, np.nan) for name in HOTNESS_MEASURES}
    alpha = 1.0 - np.exp(-np.log(2.0) / halflife)
    decay = 1.0 - alpha

    streak = 0
    for k in range(1, n + 1):
        streak = streak + 1 if y[k - 1] == 1 else 0
        out["prev_shot_make"][k] = y[k - 1]
        out["prior_make_streak"][k] = streak
        out["prior3_fg_pct"][k] = y[max(0, k - 3):k].mean()
        out["prior5_fg_pct"][k] = y[max(0, k - 5):k].mean()

        window = resid[max(0, k - 3):k]
        finite = np.isfinite(window)
        if finite.any():
            out["prior3_residual_mean"][k] = window[finite].mean()

        # pandas ewm(adjust=True, ignore_na=False): weight of observation i
        # is decay**(last_position - i); missing residuals keep their
        # position but add no weight.
        history = resid[:k]
        finite = np.isfinite(history)
        if finite.any():
            weights = decay ** (k - 1 - np.arange(k))
            out["hot_ewma_resid"][k] = (
                (weights[finite] * history[finite]).sum() / weights[finite].sum()
            )
    return out


def exposures_for_groups(
    y: np.ndarray,
    resid: np.ndarray,
    groups: List[np.ndarray],
) -> Dict[str, np.ndarray]:
    """Concatenate ``as_of_exposures`` over player-games.

    ``groups`` lists, per player-game, the positions of its shots in
    ``y``/``resid`` in chronological order. The result for group ``g`` and
    reference point ``k`` sits at ``offsets[g] + k``, where ``offsets`` is
    returned under the key ``"_offsets"`` (length ``len(groups)``).
    """
    lengths = np.array([len(idx) + 1 for idx in groups], dtype=int)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int)
    flat = {name: np.empty(int(lengths.sum())) for name in HOTNESS_MEASURES}
    for g, idx in enumerate(groups):
        part = as_of_exposures(y[idx], resid[idx])
        lo, hi = offsets[g], offsets[g] + lengths[g]
        for name in HOTNESS_MEASURES:
            flat[name][lo:hi] = part[name]
    flat["_offsets"] = offsets
    return flat


def shot_row_exposures(
    flat: Dict[str, np.ndarray],
    groups: List[np.ndarray],
    n_rows: int,
) -> Dict[str, np.ndarray]:
    """Exposure of each shot row = element ``t`` of its player-game."""
    offsets = flat["_offsets"]
    out = {name: np.empty(n_rows) for name in HOTNESS_MEASURES}
    for g, idx in enumerate(groups):
        positions = offsets[g] + np.arange(len(idx))
        for name in HOTNESS_MEASURES:
            out[name][idx] = flat[name][positions]
    return out

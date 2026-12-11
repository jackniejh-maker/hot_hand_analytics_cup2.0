"""Leakage-safe performance anomaly, tiers and prior makes (Scenario stage).

For a reference point (a shot, touch or chance start) the anomaly measures how
far the player's strictly earlier shots in the game ran above expectation:

    z = sum_{i<k} (y_i - p_i) / sqrt(sum_{i<k} p_i (1 - p_i))

with ``y`` the 0/1 make indicator and ``p`` the expected-make probability.
Two definitions share this code (``ANOMALY_DEFINITIONS``): ``z_q`` uses
``p_primary`` (primary) and ``z_season`` uses ``zone_ability_fg_pct``, the
leave-this-game-out season FG% by zone family (sensitivity).

``as_of_anomaly`` mirrors ``permutation.exposures.as_of_exposures``: it returns
arrays of length ``n + 1`` whose element ``k`` uses only the first ``k`` shots
of the player-game. A shot at slot ``t`` reads element ``t``; a chance or touch
reads element ``k``, the number of the player's shots strictly before its
reference frame (the ``permutation.tracking.attach_shot_context`` lookup). No
element can see its own shot or a later one.

``p`` travels with its shot under permutation, so the same code serves the
observed order and every permuted order: ``flat_anomaly(shots, col, perm)`` is
the anomaly analogue of ``ShotTable.flat_exposures``, and ``anomaly_at`` reads
it at a panel's flat index (``Panel.flat_index``).

Missing expected probabilities: a shot whose ``p`` is NaN keeps its slot. It
counts toward ``n_prior``, ``prior_makes`` and ``prior_make_streak`` but adds
nothing to either sum in ``z``, as the permutation stage does for missing residuals. In
the hotness stage data these are shots without a vendor shot record and, for
``zone_ability_fg_pct``, backcourt heaves without a zone family.

Exact ties: ``zone_ability_fg_pct`` is a ratio of season counts and repeats
within a player-game, so ``z_season`` can land exactly on a tier threshold (a
few times per permutation draw in the 10 games). Floating-point sums then fall
about 1e-16 to either side depending on shot order. ``z`` within
``Z_SNAP_TOLERANCE`` of a threshold is therefore set to the threshold, and a
tie goes to the upper tier by the half-open rule whatever the order.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from permutation.permutation import ShotTable
from permutation.tracking import attach_shot_context

# Tier thresholds as half-open [lo, hi) intervals on z (None = unbounded).
HOT_THRESHOLDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "reference": (None, 0.0),
    "ordinary": (0.0, 1.0),
    "moderate": (1.0, 2.0),
    "far": (2.0, None),
}
TIERS: Tuple[str, ...] = tuple(HOT_THRESHOLDS)
MIN_PRIOR_SHOTS_FOR_TIER = 3
# z this close to a threshold counts as exactly on it (rounding is ~1e-16).
Z_SNAP_TOLERANCE = 1e-9
_TIER_BOUNDS: Tuple[float, ...] = tuple(sorted(
    {bound for bounds in HOT_THRESHOLDS.values() for bound in bounds if bound is not None}
))

# Scenario C groups, among moderate- or far-tier rows: prior makes in the game.
PRIOR_MAKES_EARLY = (2, 3)   # "early": 2 or 3 prior makes
PRIOR_MAKES_LATE_MIN = 4     # "late": 4 or more prior makes

# Anomaly definition -> shot column holding the expected-make probability.
ANOMALY_DEFINITIONS: Dict[str, str] = {
    "q": "p_primary",                 # z_q, primary
    "season": "zone_ability_fg_pct",  # z_season, sensitivity
}

# Output names; spec.py's group predicates read these.
ANOMALY_COLUMNS: Tuple[str, ...] = ("z", "tier", "n_prior", "prior_makes", "prior_make_streak")
PANEL_KEYS: Tuple[str, ...] = ("gameId", "canonical_player_id", "reference_frame")


def _snap_to_bounds(z: np.ndarray) -> np.ndarray:
    """Copy of ``z`` with values within ``Z_SNAP_TOLERANCE`` of a threshold set onto it."""
    z = np.array(z, dtype=float)
    for bound in _TIER_BOUNDS:
        z[np.abs(z - bound) <= Z_SNAP_TOLERANCE] = bound
    return z


def tier_of(z: Optional[float], n_prior: Optional[float]) -> Optional[str]:
    """Fixed-threshold tier label of ``z``, or None.

    None when ``n_prior < MIN_PRIOR_SHOTS_FOR_TIER`` or ``z`` is undefined.
    Otherwise the ``HOT_THRESHOLDS`` interval holding ``z``: reference
    ``z < 0``, ordinary ``0 <= z < 1``, moderate ``1 <= z < 2``, far ``z >= 2``.
    ``z`` within ``Z_SNAP_TOLERANCE`` of a threshold counts as on it.
    """
    if n_prior is None or pd.isna(n_prior) or n_prior < MIN_PRIOR_SHOTS_FOR_TIER:
        return None
    if z is None or pd.isna(z):
        return None
    z = float(z)
    if not math.isfinite(z):
        return None
    for bound in _TIER_BOUNDS:
        if abs(z - bound) <= Z_SNAP_TOLERANCE:
            z = bound
    for label, (lo, hi) in HOT_THRESHOLDS.items():
        if (lo is None or z >= lo) and (hi is None or z < hi):
            return label
    return None


def _tier_labels(z: np.ndarray, n_prior: np.ndarray) -> np.ndarray:
    """Vectorised ``tier_of``: object array of labels, None where undefined."""
    z = _snap_to_bounds(z)
    tier = np.full(z.shape, None, dtype=object)
    defined = (n_prior >= MIN_PRIOR_SHOTS_FOR_TIER) & np.isfinite(z)
    for label, (lo, hi) in HOT_THRESHOLDS.items():
        member = defined.copy()
        if lo is not None:
            member &= z >= lo
        if hi is not None:
            member &= z < hi
        tier[member] = label
    return tier


def _as_sequences(y: Sequence[float], p_expected: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p_expected, dtype=float)
    if y.ndim != 1 or p.shape != y.shape:
        raise ValueError(
            f"y and p_expected must be 1-D and of equal length; got shapes {y.shape} and {p.shape}."
        )
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y must be a 0/1 make indicator with no missing values.")
    known = p[~np.isnan(p)]
    if ((known < 0.0) | (known > 1.0)).any():
        raise ValueError("p_expected must lie in [0, 1]; use NaN for a shot without an expectation.")
    return y, p


def _anomaly_core(y2: np.ndarray, p2: np.ndarray) -> Dict[str, np.ndarray]:
    """Anomaly quantities for ``(G, L)`` padded shot sequences.

    Row ``g`` holds one player-game's shots in slot order, padded after its
    last shot. Every output has shape ``(G, L + 1)``, and column ``k`` is built
    from input columns ``< k`` only, so padding never reaches an element at or
    below the sequence length. Single sequences and groups both run through
    here, so their results are identical.
    """
    n_groups, width = y2.shape
    known = ~np.isnan(p2)
    surprise = np.where(known, y2 - p2, 0.0)
    variance = np.where(known, p2 * (1.0 - p2), 0.0)
    lead = np.zeros((n_groups, 1))
    numerator = np.hstack([lead, np.cumsum(surprise, axis=1)])
    denominator = np.hstack([lead, np.cumsum(variance, axis=1)])
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(denominator > 0, numerator / np.sqrt(denominator), np.nan)
    z = _snap_to_bounds(z)

    made = y2 == 1
    lead_count = np.zeros((n_groups, 1), dtype=np.int64)
    prior_makes = np.hstack([lead_count, np.cumsum(made, axis=1, dtype=np.int64)])
    # 1-based slot of the latest miss among the first k shots (0: no miss yet).
    miss_slot = np.where(made, 0, np.arange(1, width + 1, dtype=np.int64))
    last_miss = np.hstack([lead_count, np.maximum.accumulate(miss_slot, axis=1)])
    n_prior = np.broadcast_to(np.arange(width + 1, dtype=np.int64), (n_groups, width + 1)).copy()
    return {
        "z": z,
        "tier": _tier_labels(z, n_prior),
        "n_prior": n_prior,
        "prior_makes": prior_makes,
        "prior_make_streak": n_prior - last_miss,
    }


def as_of_anomaly(y: Sequence[float], p_expected: Sequence[float]) -> Dict[str, np.ndarray]:
    """Anomaly quantities available before each of ``n + 1`` reference points.

    ``y`` is a player-game's 0/1 make sequence and ``p_expected`` the matching
    expected-make probabilities (NaN = unknown), both in chronological order.
    Element ``k`` of every returned array uses only the first ``k`` shots:

    * ``z``: ``sum_{i<k}(y_i - p_i) / sqrt(sum_{i<k} p_i (1 - p_i))`` over the
      shots with a known ``p``; NaN when that variance sum is 0 (so always at
      ``k = 0``). Values within ``Z_SNAP_TOLERANCE`` of a tier threshold are
      set onto it.
    * ``tier``: ``tier_of(z[k], k)``, a label from ``TIERS``, or None when
      ``k < MIN_PRIOR_SHOTS_FOR_TIER`` or ``z[k]`` is NaN.
    * ``n_prior``: ``k``.
    * ``prior_makes``: ``sum_{i<k} y_i``, every make since the player's first
      shot of the game (no run start).
    * ``prior_make_streak``: consecutive makes ending at shot ``k - 1``, reset
      to 0 by a miss (0 at ``k = 0``).

    The counts are int64 and defined at every ``k``. Hotness stage stores NaN for
    ``prior_make_streak`` at a player's first shot; here it is 0, and no tier
    exists there.
    """
    y, p = _as_sequences(y, p_expected)
    core = _anomaly_core(y[np.newaxis, :], p[np.newaxis, :])
    return {name: core[name][0] for name in ANOMALY_COLUMNS}


def anomaly_for_groups(
    y: np.ndarray,
    p_expected: np.ndarray,
    groups: List[np.ndarray],
) -> Dict[str, np.ndarray]:
    """``as_of_anomaly`` for every player-game in one vectorised pass.

    Mirrors ``permutation.exposures.exposures_for_groups``: ``groups`` lists, per
    player-game, the positions of its shots in ``y``/``p_expected`` in
    chronological order. The value for group ``g`` and reference point ``k``
    sits at ``offsets[g] + k``, with ``offsets`` returned under ``"_offsets"``.
    This is the layout of ``ShotTable.offsets`` and ``Panel.flat_index``.
    Values equal ``as_of_anomaly`` applied to each group's sequence.
    """
    y, p = _as_sequences(y, p_expected)
    lengths = np.array([len(ix) for ix in groups], dtype=np.int64)
    n_groups = len(lengths)
    width = int(lengths.max()) if n_groups else 0
    y2 = np.zeros((n_groups, width))
    p2 = np.full((n_groups, width), np.nan)
    if n_groups:
        rows = np.repeat(np.arange(n_groups), lengths)
        cols = np.arange(int(lengths.sum())) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        source = np.concatenate([np.asarray(ix, dtype=np.int64) for ix in groups])
        y2[rows, cols] = y[source]
        p2[rows, cols] = p[source]
    core = _anomaly_core(y2, p2)

    sizes = lengths + 1
    offsets = np.cumsum(sizes) - sizes
    flat_rows = np.repeat(np.arange(n_groups), sizes)
    flat_cols = np.arange(int(sizes.sum())) - np.repeat(offsets, sizes)
    flat = {name: core[name][flat_rows, flat_cols] for name in ANOMALY_COLUMNS}
    flat["_offsets"] = offsets
    return flat


def _expected_probability(shots: ShotTable, p_expected_col: str) -> np.ndarray:
    if p_expected_col not in shots.frame.columns:
        raise KeyError(f"Shot table has no expected-probability column {p_expected_col!r}.")
    return pd.to_numeric(shots.frame[p_expected_col]).to_numpy(dtype=float, na_value=np.nan)


def flat_anomaly(
    shots: ShotTable,
    p_expected_col: str = "p_primary",
    perm: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Anomaly analogue of ``ShotTable.flat_exposures`` for one definition.

    ``perm`` is a ``ShotTable.draw`` re-ordering (slot -> source shot). A
    shot's make and expected probability move together, so a draw recomputes
    ``z``, tiers, prior makes and prior make streaks from the permuted order.
    """
    y = shots.y
    p = _expected_probability(shots, p_expected_col)
    if perm is not None:
        y, p = y[perm], p[perm]
    return anomaly_for_groups(y, p, shots.groups)


def anomaly_at(flat: Dict[str, np.ndarray], flat_index: np.ndarray) -> Dict[str, np.ndarray]:
    """Anomaly quantities of panel rows, read from a flat layout.

    ``flat_index`` is ``offsets[group] + k`` per row (``Panel.flat_index``), or
    -1 for a row whose player has no shot in the game. Such a row has no prior
    shot: ``z`` NaN, ``tier`` None, counts 0.
    """
    flat_index = np.asarray(flat_index, dtype=np.int64)
    n_rows = len(flat_index)
    has_shots = flat_index >= 0
    source = flat_index[has_shots]
    out = {
        "z": np.full(n_rows, np.nan),
        "tier": np.full(n_rows, None, dtype=object),
        "n_prior": np.zeros(n_rows, dtype=np.int64),
        "prior_makes": np.zeros(n_rows, dtype=np.int64),
        "prior_make_streak": np.zeros(n_rows, dtype=np.int64),
    }
    for name, values in out.items():
        values[has_shots] = flat[name][source]
    return out


def attach_anomaly(
    panel: pd.DataFrame,
    shots: ShotTable,
    p_expected_col: str = "p_primary",
    suffix: str = "",
) -> pd.DataFrame:
    """Add each row's anomaly from the player's shots before ``reference_frame``.

    ``panel`` needs ``gameId``, ``canonical_player_id`` and ``reference_frame``
    (for a shot panel, the shot's own ``startFrame``). ``group`` and ``k`` come
    from ``permutation.tracking.attach_shot_context``: ``k`` counts the player's
    shots with ``startFrame < reference_frame``, so a row never sees a shot at
    or after its reference frame. A row whose player has no shot in the game
    gets ``group = -1`` and ``k = 0``.

    ``p_expected_col`` selects the definition: ``"p_primary"`` (z_q, primary)
    or ``"zone_ability_fg_pct"`` (z_season, sensitivity); see
    ``ANOMALY_DEFINITIONS``.

    Returns a copy of ``panel`` with ``group``, ``k`` and the columns ``z``,
    ``tier`` (object: label or None), ``n_prior``, ``prior_makes`` and
    ``prior_make_streak``, each name followed by ``suffix`` (``"_q"`` gives
    ``z_q``). Existing columns with these names are replaced and move to the
    end.
    """
    missing = [c for c in PANEL_KEYS if c not in panel.columns]
    if missing:
        raise ValueError(f"attach_anomaly needs panel columns {missing}.")
    # attach_shot_context also derives a same-possession flag from
    # possessionId. Only its group/k lookup is used here, so a placeholder
    # possession keeps that column optional.
    keys = panel.loc[:, list(PANEL_KEYS)].assign(possessionId="")
    context = attach_shot_context(keys, shots)
    group = context["group"].to_numpy(dtype=np.int64)
    k = context["k"].to_numpy(dtype=np.int64)

    flat = flat_anomaly(shots, p_expected_col)
    flat_index = np.full(len(panel), -1, dtype=np.int64)
    has_shots = group >= 0
    flat_index[has_shots] = flat["_offsets"][group[has_shots]] + k[has_shots]
    values = anomaly_at(flat, flat_index)

    added = {"group": group, "k": k}
    for name in ANOMALY_COLUMNS:
        column = values[name]
        added[name + suffix] = pd.Series(column, dtype=object) if name == "tier" else column
    added = pd.DataFrame(added)
    # One positional concat instead of column-by-column inserts: wide panels
    # with many string columns are already split into many blocks.
    kept = panel.drop(columns=[c for c in added.columns if c in panel.columns])
    out = pd.concat([kept.reset_index(drop=True), added], axis=1)
    out.index = panel.index
    return out

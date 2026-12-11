"""Tier contrast engine for the scenario tests.

One pre-registered :class:`scenarios.spec.Component` compares a measure between
a comparison group and a baseline group of anomaly-tiered rows (for example
far tier vs reference tier). :func:`run_component` fits that contrast and its
within-player-game permutation null, reusing the permutation stage machinery:

* ``permutation.permutation.fit_model`` with one unscaled 0/1 indicator
  (1 = comparison, 0 = baseline, NaN = in neither group, so the row drops out)
  and the measure's controls and factors, the player effect absorbed. The
  statistic is the indicator's coefficient: in outcome-SD units for gaussian
  measures and on the log-odds / log-rate scale for binomial / poisson ones.
* ``permutation.permutation.ShotTable.draw``: on each draw whole shots are
  re-ordered within each player-game; ``anomaly_fn`` (default
  ``scenarios.anomaly.flat_anomaly``) recomputes ``z``, tiers, prior makes and
  prior make streaks from the permuted order; the group indicator is rebuilt
  and the model is refit with the identical estimator.

What moves under permutation
----------------------------
This follows permutation stage (``permutation.analysis.build_shot_panel`` and
``permutation.tracking._shot_panel``):

* Shot panel: the rows are the shot slots of the shot table. The outcome and
  every shot characteristic used as a control (``distance``, ``shotClock``)
  are shot attributes and move with their shot (``values[perm]``), as does the
  shot's chance usability, so a tracking outcome is masked to its usable shots
  before it moves. The slot attributes :data:`SHOT_SLOT_COLUMNS` (player
  prior FG%, minutes played before, game, period, quarter third) stay put.
* Touch, opportunity, player-possession and person-second panels: every
  column (outcome, controls, factors, offset, usability) is a fixed slot
  attribute. Only the anomaly read at the row's ``(group, k)`` changes.

Offsets: a measure with an ``offset`` column (only
``passes_per_open_second``, offset ``open_seconds``) is fit with
``log(offset)`` in the linear predictor. Rows whose offset is 0 have no log
offset; they are dropped before the observed fit, and because the offset is a
fixed slot attribute the same rows are dropped in every draw. Their count in
the measure's population (usable chances for a tracking measure) is
``n_offset_excluded``, the number ``scenarios.offball``'s coverage summary
reports. Rows with a missing offset have no outcome either and drop out as
missing values.

Hazard panel: ``first_touch_hazard`` on the person-second
panel is a binomial model whose factors include ``time_bin``; nothing else is
special about it.

Rows that can never be in a group (fewer than
``MIN_PRIOR_SHOTS_FOR_TIER`` prior shots at a slot that does not move, or a
missing fixed outcome, control or offset) are removed once before any fit.
``fit_model`` would drop them anyway, and it codes factor dummies and the
absorbed player effect on the rows it keeps, so the estimates are identical;
the removal only makes each draw cheaper.

Statistics
----------------------------------
With ``T_obs`` the observed statistic and ``T*`` the finite draws (``B`` of
them, the effective count): ``p_increase = (1 + #{T* >= T_obs}) / (1 + B)``
and ``p_decrease = (1 + #{T* <= T_obs}) / (1 + B)``, counted directly (ties
count in both); ``p_two_sided`` is the rank-based value of
``make_miss.inference.summarize_null``; ``d = T_obs - mean(T*)``, ``s`` the null
SD (``ddof = 1``, as ``summarize_null``) and ``m`` the measure's margin:

* ``p_equivalence = max(1 - Phi((d + m)/s), Phi((d - m)/s))``
* ``p_noninferiority = 1 - Phi((d + m)/s)``
* ``p_nonsuperiority = Phi((d - m)/s)``
* ``noninf_bound = d - z95 s`` with ``z95 = Phi^-1(0.95) = 1.6449`` (the
  "1.645" of the design), so ``p_noninferiority <= 0.05`` exactly when
  ``noninf_bound > -m``.

A draw whose fit fails (for example a group empty in the permuted order gives
``constant_indicator``) is NaN in the returned draws, is left out of every
statistic, and is counted in ``n_failed_draws``; ``n_permutations`` is the
effective B used in the formulas.

Insufficient components: when the observed comparison or
baseline group has fewer than :data:`MIN_GROUP_ROWS` fitted rows the result
has status ``"insufficient_rows"``; when the observed fit itself is not
``"ok"`` the status is the fit status (``constant_indicator``,
``contrast_not_identified``, ...); with fewer than 2 successful draws it is
``"insufficient_null"``. No draws are run for a component that fails before
the null, its p-values are NaN, ``passes`` is False and nothing raises. The
verdict layer treats every status other than ``"ok"`` as insufficient.
"""
from __future__ import annotations

import contextlib
import math
import os
import time
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from permutation.permutation import ModelSpec, Panel, ShotTable, fit_model
from make_miss.inference import summarize_null

from .anomaly import (
    ANOMALY_DEFINITIONS,
    MIN_PRIOR_SHOTS_FOR_TIER,
    anomaly_at,
    flat_anomaly,
)
from .coverage import OUTPUT_DIR
from .registry_check import PANEL_FILES
from .spec import (
    GROUP_PREDICATES,
    LINEUP_CONTROL,
    MEASURE_REGISTRY,
    PANEL_COLUMNS,
    PANELS,
    Component,
    Measure,
)

DEFAULT_SEED = 20_260_946
# One-sided 95% normal quantile (the design's 1.645) and the two-sided one.
Z_ONE_SIDED_95 = float(stats.norm.ppf(0.95))
Z_TWO_SIDED_95 = float(stats.norm.ppf(0.975))
# Each observed group needs at least this many fitted rows.
MIN_GROUP_ROWS = 5
SCALES: Mapping[str, str] = {"gaussian": "SD", "binomial": "OR", "poisson": "IRR"}
POPULATIONS: Tuple[str, ...] = ("usable", "all")
# Usability flag (qualityIndex >= 3) per panel; tracking measures use it.
USABLE_COLUMNS: Mapping[str, str] = {
    "shot": "chance_usable",
    "touch": "chance_usable",
    "opportunity": "usable",
    "player_possession": "usable",
    "person_second": "usable",
}
SHOT_PANEL = "shot"
# Shot-panel columns that are slot attributes and stay put under permutation
# (permutation.tracking._shot_panel: BASE_COVARIATES fixed, SHOT_FACTORS codes).
# Every other shot-panel column used by a model is a shot attribute and moves.
SHOT_SLOT_COLUMNS: Tuple[str, ...] = (
    "player_prior_fg_pct", "shooter_minutesPlayedBefore", "gameId", "period", "quarter_third",
)
INDICATOR = "comparison"
OK = "ok"
INSUFFICIENT_ROWS = "insufficient_rows"
INSUFFICIENT_NULL = "insufficient_null"

AnomalyFn = Callable[[Optional[np.ndarray]], Mapping[str, np.ndarray]]

# BLAS threads during the fits. The designs are at most ~80k x 50, where
# OpenBLAS's 8 threads gain nothing and, on this machine, slowed the same
# person-second fit from 0.2 s to 2-3 s after a few repetitions (thread
# contention). One thread keeps every draw at the single-thread cost.
# None leaves the process setting alone.
BLAS_THREADS: Optional[int] = 1


def _blas_limit(threads: Optional[int]):
    if threads is None:
        return contextlib.nullcontext()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # pragma: no cover - threadpoolctl ships with scikit-learn
        return contextlib.nullcontext()
    return threadpool_limits(limits=int(threads), user_api="blas")


# --------------------------------------------------------------------------
# Result record
# --------------------------------------------------------------------------
@dataclass
class ContrastResult:
    """One component's observed contrast, permutation null and p-values.

    The first block holds the design's fields; ``passes`` is set later by
    ``scenarios.verdict.decide_component``. The rest describe the component and
    the run: ``ci_low``/``ci_high`` (``d -/+ 1.96 s``, for display only),
    ``margin`` m, the effective and requested numbers of draws, failed
    draws, the observed cluster-robust SE, and the seconds per draw.
    """

    component: str
    status: str
    n: int = 0
    comparison_n: int = 0
    baseline_n: int = 0
    n_offset_excluded: int = 0
    estimate: float = math.nan
    observed: float = math.nan
    null_mean: float = math.nan
    null_sd: float = math.nan
    p_increase: float = math.nan
    p_decrease: float = math.nan
    p_two_sided: float = math.nan
    p_equivalence: float = math.nan
    p_noninferiority: float = math.nan
    p_nonsuperiority: float = math.nan
    noninf_bound: float = math.nan
    passes: bool = False
    scale: str = ""
    # display interval and run details
    ci_low: float = math.nan
    ci_high: float = math.nan
    margin: float = math.nan
    n_permutations: int = 0              # effective B: finite draws used in the p-values
    n_permutations_requested: int = 0
    n_failed_draws: int = 0
    observed_se: float = math.nan        # cluster-robust (player-game) SE, reference only
    seconds_per_draw: float = math.nan
    # component description
    scenario: str = ""
    role: str = ""
    primary: bool = False
    measure: str = ""
    panel: str = ""
    family: str = ""
    comparison: str = ""
    baseline: str = ""
    direction: str = ""
    population: str = ""
    anomaly: str = ""
    controls: str = ""


RESULT_COLUMNS: Tuple[str, ...] = tuple(f.name for f in fields(ContrastResult))


def results_table(results: Iterable[ContrastResult]) -> pd.DataFrame:
    """One row per result, columns :data:`RESULT_COLUMNS`."""
    return pd.DataFrame([asdict(r) for r in results], columns=list(RESULT_COLUMNS))


# --------------------------------------------------------------------------
# Statistics from the observed value and the draws
# --------------------------------------------------------------------------
def margin_pvalues(d: float, s: float, m: float) -> Dict[str, float]:
    """Normal-approximation equivalence, non-inferiority and non-superiority p-values.

    ``p_noninferiority = 1 - Phi((d + m)/s)``, ``p_nonsuperiority =
    Phi((d - m)/s)`` and ``p_equivalence`` the larger of the two (TOST).
    With ``s = 0`` the null is a point and the tests reduce to ``d > -m``
    (p 0, else 1) and ``d < m``.
    """
    if not (np.isfinite(d) and np.isfinite(s) and np.isfinite(m)):
        return {"p_equivalence": math.nan, "p_noninferiority": math.nan, "p_nonsuperiority": math.nan}
    if s > 0:
        p_ni = float(stats.norm.sf((d + m) / s))
        p_ns = float(stats.norm.cdf((d - m) / s))
    else:
        p_ni = 0.0 if d > -m else 1.0
        p_ns = 0.0 if d < m else 1.0
    return {"p_equivalence": max(p_ni, p_ns), "p_noninferiority": p_ni, "p_nonsuperiority": p_ns}


def null_statistics(observed: float, draws: Sequence[float], margin: float) -> Dict[str, Any]:
    """Every permutation statistic of one component from ``T_obs`` and its draws.

    NaN draws (failed fits) are left out; ``n_permutations`` is the number
    of finite draws B and ``n_failed_draws`` the number left out. With fewer
    than 2 finite draws every statistic is NaN.
    """
    draws = np.asarray(draws, dtype=float)
    finite = draws[np.isfinite(draws)]
    b = int(finite.size)
    out: Dict[str, Any] = {
        "n_permutations": b,
        "n_failed_draws": int(draws.size - b),
        "null_mean": math.nan, "null_sd": math.nan, "estimate": math.nan,
        "p_increase": math.nan, "p_decrease": math.nan, "p_two_sided": math.nan,
        "p_equivalence": math.nan, "p_noninferiority": math.nan, "p_nonsuperiority": math.nan,
        "noninf_bound": math.nan, "ci_low": math.nan, "ci_high": math.nan,
    }
    if b < 2 or not np.isfinite(observed):
        return out
    summary = summarize_null(float(observed), finite)
    null_mean = float(summary["null_mean"])
    s = float(summary["null_sd"])
    d = float(observed) - null_mean
    out.update({
        "null_mean": null_mean,
        "null_sd": s,
        "estimate": d,
        "p_increase": (1 + int(np.sum(finite >= observed))) / (1 + b),
        "p_decrease": (1 + int(np.sum(finite <= observed))) / (1 + b),
        "p_two_sided": float(summary["empirical_p_value_rank_based"]),
        "noninf_bound": d - Z_ONE_SIDED_95 * s,
        "ci_low": d - Z_TWO_SIDED_95 * s,
        "ci_high": d + Z_TWO_SIDED_95 * s,
    })
    out.update(margin_pvalues(d, s, margin))
    return out


# --------------------------------------------------------------------------
# Groups
# --------------------------------------------------------------------------
def group_indicator(component: Component, anomaly_rows: Mapping[str, np.ndarray]) -> np.ndarray:
    """1.0 for comparison-group rows, 0.0 for baseline rows, NaN for rows in neither.

    ``anomaly_rows`` maps the anomaly columns (``tier``, ``prior_makes``,
    ``prior_make_streak``) to row-aligned arrays, as ``anomaly_at`` returns.
    The spec guarantees the groups are disjoint.
    """
    comparison = np.asarray(GROUP_PREDICATES[component.comparison](anomaly_rows), dtype=bool)
    baseline = np.asarray(GROUP_PREDICATES[component.baseline](anomaly_rows), dtype=bool)
    out = np.full(comparison.shape, np.nan)
    out[baseline] = 0.0
    out[comparison] = 1.0
    return out


def default_anomaly_fn(shots: ShotTable, anomaly: str = "q") -> AnomalyFn:
    """``perm -> flat_anomaly(shots, p column of anomaly, perm)``; ``perm=None`` is the observed order."""
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(f"Unknown anomaly definition {anomaly!r}; expected one of {list(ANOMALY_DEFINITIONS)}.")
    column = ANOMALY_DEFINITIONS[anomaly]

    def anomaly_fn(perm: Optional[np.ndarray]) -> Mapping[str, np.ndarray]:
        return flat_anomaly(shots, column, perm)

    return anomaly_fn


# --------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------
def _as_float(series: pd.Series) -> np.ndarray:
    """Numeric values of a column; booleans (also as text) become 0/1, the rest NaN."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float).to_numpy(dtype=float, na_value=np.nan)
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        text = series.astype("string").str.strip().str.lower()
        mapped = text.map({"true": 1.0, "false": 0.0})
        numeric = pd.to_numeric(series.where(mapped.isna()), errors="coerce")
        return mapped.fillna(numeric).astype(float).to_numpy(dtype=float, na_value=np.nan)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def shot_lookup(frame: pd.DataFrame, shots: ShotTable) -> Tuple[np.ndarray, np.ndarray]:
    """``(group, k)`` per row, the lookup of ``permutation.tracking.attach_shot_context``.

    ``group`` is the row's player-game in ``shots`` (-1 when the player has no
    shot in the game) and ``k`` the number of that player's shots with
    ``startFrame < reference_frame``. Needs only ``gameId``,
    ``canonical_player_id`` and ``reference_frame``.
    """
    starts = shots.frame["startFrame"].to_numpy(dtype=np.int64)
    games = frame["gameId"].to_numpy(dtype=np.int64)
    players = frame["canonical_player_id"].to_numpy(dtype=np.int64)
    reference = frame["reference_frame"].to_numpy(dtype=np.int64)
    group = np.full(len(frame), -1, dtype=np.int64)
    k = np.zeros(len(frame), dtype=np.int64)
    keys = pd.DataFrame({"gameId": games, "player": players}).groupby(["gameId", "player"], sort=False)
    for (game, player), rows in keys.indices.items():
        g = shots.group_index.get((int(game), int(player)))
        if g is None:
            continue
        rows = np.asarray(rows, dtype=np.int64)
        group[rows] = g
        k[rows] = np.searchsorted(starts[shots.groups[g]], reference[rows], side="left")
    return group, k


class PreparedPanel:
    """A panel frame with its shot-table lookup and cached numeric and factor columns.

    Shot panel: ``frame`` is re-indexed to the shot table's order by
    ``shotId`` (row ``i`` is shot ``i`` of ``shots.frame``), so ``group`` is
    ``shots.group_of`` and ``k`` is ``shots.slot``; shot attributes are
    aligned for ``values[perm]``. Other panels keep their rows and read
    ``group``/``k`` from the frame (computed with :func:`shot_lookup` when
    absent).
    """

    def __init__(self, name: str, frame: pd.DataFrame, shots: ShotTable):
        if name not in PANELS:
            raise ValueError(f"Unknown panel {name!r}; expected one of {PANELS}.")
        self.name = name
        self.shots = shots
        if name == SHOT_PANEL:
            frame = self._align_shots(frame, shots)
            group = shots.group_of.astype(np.int64)
            k = shots.slot.astype(np.int64)
        else:
            frame = frame.reset_index(drop=True)
            if "group" not in frame.columns or "k" not in frame.columns:
                group, k = shot_lookup(frame, shots)
                frame = frame.assign(group=group, k=k)
            group = frame["group"].to_numpy(dtype=np.int64)
            k = frame["k"].to_numpy(dtype=np.int64)
            if group.max(initial=-1) >= len(shots.groups):
                raise ValueError(f"Panel {name!r} has a group index outside the shot table.")
        self.frame = frame
        self.n = len(frame)
        self.group = group
        self.k = k
        valid = group >= 0
        self.flat_index = np.where(valid, shots.offsets[np.where(valid, group, 0)] + k, -1).astype(np.int64)
        self.player_codes = pd.factorize(frame["canonical_player_id"])[0]
        self._numeric: Dict[str, np.ndarray] = {}
        self._codes: Dict[str, np.ndarray] = {}

    @staticmethod
    def _align_shots(frame: pd.DataFrame, shots: ShotTable) -> pd.DataFrame:
        if "shotId" not in frame.columns:
            raise ValueError("The shot panel needs a shotId column to align it with the shot table.")
        if frame["shotId"].duplicated().any():
            raise ValueError("shotId repeats in the shot panel.")
        ids = shots.frame["shotId"].astype(str).to_numpy()
        lookup = pd.Series(np.arange(len(frame)), index=frame["shotId"].astype(str).to_numpy())
        unknown = sorted(set(lookup.index) - set(ids))
        if unknown:
            raise ValueError(f"Shot panel shots are not in the shot table: {unknown[:5]}.")
        position = lookup.reindex(ids)
        aligned = frame.iloc[position.fillna(0).to_numpy(dtype=np.int64)].reset_index(drop=True)
        missing = position.isna().to_numpy()
        if missing.any():  # shots without a panel row: every model column is missing
            aligned = aligned.astype(object)
            aligned.loc[missing, :] = np.nan
            aligned["shotId"] = ids
        if {"group", "k"} <= set(frame.columns) and not missing.any():
            if not (np.array_equal(aligned["group"].to_numpy(dtype=np.int64), shots.group_of)
                    and np.array_equal(aligned["k"].to_numpy(dtype=np.int64), shots.slot)):
                raise ValueError("The shot panel's group/k disagree with the shot table's player-game slots.")
        return aligned

    def numeric(self, column: str) -> np.ndarray:
        if column not in self._numeric:
            if column not in self.frame.columns:
                raise KeyError(f"Panel {self.name!r} has no column {column!r}.")
            self._numeric[column] = _as_float(self.frame[column])
        return self._numeric[column]

    def codes(self, column: str) -> np.ndarray:
        if column not in self._codes:
            if column not in self.frame.columns:
                raise KeyError(f"Panel {self.name!r} has no column {column!r}.")
            self._codes[column] = pd.factorize(self.frame[column].astype(str))[0].astype(np.int64)
        return self._codes[column]

    def moves(self, column: str) -> bool:
        """Whether ``column`` is a shot attribute that moves with its shot under permutation."""
        return self.name == SHOT_PANEL and column not in SHOT_SLOT_COLUMNS

    def observed_anomaly(self, flat: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return anomaly_at(flat, self.flat_index)

    def check_stored_tiers(self, flat: Mapping[str, np.ndarray], anomaly: str) -> None:
        """Raise when a stored ``tier_<anomaly>`` column disagrees with the recomputed tier."""
        column = f"tier_{anomaly}"
        if column not in self.frame.columns:
            return
        stored = self.frame[column].to_numpy(dtype=object, na_value=None)
        stored = np.where(pd.isna(stored), None, stored)
        ours = self.observed_anomaly(flat)["tier"]
        bad = stored != ours
        if np.any(bad):
            raise ValueError(
                f"Panel {self.name!r}: {int(bad.sum())} rows have a stored {column} that differs from the "
                "tier recomputed from the shot table; the panel and the shot table do not match."
            )


@dataclass
class ComponentInputs:
    """Everything :func:`run_component` reads, loaded once: the shot table and the panels.

    ``anomaly`` is the active definition (``"q"`` primary, ``"season"``
    sensitivity) and ``population`` the rows tracking measures use
    (``"usable"`` primary, ``"all"`` for the all-chances sensitivity run).
    """

    shots: ShotTable
    frames: Dict[str, pd.DataFrame]
    anomaly: str = "q"
    population: str = "usable"
    _prepared: Dict[str, PreparedPanel] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.anomaly not in ANOMALY_DEFINITIONS:
            raise ValueError(f"Unknown anomaly definition {self.anomaly!r}.")
        if self.population not in POPULATIONS:
            raise ValueError(f"Unknown population {self.population!r}; expected one of {POPULATIONS}.")

    def panel(self, name: str) -> PreparedPanel:
        if name not in self._prepared:
            if name not in self.frames:
                raise KeyError(f"No {name!r} panel was loaded.")
            self._prepared[name] = PreparedPanel(name, self.frames[name], self.shots)
        return self._prepared[name]

    def anomaly_fn(self) -> AnomalyFn:
        return default_anomaly_fn(self.shots, self.anomaly)

    def verify(self) -> None:
        """Check every panel's stored tiers against the shot table (see ``check_stored_tiers``)."""
        flat = flat_anomaly(self.shots, ANOMALY_DEFINITIONS[self.anomaly])
        for name in self.frames:
            self.panel(name).check_stored_tiers(flat, self.anomaly)


def _panel_read_columns(name: str, anomaly: str) -> set:
    wanted = set(PANEL_COLUMNS[name]) | {
        "gameId", "canonical_player_id", "reference_frame", "group", "k",
        USABLE_COLUMNS[name], LINEUP_CONTROL, f"tier_{anomaly}",
    }
    if name == SHOT_PANEL:
        wanted |= {"shotId", "startFrame", "Y_raw", "residual_primary", *ANOMALY_DEFINITIONS.values()}
    return wanted


def build_component_inputs(
    output_dir: Union[str, os.PathLike] = OUTPUT_DIR,
    *,
    panels: Optional[Mapping[str, pd.DataFrame]] = None,
    shots: Optional[ShotTable] = None,
    anomaly: str = "q",
    population: str = "usable",
    panel_names: Sequence[str] = PANELS,
    verify: bool = True,
) -> ComponentInputs:
    """Load the panels and the shot table once for every component.

    ``panels`` defaults to the panel CSVs written in ``output_dir``
    (``scenarios.registry_check.PANEL_FILES``), reading only the columns the
    models, groups and checks use. ``shots`` defaults to
    ``ShotTable(shot panel)``: the shot panel carries the hotness stage make
    indicator, residual and both expected probabilities. With ``verify`` the
    stored ``tier_<anomaly>`` of every panel must equal the tier recomputed
    from ``shots`` at the row's ``(group, k)``, which checks that the panels'
    group indices refer to this shot table.
    """
    if panels is None:
        loaded = {}
        for name in panel_names:
            path = os.path.join(os.fspath(output_dir), PANEL_FILES[name])
            if not os.path.exists(path):
                raise FileNotFoundError(f"Panel file {path} is missing; write the scenario stage panels first.")
            wanted = _panel_read_columns(name, anomaly)
            loaded[name] = pd.read_csv(path, usecols=lambda c, w=wanted: c in w, low_memory=False)
        panels = loaded
    frames = {name: frame for name, frame in panels.items()}
    if shots is None:
        if SHOT_PANEL not in frames:
            raise ValueError("A shot table or a shot panel is needed to build the shot table.")
        shots = ShotTable(frames[SHOT_PANEL])
    inputs = ComponentInputs(shots=shots, frames=frames, anomaly=anomaly, population=population)
    if verify:
        inputs.verify()
    return inputs


# --------------------------------------------------------------------------
# One component: rows, design pieces, observed fit and null
# --------------------------------------------------------------------------
@dataclass
class _Plan:
    panel: Panel
    spec: ModelSpec
    rows: np.ndarray                       # prepared-panel rows kept
    flat_index: np.ndarray                 # at rows
    fixed: Dict[str, np.ndarray]           # at rows
    moving: Dict[str, Tuple[np.ndarray, np.ndarray]]  # name -> (shot-aligned values, slot index at rows)
    offset: Optional[np.ndarray]           # log offset at rows
    n_offset_excluded: int

    def materialize(self, perm: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
        cols = dict(self.fixed)
        for name, (values, slots) in self.moving.items():
            cols[name] = values[slots] if perm is None else values[perm[slots]]
        return cols


def _plan(prepared: PreparedPanel, measure: Measure, controls: Tuple[str, ...], population: str) -> _Plan:
    name = prepared.name
    n = prepared.n
    tracking_rows = np.ones(n, dtype=bool)
    if measure.tracking and population == "usable":
        flag = USABLE_COLUMNS[name]
        tracking_rows = prepared.numeric(flag) == 1.0

    outcome = prepared.numeric(measure.name)
    keep = (prepared.group >= 0) & (prepared.k >= MIN_PRIOR_SHOTS_FOR_TIER)
    fixed_columns, moving_columns = [], []
    for column in (measure.name, *controls):
        (moving_columns if prepared.moves(column) else fixed_columns).append(column)

    moving: Dict[str, np.ndarray] = {}
    if prepared.moves(measure.name):
        # A shot attribute: usability moves with the shot, so mask before moving.
        moving[measure.name] = np.where(tracking_rows, outcome, np.nan)
    else:
        keep &= tracking_rows
    for column in fixed_columns:
        keep &= np.isfinite(prepared.numeric(column))
    for column in moving_columns:
        if column not in moving:
            moving[column] = prepared.numeric(column)

    n_offset_excluded = 0
    log_offset = None
    if measure.offset is not None:
        exposure = prepared.numeric(measure.offset)
        undefined = np.isfinite(exposure) & (exposure <= 0)
        n_offset_excluded = int((tracking_rows & undefined).sum())
        keep &= np.isfinite(exposure) & ~undefined
        with np.errstate(divide="ignore", invalid="ignore"):
            log_offset = np.log(exposure)

    rows = np.flatnonzero(keep)
    group = prepared.group[rows]
    panel = Panel(
        name=name,
        shots=prepared.shots,
        group=group,
        k=prepared.k[rows],
        absorb=prepared.player_codes[rows],
        cluster=group,
        factors={f: prepared.codes(f)[rows] for f in measure.factors},
    )
    spec = ModelSpec(measure.name, measure.family, population, tuple(controls), tuple(measure.factors))
    return _Plan(
        panel=panel,
        spec=spec,
        rows=rows,
        flat_index=prepared.flat_index[rows],
        fixed={c: prepared.numeric(c)[rows] for c in fixed_columns},
        moving={c: (values, rows) for c, values in moving.items()},
        offset=None if log_offset is None else log_offset[rows],
        n_offset_excluded=n_offset_excluded,
    )


def _fit(plan: _Plan, cols: Mapping[str, np.ndarray], indicator: np.ndarray, with_covariance: bool) -> Dict:
    return fit_model(
        plan.panel, cols, None, plan.spec,
        with_covariance=with_covariance,
        indicators={INDICATOR: indicator},
        contrast=INDICATOR,
        offset=plan.offset,
    )


def _fitted_rows(plan: _Plan, cols: Mapping[str, np.ndarray], indicator: np.ndarray) -> np.ndarray:
    ok = np.isfinite(indicator)
    for name in (plan.spec.outcome, *plan.spec.covariates):
        ok &= np.isfinite(cols[name])
    return ok


def run_component(
    component: Component,
    panels: Union[ComponentInputs, Mapping[str, pd.DataFrame]],
    shots: Optional[ShotTable] = None,
    anomaly_fn: Optional[AnomalyFn] = None,
    n_permutations: int = 1000,
    seed: int = DEFAULT_SEED,
    progress: Optional[Callable[[int, int], None]] = None,
    *,
    anomaly: Optional[str] = None,
    population: Optional[str] = None,
    measure: Optional[Measure] = None,
    extra_controls: Sequence[str] = (),
    blas_threads: Optional[int] = BLAS_THREADS,
) -> Tuple[ContrastResult, np.ndarray]:
    """Fit one pre-registered component and its within-player-game permutation null.

    ``panels`` is a :class:`ComponentInputs` (from :func:`build_component_inputs`)
    or a mapping of panel name to frame, wrapped with ``shots``.
    ``anomaly_fn(perm)`` returns the flat anomaly layout of
    ``scenarios.anomaly.flat_anomaly`` for a ``ShotTable.draw`` order (``None``:
    the observed order); it defaults to ``flat_anomaly`` with the expected
    probability of ``anomaly`` (default the inputs' definition, ``"q"``).
    ``population`` (``"usable"`` / ``"all"``) selects the rows of tracking
    measures. ``measure`` overrides the registry measure (same name rules)
    and ``extra_controls`` adds controls, e.g. ``("teammate_usage",)`` for
    the mechanism diagnostic's after-lineup-control column. ``blas_threads``
    caps the BLAS threads during the fits (see :data:`BLAS_THREADS`; None
    leaves them alone).

    Draw ``b`` uses the ``b``-th ``shots.draw`` of ``np.random.default_rng(seed)``,
    so every component run with the same seed and shot table sees the same
    permutations and the null draws of different components line up.

    Returns ``(result, draws)``: ``draws`` has one entry per requested draw
    (NaN where the fit failed), or is empty when the component stopped
    before the null (status other than ``"ok"``). ``result.passes`` is False;
    ``scenarios.verdict`` decides it.
    """
    if isinstance(n_permutations, bool) or int(n_permutations) != n_permutations or n_permutations < 1:
        raise ValueError(f"n_permutations must be a positive integer, got {n_permutations!r}.")
    n_permutations = int(n_permutations)
    if isinstance(panels, ComponentInputs):
        inputs = panels
        if shots is not None and shots is not inputs.shots:
            raise ValueError("shots differs from the ComponentInputs shot table.")
    else:
        if shots is None:
            raise ValueError("run_component needs a shot table when panels is a mapping.")
        inputs = ComponentInputs(shots=shots, frames=dict(panels),
                                 anomaly=anomaly or "q", population=population or "usable")
    shots = inputs.shots
    anomaly = anomaly or inputs.anomaly
    population = population or inputs.population
    if population not in POPULATIONS:
        raise ValueError(f"Unknown population {population!r}; expected one of {POPULATIONS}.")
    if anomaly_fn is None:
        anomaly_fn = default_anomaly_fn(shots, anomaly)
    measure = measure or MEASURE_REGISTRY[component.measure]
    if measure.name != component.measure:
        raise ValueError(f"measure {measure.name!r} is not the component's measure {component.measure!r}.")
    controls = tuple(measure.controls) + tuple(c for c in extra_controls if c not in measure.controls)

    result = ContrastResult(
        component=component.id, status="not_fit", scale=SCALES[measure.family],
        margin=float(measure.margin), n_permutations_requested=n_permutations,
        scenario=component.scenario, role=component.role, primary=component.primary,
        measure=measure.name, panel=measure.panel, family=measure.family,
        comparison=component.comparison, baseline=component.baseline,
        direction=component.direction,
        population=population if measure.tracking else "all",
        anomaly=anomaly, controls=",".join(controls),
    )
    plan = _plan(inputs.panel(measure.panel), measure, controls, population)
    result.n_offset_excluded = plan.n_offset_excluded
    with _blas_limit(blas_threads):
        return _fit_component(component, plan, result, shots, anomaly_fn, n_permutations, seed, progress)


def _fit_component(
    component: Component,
    plan: _Plan,
    result: ContrastResult,
    shots: ShotTable,
    anomaly_fn: AnomalyFn,
    n_permutations: int,
    seed: int,
    progress: Optional[Callable[[int, int], None]],
) -> Tuple[ContrastResult, np.ndarray]:
    """Observed fit, null draws and statistics of :func:`run_component`."""
    empty = np.empty(0)

    # Observed fit.
    observed_rows = anomaly_at(anomaly_fn(None), plan.flat_index)
    indicator = group_indicator(component, observed_rows)
    cols = plan.materialize(None)
    fitted = _fitted_rows(plan, cols, indicator)
    result.comparison_n = int(np.sum(fitted & (indicator == 1.0)))
    result.baseline_n = int(np.sum(fitted & (indicator == 0.0)))
    result.n = int(fitted.sum())
    if min(result.comparison_n, result.baseline_n) < MIN_GROUP_ROWS:
        result.status = INSUFFICIENT_ROWS
        return result, empty
    fit = _fit(plan, cols, indicator, with_covariance=True)
    result.n = int(fit["n"])
    counts = fit.get("indicator_counts", {})
    result.comparison_n = int(counts.get(INDICATOR, result.comparison_n))
    result.baseline_n = result.n - result.comparison_n
    if fit["status"] != OK:
        result.status = fit["status"]
        return result, empty
    result.observed = float(fit["statistic"])
    result.observed_se = float(fit["cluster_robust_se"])

    # Null draws.
    draws = np.full(n_permutations, np.nan)
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    for b in range(n_permutations):
        perm = shots.draw(rng)
        rows = anomaly_at(anomaly_fn(perm), plan.flat_index)
        draw = _fit(plan, plan.materialize(perm), group_indicator(component, rows), with_covariance=False)
        if draw["status"] == OK:
            draws[b] = draw["statistic"]
        if progress and ((b + 1) % 25 == 0 or b + 1 == n_permutations):
            progress(b + 1, n_permutations)
    result.seconds_per_draw = (time.perf_counter() - start) / n_permutations

    summary = null_statistics(result.observed, draws, result.margin)
    for key, value in summary.items():
        setattr(result, key, value)
    result.status = OK if summary["n_permutations"] >= 2 else INSUFFICIENT_NULL
    return result, draws


def run_components(
    components: Iterable[Component],
    inputs: ComponentInputs,
    n_permutations: int = 1000,
    seed: int = DEFAULT_SEED,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """:func:`run_component` for each component with one seed.

    Returns the :func:`results_table` and the null draws, one column per
    component id and one row per draw (all NaN for a component that stopped
    before the null), so row ``b`` is the same permutation in every column.
    """
    results, columns = [], {}
    for component in components:
        hook = (lambda done, total, _id=component.id: progress(_id, done, total)) if progress else None
        result, draws = run_component(component, inputs, None, None, n_permutations, seed, hook)
        results.append(result)
        columns[component.id] = draws if draws.size else np.full(n_permutations, np.nan)
    return results_table(results), pd.DataFrame(columns, index=pd.RangeIndex(n_permutations, name="draw"))

"""Permutation inference for the permutation stage.

Why this exists
---------------
Permutation stage regresses shot characteristics on hotness measures that are built
from the same player-game's earlier make/miss results, with player
fixed effects. In short sequences (about 7 shots per player-game) that
construction is biased even when nothing depends on streaks: a run of makes
early in a sequence leaves fewer makes for the remaining shots. Wald tests
ignore the bias, so p-values are wrong.

Null hypothesis and procedure
-----------------------------
Within each player-game, whole shots (outcome, residual and every shot
characteristic) are exchangeable across that player-game's shot slots.
Slot attributes (period, quarter third, minutes played, player ability,
possession-structure flags) stay where they are. For each of B random
re-orderings the hotness exposures (and sequence-derived outcomes such as
"assigned defender changed") are recomputed from the permuted order, and
every model is refit with the identical estimator. The null distribution of
each coefficient therefore includes the estimator's built-in bias.

Reported per model: observed coefficient, null mean (the bias), bias-corrected
estimate (observed - null mean), null SD, a rank-based two-sided p-value
(same convention as the make-vs-miss stage) and a CI of corrected estimate +/- 1.96 null SD.

Limitation: exchangeability also removes real serial dependence in shot
characteristics (e.g. consecutive shots from similar spots). The null does not
reproduce that structure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from make_miss.inference import summarize_null

from .exposures import HOTNESS_MEASURES, exposures_for_groups
from .glm import fit_absorbed_glm

SHOT_SORT = ["gameId", "canonical_player_id", "startFrame"]
RIDGE = {"gaussian": 0.0, "binomial": 0.01, "poisson": 0.01}
Z95 = 1.959963984540054


class ShotTable:
    """Shots sorted by (game, player, time) with player-game group structure."""

    def __init__(self, df: pd.DataFrame):
        d = df.sort_values(SHOT_SORT, kind="mergesort").reset_index(drop=True)
        self.frame = d
        self.n = len(d)
        grouped = d.groupby(["gameId", "canonical_player_id"], sort=False)
        items = list(grouped.indices.items())
        self.keys = [(int(k[0]), int(k[1])) for k, _ in items]
        self.groups = [np.asarray(ix, dtype=int) for _, ix in items]
        self.group_index = {key: i for i, key in enumerate(self.keys)}
        self.y = d["Y_raw"].to_numpy(float)
        self.resid = d["residual_primary"].to_numpy(float)
        lengths = np.array([len(ix) + 1 for ix in self.groups])
        self.offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int)
        self.group_of = np.empty(self.n, dtype=int)
        self.slot = np.empty(self.n, dtype=int)
        for g, ix in enumerate(self.groups):
            self.group_of[ix] = g
            self.slot[ix] = np.arange(len(ix))

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        """Random within-player-game re-ordering: slot -> source shot position."""
        perm = np.arange(self.n)
        for ix in self.groups:
            perm[ix] = rng.permutation(ix)
        return perm

    def flat_exposures(self, perm: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        y, resid = self.y, self.resid
        if perm is not None:
            y, resid = y[perm], resid[perm]
        return exposures_for_groups(y, resid, self.groups)


@dataclass
class Panel:
    """Rows to model plus how each column behaves under permutation."""

    name: str
    shots: ShotTable
    group: np.ndarray                 # row -> player-game index (-1: no shots)
    k: np.ndarray                     # row -> number of that player's shots before it
    absorb: np.ndarray                # absorbed factor codes (player)
    cluster: np.ndarray               # cluster codes (player-game)
    fixed: Dict[str, np.ndarray] = field(default_factory=dict)    # never moves
    factors: Dict[str, np.ndarray] = field(default_factory=dict)  # int codes, never move
    moving: Dict[str, np.ndarray] = field(default_factory=dict)   # shot attributes (shot-aligned rows only)
    derived: Dict[str, Callable[[Dict[str, np.ndarray]], np.ndarray]] = field(default_factory=dict)

    def __post_init__(self):
        valid = self.group >= 0
        self.flat_index = np.where(valid, self.shots.offsets[np.where(valid, self.group, 0)] + self.k, -1)
        if self.moving:
            for name, values in self.moving.items():
                if len(values) != self.shots.n:
                    raise ValueError(f"moving column {name!r} must be aligned with the shot table")

    def materialize(self, perm: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
        cols = dict(self.fixed)
        for name, values in self.moving.items():
            cols[name] = values if perm is None else values[perm]
        for name, fn in self.derived.items():
            cols[name] = fn(cols)
        return cols

    def exposures(self, flat: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        valid = self.flat_index >= 0
        out = {}
        for name in HOTNESS_MEASURES:
            values = np.full(len(self.group), np.nan)
            values[valid] = flat[name][self.flat_index[valid]]
            out[name] = values
        return out


@dataclass(frozen=True)
class ModelSpec:
    outcome: str
    family: str
    specification: str
    covariates: Tuple[str, ...]       # continuous controls (fixed or moving columns)
    factors: Tuple[str, ...]          # categorical controls


def _codes(values: np.ndarray) -> np.ndarray:
    return np.unique(values, return_inverse=True)[1]


def _within(x: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Subtract the mean of each absorbed level (unweighted)."""
    levels = int(codes.max()) + 1
    counts = np.bincount(codes, minlength=levels).astype(float)
    sums = np.zeros((levels, x.shape[1]))
    np.add.at(sums, codes, x)
    return x - (sums / counts[:, None])[codes]


def _contrast_identified(x: np.ndarray, absorb: np.ndarray, j: int) -> bool:
    """True when column ``j`` is not a combination of the absorbed factor and
    the other dense columns (checked on the within-level demeaned design)."""
    xt = _within(x, absorb)
    target = xt[:, j]
    scale = float(np.linalg.norm(x[:, j]))
    if scale <= 0:
        return False
    others = np.delete(xt, j, axis=1)
    if others.shape[1]:
        coef = np.linalg.lstsq(others, target, rcond=None)[0]
        target = target - others @ coef
    return float(np.linalg.norm(target)) > 1e-8 * scale


def fit_model(
    panel: Panel,
    cols: Dict[str, np.ndarray],
    exposure: Optional[np.ndarray] = None,
    spec: Optional[ModelSpec] = None,
    *,
    with_covariance: bool = False,
    indicators: Optional[Dict[str, np.ndarray]] = None,
    contrast: Optional[str] = None,
    offset: Optional[np.ndarray] = None,
) -> Dict:
    """Fit one model.

    Exposure call (Permutation stage, unchanged): the coefficient is per 1 SD of the
    exposure. With ``indicators=None``, ``contrast=None`` and ``offset=None``
    the result is identical to the original single-exposure implementation.

    Contrast call (Scenario stage): ``indicators`` maps names to row-aligned 0/1
    arrays that enter the design unscaled (controls are still standardised,
    factors still enter as dummies, the player effect is still absorbed). The
    reported ``statistic`` is the coefficient on ``indicators[contrast]``, in
    outcome-SD units for gaussian and on the log-odds / log-rate scale for
    binomial / poisson, with its cluster-robust (player-game) SE in
    ``cluster_robust_se``. The omitted category is the baseline.

    Row selection: rows where any indicator is NaN are dropped, exactly like
    rows with a non-finite outcome, exposure or control. A caller that wants
    "comparison vs baseline" codes the comparison indicator 1, the baseline 0
    and rows in neither group NaN; no separate row mask is needed. Finite
    indicator values other than 0/1 raise ``ValueError``.

    ``offset`` (row-aligned, e.g. log open seconds) is added to the linear
    predictor through ``fit_absorbed_glm(..., offset=...)``. Rows with a
    non-finite offset are dropped; their count (among rows otherwise usable)
    is returned as ``n_offset_excluded``. An optional ``exposure`` may be
    combined with indicators; it then enters standardised like a control.

    Degenerate inputs never raise: an indicator that is constant on the
    fitted rows gives status ``"constant_indicator"``, and a contrast column
    that is collinear with the absorbed player effect and the other columns
    gives ``"contrast_not_identified"``; ``statistic`` is NaN in both cases.
    """
    if spec is None:
        raise ValueError("fit_model requires a ModelSpec")
    if indicators is None:
        if contrast is not None:
            raise ValueError("contrast given without indicators")
        if exposure is None:
            raise ValueError("fit_model requires an exposure or indicators")
    else:
        if not indicators:
            raise ValueError("indicators must name at least one column")
        if contrast not in indicators:
            raise ValueError(f"contrast {contrast!r} is not one of the indicators {list(indicators)}")
    contrast_mode = indicators is not None

    y = np.asarray(cols[spec.outcome], dtype=float)
    if exposure is not None:
        mask = np.isfinite(y) & np.isfinite(exposure)
    else:
        mask = np.isfinite(y)
    continuous = []
    for name in spec.covariates:
        values = np.asarray(cols[name], dtype=float)
        mask &= np.isfinite(values)
        continuous.append(values)
    flags: Dict[str, np.ndarray] = {}
    if contrast_mode:
        for name, values in indicators.items():
            values = np.asarray(values, dtype=float)
            if values.shape != y.shape:
                raise ValueError(f"indicator {name!r} has shape {values.shape}, expected {y.shape}")
            finite = np.isfinite(values)
            if not np.all((values[finite] == 0.0) | (values[finite] == 1.0)):
                raise ValueError(f"indicator {name!r} must be 0/1 (NaN marks rows to drop)")
            mask &= finite
            flags[name] = values
    n_offset_excluded = 0
    if offset is not None:
        offset = np.asarray(offset, dtype=float)
        if offset.shape != y.shape:
            raise ValueError(f"offset has shape {offset.shape}, expected {y.shape}")
        offset_ok = np.isfinite(offset)
        n_offset_excluded = int((mask & ~offset_ok).sum())
        mask &= offset_ok
    n = int(mask.sum())
    result = {
        "outcome": spec.outcome, "family": spec.family, "specification": spec.specification,
        "n": n, "status": "not_fit", "statistic": np.nan, "estimate_per_exposure_sd": np.nan,
        "exposure_sd": np.nan, "outcome_sd": np.nan, "cluster_robust_se": np.nan,
        "n_player_game_clusters": 0,
    }
    if contrast_mode:
        result.update({
            "contrast": contrast,
            "contrast_coefficient": np.nan,   # raw coefficient (outcome units / log scale)
            "contrast_estimate": np.nan,      # same value as "statistic"
            "contrast_se": np.nan,            # same value as "cluster_robust_se"
            "indicator_counts": {name: int(np.sum(v[mask] == 1.0)) for name, v in flags.items()},
        })
    if offset is not None:
        result["n_offset_excluded"] = n_offset_excluded
    if n < 20:
        result["status"] = "insufficient_rows"
        return result
    ym = y[mask]
    if spec.family == "binomial" and len(np.unique(ym)) < 2:
        result["status"] = "single_outcome_class"
        return result

    columns = []
    z_sd = np.nan
    if exposure is not None:
        z = exposure[mask]
        z_sd = float(z.std())
        if z_sd <= 0:
            result["status"] = "constant_exposure"
            return result
        columns.append((z - z.mean()) / z_sd)
    contrast_col = -1
    for name, values in flags.items():
        v = values[mask]
        if v.min() == v.max():
            result["status"] = "constant_indicator"
            return result
        if name == contrast:
            contrast_col = len(columns)
        columns.append(v)
    for values in continuous:
        v = values[mask]
        s = float(v.std())
        if s > 0:
            columns.append((v - v.mean()) / s)
    for name in spec.factors:
        codes = panel.factors[name][mask]
        counts = np.bincount(codes)
        reference = int(counts.argmax())
        for level in np.nonzero(counts)[0]:
            if level != reference:
                columns.append((codes == level).astype(float))
    x = np.column_stack(columns)
    absorb = _codes(panel.absorb[mask])
    cluster = _codes(panel.cluster[mask])
    if len(np.unique(cluster)) < 2:
        result["status"] = "insufficient_clusters"
        return result
    if contrast_mode and not _contrast_identified(x, absorb, contrast_col):
        result["status"] = "contrast_not_identified"
        return result

    glm_kwargs = {}
    if offset is not None:
        glm_kwargs["offset"] = offset[mask]
    fit = fit_absorbed_glm(
        ym, x, absorb, spec.family, RIDGE[spec.family],
        clusters=cluster if with_covariance else None,
        **glm_kwargs,
    )
    if not fit["converged"]:
        result["status"] = "not_converged"
        return result
    j = contrast_col if contrast_mode else 0
    beta = float(fit["beta"][j])
    y_sd = float(ym.std())
    result.update({
        "status": "ok",
        "estimate_per_exposure_sd": float(fit["beta"][0]) if exposure is not None else np.nan,
        "exposure_sd": z_sd,
        "outcome_sd": y_sd if spec.family == "gaussian" else np.nan,
        "n_player_game_clusters": int(len(np.unique(cluster))),
    })
    scale = y_sd if spec.family == "gaussian" else 1.0
    if spec.family == "gaussian" and y_sd <= 0:
        result["status"] = "constant_outcome"
        return result
    result["statistic"] = beta / scale
    if with_covariance:
        result["cluster_robust_se"] = float(np.sqrt(max(fit["cov_dense"][j, j], 0.0))) / scale
    if contrast_mode:
        result["contrast_coefficient"] = beta
        result["contrast_estimate"] = result["statistic"]
        result["contrast_se"] = result["cluster_robust_se"]
    return result


def _model_grid(specs: Sequence[ModelSpec], exposures: Sequence[str]):
    return [(spec, exposure) for spec in specs for exposure in exposures]


def run_permutation_inference(
    panel: Panel,
    specs: Sequence[ModelSpec],
    n_permutations: int,
    seed: int,
    exposures: Sequence[str] = tuple(HOTNESS_MEASURES),
    progress: Optional[Callable[[int, int], None]] = None,
    return_null: bool = False,
):
    """Observed fit plus within-player-game permutation null for every model.

    Returns the estimate table. With ``return_null=True`` returns
    ``(table, draws)`` where ``draws`` has one column per model, named
    ``panel|outcome|specification|exposure``, and one row per permutation.
    """
    grid = _model_grid(specs, exposures)
    observed_exposures = panel.exposures(panel.shots.flat_exposures(None))
    observed_cols = panel.materialize(None)
    observed = [
        fit_model(panel, observed_cols, observed_exposures[e], spec, with_covariance=True)
        for spec, e in grid
    ]
    null = np.full((n_permutations, len(grid)), np.nan)
    rng = np.random.default_rng(seed)
    for b in range(n_permutations):
        perm = panel.shots.draw(rng)
        cols = panel.materialize(perm)
        exposed = panel.exposures(panel.shots.flat_exposures(perm))
        for j, (spec, e) in enumerate(grid):
            null[b, j] = fit_model(panel, cols, exposed[e], spec)["statistic"]
        if progress and (b + 1) % 25 == 0:
            progress(b + 1, n_permutations)

    rows = []
    for j, ((spec, e), obs) in enumerate(zip(grid, observed)):
        row = dict(obs)
        row["exposure"] = e
        row["panel"] = panel.name
        row["n_permutations"] = 0
        if obs["status"] == "ok":
            draws = null[:, j]
            summary = summarize_null(obs["statistic"], draws)
            corrected = obs["statistic"] - summary["null_mean"]
            row.update({
                "n_permutations": summary["n_permutations"],
                "null_mean": summary["null_mean"],
                "null_sd": summary["null_sd"],
                "bias_corrected_statistic": corrected,
                "ci95_lo": corrected - Z95 * summary["null_sd"],
                "ci95_hi": corrected + Z95 * summary["null_sd"],
                "p_value_permutation": summary["empirical_p_value_rank_based"],
                "p_value_permutation_abs": summary["empirical_p_value_two_sided"],
                "z_vs_null": summary["z_like_score"],
            })
            se = obs["cluster_robust_se"]
            row["p_value_wald_reference"] = (
                float(2 * _norm_sf(abs(obs["statistic"] / se))) if se and se > 0 else np.nan
            )
        rows.append(row)
    out = add_bh(pd.DataFrame(rows))
    if not return_null:
        return out
    names = [null_column(panel.name, spec.outcome, spec.specification, e) for spec, e in grid]
    return out, pd.DataFrame(null, columns=names)


def null_column(panel: str, outcome: str, specification: str, exposure: str) -> str:
    return f"{panel}|{outcome}|{specification}|{exposure}"


def _norm_sf(x: float) -> float:
    from scipy import stats
    return float(stats.norm.sf(x))


def add_bh(estimates: pd.DataFrame, group_cols: Sequence[str] = ("panel", "outcome", "specification")) -> pd.DataFrame:
    """Benjamini-Hochberg across the hotness measures within outcome/spec."""
    out = estimates.copy()
    out["p_value_bh"] = np.nan
    ok = out["status"] == "ok"
    for _, index in out[ok].groupby(list(group_cols), sort=False).groups.items():
        p = out.loc[index, "p_value_permutation"].to_numpy(float)
        order = np.argsort(p)
        ranks = np.arange(1, len(p) + 1)
        adjusted = np.minimum.accumulate((p[order] * len(p) / ranks)[::-1])[::-1]
        q = np.empty_like(adjusted)
        q[order] = np.clip(adjusted, 0, 1)
        out.loc[index, "p_value_bh"] = q
    return out

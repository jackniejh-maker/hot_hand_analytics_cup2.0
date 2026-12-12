"""Power and MDE analysis for the headline hot-hand tests.

The design is resumable: every completed replication is appended to
``power_results.csv``. Seeds are derived from (test, effect *value*,
replication), never from grid positions, so editing a grid does not change the
seed of an existing cell.

Detection criteria (both are reported for every test)
-----------------------------------------------------
``unadjusted``
    Directional one-sided permutation p <= 0.05 (scenario and shot-selection tests), or the
    two-sided rank p <= 0.05 for the make-vs-miss stage primary test, which is two-sided.
``component Holm`` (headline)
    Scenario stage: Holm over the *directional* primary components (``increase`` /
    ``decrease``), applied inside every simulated dataset. ``no_change`` and
    ``not_lower`` components cannot be supported at this sample size and are
    left out of the power family. Components not fitted in a single-scenario
    dataset count as p = 1, so the Holm multiplier is always the full family size
    (the other scenarios are null in that dataset). This is a power criterion,
    not the frozen verdict rule. The headline uses normal-approximation p-values
    ``z = estimate / null_sd``, which have no permutation floor; a
    permutation-p version (``component_holm_perm``) is reported only when
    ``m / (B + 1) <= 0.05``.
    Make-vs-miss stage: the primary is a confirmatory singleton (Holm = unadjusted); the
    four rolling statistics form one exploratory Holm family.
    Shot-selection stage: Bonferroni over the six registered models, which equals Holm's
    multiplier for the single planted (smallest-p) test.
``verdict rule`` (``scenario_holm_detected``, only with ``--joint-verdict``)
    The frozen scenario stage rule (all scenario components pass inside the
    6-scenario Holm family). Reported for reference.

Mechanism analysis reports how often the four-column pattern attributes the
planted mechanism, not per-column p-values.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binom, norm

from scenarios.contrasts import run_component, run_components
from scenarios.simulate import SimulationError, plant_mechanism, plant_scenario, real_structure, simulate_null
from scenarios.spec import COMPONENTS, MEASURE_REGISTRY
from scenarios.verdict import evaluate, mechanism_components
from make_miss.data import PermutationData, build_permutation_data, load_hotness_dataset
from make_miss.inference import summarize_null
from make_miss.permute import (
    compute_primary_and_adjusted,
    compute_rolling_secondary_stats,
    generate_permutations,
)
from selection import shot_selection as selection
from permutation.permutation import ShotTable, fit_model
from scenarios.anomaly import ANOMALY_DEFINITIONS, anomaly_at, flat_anomaly


DEFAULT_OUTPUT_DIR = "output/power"
MASTER_SEED = 490_003
ALPHA = 0.05
TARGET_POWER = 0.80
# Planted shifts on the model scale: outcome SDs (gaussian) or log-odds / log-rate.
# 0.0 doubles as a type-I check that uses the same seeding machinery.
SCENARIOS_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
# Conditional make-rate contrast; symmetric because the primary test is two-sided.
MAKE_MISS_GRID = (0.0, -0.02, 0.02, -0.04, 0.04, -0.06, 0.06, -0.08, 0.08, -0.10, 0.10)
# Log-odds per SD of hotness; the observed pull-up / drive effects are about 0.4.
SELECTION_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0)
SELECTION_FAMILY_SIZE = 6
MAKE_MISS_PRIMARY = "stage5.previous_make_vs_miss"
MAKE_MISS_ROLLING = ("prior3", "prior5", "prior7", "ewma")
MECHANISM_KEYS = ("access", "off_ball_pressure", "passes_per_open_second", "access_after_lineup")
MECHANISM_ROW_KEYS = MECHANISM_KEYS + ("attribution",)
MECHANISM_ORDER = ("restriction", "teammate_choice", "fewer_opportunities")
MECHANISM_TIERS = ("moderate", "far")
# ASSUMED signatures, copied from the readings the original worker expected.
# Check them against the registered diagnostic in scenarios before trusting the
# attribution rate (in particular access_after_lineup for fewer_opportunities).
MECHANISM_SIGNATURES: dict[str, dict[str, str]] = {
    "restriction": {"access": "decrease", "off_ball_pressure": "increase",
                    "passes_per_open_second": "no_change", "access_after_lineup": "decrease"},
    "teammate_choice": {"access": "decrease", "off_ball_pressure": "no_change",
                        "passes_per_open_second": "decrease", "access_after_lineup": "decrease"},
    "fewer_opportunities": {"access": "decrease", "off_ball_pressure": "no_change",
                            "passes_per_open_second": "no_change", "access_after_lineup": "decrease"},
}
SCENARIOS_POWER_SCENARIOS = ("B", "C", "D", "E", "F")
PRIMARY_COMPONENTS = tuple(component for component in COMPONENTS if component.primary)
SUPPORTED_DIRECTIONS = ("increase", "decrease")
DIRECTIONAL_COMPONENTS = tuple(c for c in PRIMARY_COMPONENTS if c.direction in SUPPORTED_DIRECTIONS)
HOLM_FAMILY_SIZE = max(1, len(DIRECTIONAL_COMPONENTS))
SELECTION_COMPONENTS = ("drive_to_shot", "dribble_pull_up")
# Analytic 80%-power MDE = (z_alpha + z_power) * null_sd, matched to each test's criterion.
ANALYTIC_Z_ONE_SIDED = float(norm.ppf(1 - ALPHA) + norm.ppf(TARGET_POWER))
ANALYTIC_Z_TWO_SIDED = float(norm.ppf(1 - ALPHA / 2) + norm.ppf(TARGET_POWER))
# A test is "identifiable" when fewer than this share of datasets fail to fit at its MDE.
IDENTIFIABLE_MAX_UNIDENTIFIED_RATE = 0.40
_WORKER_STATE: dict[str, Any] = {}

POWER_RESULT_COLUMNS = (
    "analysis", "test_id", "scenario", "tier", "effect_size", "planted_effect",
    "replication", "seed", "status", "error", "n_permutations",
    "support_p", "unadjusted_p", "normal_p",
    "estimate", "null_mean", "null_sd", "recovered_estimate", "recovery_ratio",
    "unadjusted_detected",
    "component_holm_p", "component_holm_detected",
    "component_holm_perm_p", "component_holm_perm_detected",
    "scenario_p_holm", "scenario_holm_detected", "contradiction_p_holm",
    "null_two_sided_reject", "scenario_family_false_positive",
    "contradiction_family_false_positive",
    "holm_family_false_positive", "holm_perm_family_false_positive",
    "reading", "expected_reading", "attributed_mechanism",
)

_NAN = math.nan
TABLE_DEFAULTS: dict[str, Any] = {
    "test_id": "", "family": "", "direction": "", "status": "",
    "observed_effect_model": _NAN, "observed_ci_low_model": _NAN, "observed_ci_high_model": _NAN,
    "observed_recovered_model": _NAN, "recovery_ratio_mean": _NAN, "observed_deattenuated_model": _NAN,
    "null_sd_model": _NAN, "analytic_z": _NAN,
    "mde_analytic_model": _NAN, "mde_analytic_natural": _NAN, "natural_unit": "",
    "mde_unadjusted_80_model": _NAN, "mde_unadjusted_80_natural": _NAN, "mde_unadjusted_80_status": "not_run",
    "mde_family_80_model": _NAN, "mde_family_80_natural": _NAN, "mde_family_80_status": "not_run",
    "mde_family_perm_80_model": _NAN, "mde_family_perm_80_natural": _NAN,
    "mde_family_perm_80_status": "not_run",
    "mde_neg_80_model": _NAN, "mde_pos_80_model": _NAN,
    "max_unidentified_rate": _NAN, "unidentified_rate_at_mde": _NAN, "identifiable": "",
}
_FAMILY_ANALYSIS = {
    "stage46": "stage46_power", "stage5": "stage5_power",
    "stage48": "stage48_power", "mechanism": "mechanism_power",
}


def smoke_configuration() -> dict[str, int]:
    """Small, deterministic settings used by the command-line smoke mode and CI."""
    return {"replications": 5, "permutations": 50, "stage5_permutations": 50}


def _read_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _finite(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def _component_natural_scale(measure: str, structure) -> tuple[str, float]:
    spec = MEASURE_REGISTRY[measure]
    if spec.family == "gaussian":
        calibration = structure.calibration.get(measure, {})
        sd = float(calibration.get("sd", 1.0))
        units = {
            "p_primary": ("percentage points", 100.0),
            "current_residual": ("percentage points", 100.0),
            "denial_share": ("percentage points", 100.0),
            "shot_defender_distance": ("feet", 1.0),
            "touch_defender_distance": ("feet", 1.0),
            "catch_dist_to_hoop": ("feet", 1.0),
            "release_time": ("seconds", 1.0),
        }
        unit, factor = units.get(measure, ("raw outcome units", 1.0))
        return unit, sd * factor
    return ("OR" if spec.family == "binomial" else "IRR"), 1.0

def _seed(master: int, *coordinates: int) -> int:
    sequence = np.random.SeedSequence([master, *coordinates])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _worker_init(context: Mapping[str, Any]) -> None:
    global _WORKER_STATE
    _WORKER_STATE = dict(context)


def _read_completed(path: str) -> set[tuple[str, str, float, int]]:
    if not os.path.exists(path):
        return set()
    frame = pd.read_csv(path, usecols=["analysis", "test_id", "effect_size", "replication"])
    return {
        (str(row.analysis), str(row.test_id), float(row.effect_size), int(row.replication))
        for row in frame.itertuples(index=False)
    }


def _support_p(row: Mapping[str, Any], direction: str) -> float:
    if direction == "increase":
        return float(row["p_increase"])
    if direction == "decrease":
        return float(row["p_decrease"])
    return float(row["support_p"])

def _make_miss_fill_probabilities(pdata: PermutationData) -> np.ndarray:
    fallback = float(np.nanmean(pdata.phat))
    return np.where(pdata.valid_phat, pdata.phat, fallback)


def simulate_serial_outcomes(
    pdata: PermutationData,
    delta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate Bernoulli outcomes with a conditional make-probability shift.

    For shot t after a prior make/miss, p_t is shifted by
    ``delta * (y_(t-1) - p_(t-1))``; thus delta is the conditional
    make-rate contrast before probability clipping.
    """
    if not math.isfinite(delta):
        raise ValueError("delta must be finite.")
    base = _make_miss_fill_probabilities(pdata)
    result = np.empty(pdata.n, dtype=np.float64)
    for start, size in zip(pdata.group_start, pdata.group_size):
        previous_y = math.nan
        previous_p = math.nan
        for index in range(int(start), int(start + size)):
            probability = base[index]
            if math.isfinite(previous_y):
                probability += delta * (previous_y - previous_p)
            probability = float(np.clip(probability, 1e-4, 1 - 1e-4))
            result[index] = float(rng.random() < probability)
            previous_y, previous_p = result[index], base[index]
    return result


def _one_sided_p(observed: float, draws: np.ndarray, direction: int) -> float:
    valid = draws[np.isfinite(draws)]
    if not len(valid):
        return math.nan
    exceed = int(np.sum(valid >= observed)) if direction >= 0 else int(np.sum(valid <= observed))
    return (1 + exceed) / (1 + len(valid))

def _logit_intercept_for_mean(linear_predictor: np.ndarray, target: float) -> float:
    target = float(np.clip(target, 1e-4, 1 - 1e-4))
    low, high = -30.0, 30.0
    for _ in range(60):
        middle = (low + high) / 2
        if float(expit(middle + linear_predictor).mean()) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _plant_selection_flags(
    panel: pd.DataFrame,
    shots: ShotTable,
    outcome: str,
    effect: float,
    direction: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Plant a per-SD log-odds shift while retaining player-game baselines."""
    frame = panel.copy()
    model_panel = selection._make_model_panel(frame, shots)
    observed_flat = flat_anomaly(shots, ANOMALY_DEFINITIONS["q"])
    z = anomaly_at(observed_flat, model_panel.flat_index)["z"]
    valid = np.isfinite(z) & np.isfinite(pd.to_numeric(frame[outcome], errors="coerce").to_numpy(float))
    finite_z = z[valid]
    z_mean = float(finite_z.mean()) if finite_z.size else 0.0
    z_sd = float(finite_z.std()) if finite_z.size else 1.0
    if z_sd <= 0:
        raise ValueError(f"{outcome} selection hotness has zero variance.")
    z_scaled = (z - z_mean) / z_sd
    labels = pd.to_numeric(frame[outcome], errors="coerce").to_numpy(float)
    absorb = model_panel.absorb
    probabilities = np.full(len(frame), np.nan)
    for group_id in np.unique(absorb[valid]):
        mask = valid & (absorb == group_id)
        group_rate = float(np.mean(labels[mask]))
        linear = direction * effect * z_scaled[mask]
        intercept = _logit_intercept_for_mean(linear, group_rate)
        probabilities[mask] = expit(intercept + linear)
    generated = labels.copy()
    generated[valid] = (rng.random(valid.sum()) < probabilities[valid]).astype(float)
    frame[outcome] = generated
    return frame



def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "1.0")
    return bool(value)


def _flag01(series: pd.Series) -> pd.Series:
    """True/False/'True'/1/0 -> 1.0/0.0; anything else (blank, NaN) -> NaN."""
    text = series.astype(str).str.strip().str.lower()
    return text.map({"true": 1.0, "1": 1.0, "1.0": 1.0, "false": 0.0, "0": 0.0, "0.0": 0.0})


def _optional_flag(frame: pd.DataFrame, column: str) -> pd.Series:
    """Read a result flag, defaulting missing columns or older checkpoint rows to False."""
    if column not in frame:
        return pd.Series(False, index=frame.index)
    return _flag01(frame[column])


def _effect_key(effect: float) -> int:
    """Non-negative integer naming an effect value, so seeds survive grid edits."""
    return int(round((float(effect) + 100.0) * 10_000))


def _clip01(value: Any) -> float:
    value = _finite(value)
    return value if math.isnan(value) else min(max(value, 0.0), 1.0)


def _p_or_one(value: Any) -> float:
    """A p-value for Holm: missing or non-finite counts as 1 (cannot be detected)."""
    value = _clip01(value)
    return 1.0 if math.isnan(value) else value


def _holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return {key: adjusted[key] for key in p_values}


def _wilson(successes: float, n: float, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (NaN when n is 0)."""
    if not n or n <= 0 or not math.isfinite(successes):
        return math.nan, math.nan
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(center - half, 0.0), min(center + half, 1.0)


def _normal_p(estimate: Any, null_sd: Any, direction: str) -> float:
    """One-sided normal-approximation p from ``z = estimate / null_sd`` (no permutation floor).

    ``estimate`` is the bias-corrected statistic (observed minus null mean) and
    ``null_sd`` the SD of the permutation null. NaN when either is unusable.
    """
    if direction not in SUPPORTED_DIRECTIONS:
        raise ValueError(f"direction must be one of {SUPPORTED_DIRECTIONS}, got {direction!r}.")
    estimate, null_sd = _finite(estimate), _finite(null_sd)
    if math.isnan(estimate) or math.isnan(null_sd) or null_sd <= 0:
        return math.nan
    z = estimate / null_sd
    return float(norm.sf(z) if direction == "increase" else norm.cdf(z))


def _pava(values: Sequence[float], weights: Sequence[float]) -> np.ndarray:
    """Weighted isotonic (non-decreasing) regression by pool-adjacent-violators."""
    vals: list[float] = []
    wts: list[float] = []
    counts: list[int] = []
    for value, weight in zip(values, weights):
        vals.append(float(value))
        wts.append(float(weight))
        counts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            total = wts[-2] + wts[-1]
            merged = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / total
            merged_count = counts[-2] + counts[-1]
            vals[-2:], wts[-2:], counts[-2:] = [merged], [total], [merged_count]
    out: list[float] = []
    for value, count in zip(vals, counts):
        out.extend([value] * count)
    return np.asarray(out, dtype=float)


@dataclass(frozen=True)
class Mde:
    """An MDE and how to read it.

    ``status``: ``ok`` (interpolated); ``censored_low`` (power already >= target at
    the smallest grid effect, so the MDE is at most ``value``); ``not_reached``
    (power never reaches the target on the grid; ``value`` is NaN); ``no_data``.
    """

    value: float
    status: str


def _interpolated_mde(
    group: pd.DataFrame,
    power_column: str = "power_unadjusted",
    level: float = TARGET_POWER,
    weight_column: str = "replications",
    effect_column: str = "effect_size",
) -> Mde:
    """Smallest planted effect with power >= ``level``.

    Power is first made monotone with weighted isotonic regression (first-crossing
    on a noisy curve is biased low), then interpolated between grid points.
    Effect-zero rows are ignored: they measure the false-positive rate.
    """
    if power_column not in group.columns or group.empty:
        return Mde(math.nan, "no_data")
    frame = pd.DataFrame({
        "e": pd.to_numeric(group[effect_column], errors="coerce"),
        "p": pd.to_numeric(group[power_column], errors="coerce"),
        "w": (pd.to_numeric(group[weight_column], errors="coerce").fillna(1.0)
              if weight_column in group.columns else 1.0),
    }).dropna(subset=["e", "p"])
    frame = frame[frame["e"] > 0].sort_values("e")
    if frame.empty:
        return Mde(math.nan, "no_data")
    effects = frame["e"].to_numpy(float)
    smooth = _pava(frame["p"].to_numpy(float), frame["w"].to_numpy(float).clip(min=1e-9))
    reached = np.flatnonzero(smooth >= level)
    if reached.size == 0:
        return Mde(math.nan, "not_reached")
    first = int(reached[0])
    if first == 0:
        return Mde(float(effects[0]), "censored_low")
    lo_e, hi_e = effects[first - 1], effects[first]
    lo_p, hi_p = smooth[first - 1], smooth[first]
    if hi_p == lo_p:
        return Mde(float(hi_e), "ok")
    return Mde(float(lo_e + (level - lo_p) * (hi_e - lo_e) / (hi_p - lo_p)), "ok")


def _blank_row(**overrides: Any) -> dict[str, Any]:
    row = dict(TABLE_DEFAULTS)
    row.update(overrides)
    return row


def analytic_mde_table(
    output_dir: str = DEFAULT_OUTPUT_DIR,
    *,
    scenarios_dir: str = "output/scenarios",
    make_miss_dir: str = "output/make_miss",
    selection_dir: str = "output/selection",
    structure=None,
) -> pd.DataFrame:
    """Free analytic MDE bounds from the saved real runs (phase 0).

    ``MDE = (z_alpha + z_power) * null_sd`` with the z that matches each test's
    criterion: one-sided for the directional scenario stage / 4.8 tests (2.49),
    two-sided for the make-vs-miss stage (2.80). It ignores attenuation, so it is a lower bound
    on the planted-scale MDE. Missing sources are skipped with a warning.
    """
    os.makedirs(output_dir, exist_ok=True)
    rows: list[dict[str, Any]] = []

    path46 = os.path.join(scenarios_dir, "component_estimates.csv")
    if os.path.isfile(path46):
        if structure is None:
            structure = real_structure(scenarios_dir)
        for _, result in pd.read_csv(path46).iterrows():
            if not _truthy(result["primary"]):
                continue
            direction = str(result["direction"])
            directional = direction in SUPPORTED_DIRECTIONS
            unit, conversion = _component_natural_scale(str(result["measure"]), structure)
            null_sd = _finite(result.get("null_sd"))
            ok = str(result["status"]) == "ok" and not math.isnan(null_sd) and directional
            mde = ANALYTIC_Z_ONE_SIDED * null_sd if ok else math.nan
            sign = {"increase": 1.0, "decrease": -1.0}.get(direction, math.nan)
            estimate = _finite(result.get("estimate"))
            if unit in ("OR", "IRR"):
                natural = math.exp(sign * mde) if ok else math.nan
            else:
                natural = mde * conversion if ok else math.nan
            rows.append(_blank_row(
                test_id=str(result["component"]), family="stage46", direction=direction,
                status=str(result["status"]), observed_effect_model=estimate,
                observed_ci_low_model=_finite(result.get("ci_low")),
                observed_ci_high_model=_finite(result.get("ci_high")),
                observed_recovered_model=estimate * sign if directional else math.nan,
                null_sd_model=null_sd, analytic_z=ANALYTIC_Z_ONE_SIDED if directional else math.nan,
                mde_analytic_model=mde, mde_analytic_natural=natural, natural_unit=unit,
            ))
    else:
        warnings.warn(f"{path46} not found; scenario rows skipped.")

    path5 = os.path.join(make_miss_dir, "stage5_summary.json")
    if os.path.isfile(path5):
        primary = _read_json(path5)["primary"]
        null_sd = _finite(primary.get("null_sd"))
        observed = _finite(primary.get("observed"))
        mde = ANALYTIC_Z_TWO_SIDED * null_sd
        rows.append(_blank_row(
            test_id=MAKE_MISS_PRIMARY, family="stage5", direction="two_sided", status="ok",
            observed_effect_model=observed,
            observed_recovered_model=observed - _finite(primary.get("null_mean")),
            null_sd_model=null_sd, analytic_z=ANALYTIC_Z_TWO_SIDED,
            mde_analytic_model=mde, mde_analytic_natural=mde * 100.0, natural_unit="percentage points",
        ))
    else:
        warnings.warn(f"{path5} not found; make-vs-miss row skipped.")

    path48 = os.path.join(selection_dir, "shot_selection_estimates.csv")
    if os.path.isfile(path48):
        for _, result in pd.read_csv(path48).iterrows():
            if result["model"] not in SELECTION_COMPONENTS:
                continue
            null_sd = _finite(result["null_sd"])
            mde = ANALYTIC_Z_ONE_SIDED * null_sd
            sign = -1.0 if result["model"] == "drive_to_shot" else 1.0
            observed = _finite(result["bias_corrected_estimate"])
            rows.append(_blank_row(
                test_id=f"stage48.{result['model']}", family="stage48",
                direction="observed_direction", status=str(result["status"]),
                observed_effect_model=observed,
                observed_ci_low_model=_finite(result["ci95_low"]),
                observed_ci_high_model=_finite(result["ci95_high"]),
                observed_recovered_model=abs(observed),
                null_sd_model=null_sd, analytic_z=ANALYTIC_Z_ONE_SIDED,
                mde_analytic_model=mde, mde_analytic_natural=math.exp(sign * mde), natural_unit="OR",
            ))
    else:
        warnings.warn(f"{path48} not found; shot-selection rows skipped.")

    table = pd.DataFrame(rows, columns=list(TABLE_DEFAULTS))
    table.to_csv(os.path.join(output_dir, "mde_table.csv"), index=False)
    return table


def _write_measure_fit_costs(
    output_dir: str,
    scenarios_dir: str,
    *,
    null_replications: int,
    alternative_replications: int,
    permutations: int,
    scenario_count: int,
    scenario_effect_points: int,
    joint_verdict: bool = False,
    mechanism_effect_points: int = 0,
) -> dict[str, float]:
    """Record real per-draw fit costs and project compute hours per phase.

    Scenario runs fit only the directional components unless ``joint_verdict`` is
    set. Dataset simulation time and the shot-selection stage are excluded, so totals are lower
    bounds. Returns NaNs when the saved scenario stage estimates are missing.
    """
    out = {"seconds_per_draw_all": math.nan, "seconds_per_draw_directional": math.nan,
           "null_hours": math.nan, "scenario_hours": math.nan, "mechanism_hours": math.nan}
    path = os.path.join(scenarios_dir, "component_estimates.csv")
    if not os.path.isfile(path):
        warnings.warn(f"{path} not found; compute cost estimates unavailable.")
        return out
    estimates = pd.read_csv(path)
    primary = estimates[estimates["primary"].map(_truthy)].copy()
    cost = pd.to_numeric(primary["seconds_per_draw"], errors="coerce")
    directional_ids = {c.id for c in DIRECTIONAL_COMPONENTS}
    all_sum = float(cost.sum())
    directional_sum = float(cost[primary["component"].isin(directional_ids)].sum())
    scenario_sum = all_sum if joint_verdict else directional_sum
    mean_cost = float(cost.mean()) if len(cost) else math.nan
    out.update({
        "seconds_per_draw_all": all_sum,
        "seconds_per_draw_directional": directional_sum,
        "null_hours": all_sum * null_replications * permutations / 3600.0,
        "scenario_hours": (scenario_sum * alternative_replications * scenario_count
                           * scenario_effect_points * permutations / 3600.0),
        # Four contrasts per dataset at the mean primary-component cost.
        "mechanism_hours": (mean_cost * len(MECHANISM_KEYS) * permutations * alternative_replications
                            * len(MECHANISM_ORDER) * len(MECHANISM_TIERS)
                            * mechanism_effect_points / 3600.0),
    })
    pd.DataFrame([{
        "measure": row["measure"], "component": row["component"],
        "seconds_per_draw": row["seconds_per_draw"],
        "directional": row["component"] in directional_ids,
        "estimated_null_hours": row["seconds_per_draw"] * null_replications * permutations / 3600.0,
    } for _, row in primary.iterrows()]).to_csv(os.path.join(output_dir, "measure_fit_costs.csv"), index=False)
    return out


class WorkerFailure(RuntimeError):
    """One or more replications raised. Successful replications were already yielded."""


def _map_jobs(worker, jobs: Sequence[tuple], *, workers: int, context: Mapping[str, Any]):
    """Yield each job's result as it completes.

    A job that raises does not stop the run or discard the others: its failure is
    collected and a :class:`WorkerFailure` is raised after every job was
    attempted. Failed jobs write nothing, so a resume reruns exactly those. If the
    consumer stops early (or on Ctrl-C), queued futures are cancelled.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least one, got {workers}.")
    failures: list[tuple[Any, str]] = []
    if workers == 1:
        _worker_init(context)
        for job in jobs:
            try:
                result = worker(job)
            except Exception as exc:  # noqa: BLE001 - collected and re-raised below
                failures.append((job, repr(exc)))
                continue
            yield result
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_worker_init, initargs=(dict(context),)
        ) as executor:
            futures = {executor.submit(worker, job): job for job in jobs}
            try:
                for future in as_completed(futures):
                    try:
                        result = future.result()
                    except Exception as exc:  # noqa: BLE001
                        failures.append((futures[future], repr(exc)))
                        continue
                    yield result
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
    if failures:
        shown = "; ".join(f"{job}: {message}" for job, message in failures[:5])
        raise WorkerFailure(f"{len(failures)} of {len(jobs)} jobs failed (first {min(5, len(failures))}): {shown}")


def _append_rows(path: str, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    unknown = {key for row in rows for key in row} - set(POWER_RESULT_COLUMNS)
    if unknown:
        raise KeyError(f"Rows carry columns missing from POWER_RESULT_COLUMNS: {sorted(unknown)}")
    frame = pd.DataFrame(list(rows)).reindex(columns=list(POWER_RESULT_COLUMNS))
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    if not write_header:
        existing = tuple(pd.read_csv(path, nrows=0).columns)
        if existing != POWER_RESULT_COLUMNS:
            raise ValueError(
                f"{path} has a different schema; use a fresh output directory "
                "(this version adds Holm, attribution and normal-p columns)."
            )
    frame.to_csv(path, mode="a", header=write_header, index=False)


def _directional_family(estimates: pd.DataFrame, permutations: int) -> dict[str, Any]:
    """Holm over the directional primary components of one simulated dataset.

    Normal-approximation p-values are the headline (no permutation floor).
    Permutation-p Holm is NaN unless ``m / (permutations + 1) <= ALPHA``: below
    that no component can ever be detected, so a miss would be a resolution
    artefact.
    """
    perm_p: dict[str, float] = {}
    normal_p: dict[str, float] = {}
    for component in DIRECTIONAL_COMPONENTS:
        match = estimates.loc[estimates["component"] == component.id]
        usable = len(match) > 0 and str(match.iloc[0]["status"]) == "ok"
        if usable:
            row = match.iloc[0]
            column = "p_increase" if component.direction == "increase" else "p_decrease"
            perm_p[component.id] = _p_or_one(row[column])
            normal_p[component.id] = _p_or_one(
                _normal_p(row["estimate"], row["null_sd"], component.direction)
            )
        else:
            perm_p[component.id] = normal_p[component.id] = 1.0
    reachable = HOLM_FAMILY_SIZE / (int(permutations) + 1) <= ALPHA
    return {
        "normal_p": normal_p, "normal_adj": _holm(normal_p),
        "perm_p": perm_p,
        "perm_adj": _holm(perm_p) if reachable else {key: math.nan for key in perm_p},
        "perm_reachable": reachable,
    }


def _scenario_fit_rows(inputs, B: int, seed: int, components=PRIMARY_COMPONENTS) -> tuple[pd.DataFrame, Any]:
    """Fit ``components`` on one dataset.

    The frozen verdict rule (``evaluate``) needs all primary components. With a
    subset only the raw contrast table comes back and ``decision`` is None.
    """
    estimates, _ = run_components(components, inputs, n_permutations=B, seed=seed)
    if {c.id for c in components} == {c.id for c in PRIMARY_COMPONENTS}:
        decision = evaluate(estimates)
        return decision.component_table, decision
    return estimates, None


def _scenarios_records(
    analysis: str,
    effect: float,
    replication: int,
    estimates: pd.DataFrame,
    decision: Any,
    *,
    scenario_id: Optional[str],
    seed: int,
    permutations: int,
) -> list[dict[str, Any]]:
    family = _directional_family(estimates, permutations)
    directional_ids = {c.id for c in DIRECTIONAL_COMPONENTS}
    null_run = scenario_id is None
    holm_fp = holm_perm_fp = math.nan
    if null_run:
        holm_fp = bool(any(v <= ALPHA for v in family["normal_adj"].values()))
        if family["perm_reachable"]:
            holm_perm_fp = bool(any(v <= ALPHA for v in family["perm_adj"].values()))
    records = []
    for component in PRIMARY_COMPONENTS:
        if scenario_id is not None and component.scenario != scenario_id:
            continue
        match = estimates.loc[estimates["component"] == component.id]
        if match.empty:
            continue
        result = match.iloc[0]
        verdict = decision.verdicts[component.scenario] if decision is not None else None
        directional = component.id in directional_ids
        sign = {"increase": 1.0, "decrease": -1.0}.get(component.direction, 0.0)
        planted = 0.0 if null_run or component.scenario != scenario_id else sign * float(effect)
        support = _support_p(result, component.direction)
        null_direction_p = (
            _finite(result.get("p_decrease"))
            if component.direction in ("decrease", "not_lower")
            else _finite(result.get("p_increase"))
        )
        recovered = _finite(result.get("estimate"))
        cid = component.id
        detect_p = null_direction_p if null_run else support
        records.append({
            "analysis": analysis, "test_id": cid, "scenario": component.scenario,
            "effect_size": float(effect), "planted_effect": planted,
            "replication": replication, "seed": seed,
            "status": str(result.get("status")), "n_permutations": int(permutations),
            "support_p": support, "unadjusted_p": detect_p,
            "normal_p": family["normal_p"][cid] if directional else math.nan,
            "estimate": recovered,
            "null_mean": _finite(result.get("null_mean")),
            "null_sd": _finite(result.get("null_sd")),
            "recovered_estimate": recovered,
            "recovery_ratio": recovered / planted if planted and math.isfinite(recovered) else math.nan,
            "unadjusted_detected": bool(detect_p <= ALPHA),
            "component_holm_p": family["normal_adj"][cid] if directional else math.nan,
            "component_holm_detected": bool(family["normal_adj"][cid] <= ALPHA) if directional else math.nan,
            "component_holm_perm_p": family["perm_adj"][cid] if directional else math.nan,
            "component_holm_perm_detected": (
                bool(family["perm_adj"][cid] <= ALPHA)
                if directional and family["perm_reachable"] else math.nan
            ),
            "scenario_p_holm": float(verdict.scenario_p_holm) if verdict is not None else math.nan,
            "scenario_holm_detected": bool(verdict.supported) if verdict is not None else math.nan,
            "contradiction_p_holm": _finite(result.get("contradiction_p_holm")),
            "null_two_sided_reject": bool(_finite(result.get("p_two_sided")) <= ALPHA),
            "scenario_family_false_positive": bool(
                null_run and verdict is not None and verdict.supported and component.scenario != "A"
            ),
            "contradiction_family_false_positive": bool(
                null_run and decision is not None
                and any(item.contradicts for item in decision.contradictions.values())
            ),
            "holm_family_false_positive": holm_fp,
            "holm_perm_family_false_positive": holm_perm_fp,
        })
    return records


def _scenarios_null_worker(job: tuple[int, int]) -> list[dict[str, Any]]:
    replication, permutations = job
    seed = int(_WORKER_STATE["seed"])
    structure = _WORKER_STATE["structure"]
    draw_seed = _seed(seed, 1, replication)
    inputs = simulate_null(structure, rng=draw_seed)
    estimates, decision = _scenario_fit_rows(inputs, permutations, _seed(seed, 2, replication))
    return _scenarios_records(
        "stage46_null", 0.0, replication, estimates, decision,
        scenario_id=None, seed=draw_seed, permutations=permutations,
    )


def _scenarios_power_worker(job: tuple[str, float, int]) -> list[dict[str, Any]]:
    scenario_id, effect, replication = job
    seed = int(_WORKER_STATE["seed"])
    permutations = int(_WORKER_STATE["permutations"])
    structure = _WORKER_STATE["structure"]
    joint = bool(_WORKER_STATE.get("joint", False))
    components = PRIMARY_COMPONENTS if joint else DIRECTIONAL_COMPONENTS
    index = SCENARIOS_POWER_SCENARIOS.index(scenario_id)
    key = _effect_key(effect)
    draw_seed = _seed(seed, 3, index, key, replication)
    try:
        inputs = plant_scenario(structure, scenario_id, float(effect), rng=draw_seed)
    except SimulationError as exc:
        directional_ids = {c.id for c in DIRECTIONAL_COMPONENTS}
        return [{
            "analysis": "stage46_power", "test_id": c.id, "scenario": scenario_id,
            "effect_size": float(effect), "replication": replication, "seed": draw_seed,
            "status": "simulation_error", "error": str(exc), "n_permutations": permutations,
            "unadjusted_detected": False,
            "component_holm_detected": False if c.id in directional_ids else math.nan,
            "scenario_holm_detected": False if joint else math.nan,
        } for c in components if c.scenario == scenario_id]
    estimates, decision = _scenario_fit_rows(
        inputs, permutations, _seed(seed, 4, index, key, replication), components
    )
    return _scenarios_records(
        "stage46_power", effect, replication, estimates, decision,
        scenario_id=scenario_id, seed=draw_seed, permutations=permutations,
    )


def run_scenarios_null_calibration(
    output_dir: str,
    structure,
    *,
    replications: int = 200,
    permutations: int = 200,
    seed: int = MASTER_SEED,
    workers: int = 1,
) -> pd.DataFrame:
    """Generate global-null datasets and calibrate component and Holm-family errors."""
    path = os.path.join(output_dir, "power_results.csv")
    completed = _read_completed(path)
    jobs = [
        (replication, permutations)
        for replication in range(replications)
        if any(("stage46_null", c.id, 0.0, replication) not in completed for c in PRIMARY_COMPONENTS)
    ]
    for rows in _map_jobs(
        _scenarios_null_worker, jobs, workers=workers,
        context={"structure": structure, "seed": seed},
    ):
        _append_rows(path, [
            row for row in rows
            if ("stage46_null", row["test_id"], 0.0, int(row["replication"])) not in completed
        ])
    return pd.read_csv(path)


def run_scenarios_power(
    output_dir: str,
    structure,
    *,
    scenarios: Sequence[str] = SCENARIOS_POWER_SCENARIOS,
    effects: Sequence[float] = SCENARIOS_GRID,
    replications: int = 100,
    permutations: int = 200,
    seed: int = MASTER_SEED,
    workers: int = 1,
    joint_verdict: bool = False,
) -> pd.DataFrame:
    """Run planted scenario effects; each output row preserves status and recovery.

    Only the directional primary components are fitted by default; they carry the
    Holm power family. ``joint_verdict`` fits all 21 so the frozen verdict rule is
    also reported, at roughly twice the cost. Rows are keyed by (test, effect,
    replication), not by B, so a rerun at a different ``permutations`` needs a
    fresh ``output_dir``.
    """
    path = os.path.join(output_dir, "power_results.csv")
    completed = _read_completed(path)
    components = PRIMARY_COMPONENTS if joint_verdict else DIRECTIONAL_COMPONENTS
    jobs = []
    for scenario_id in scenarios:
        if scenario_id not in SCENARIOS_POWER_SCENARIOS:
            raise ValueError(f"Unknown power scenario {scenario_id!r}; expected {SCENARIOS_POWER_SCENARIOS}.")
        selected = [c for c in components if c.scenario == scenario_id]
        for effect in effects:
            for replication in range(replications):
                if selected and all(
                    ("stage46_power", c.id, float(effect), replication) in completed for c in selected
                ):
                    continue
                jobs.append((scenario_id, float(effect), replication))
    for rows in _map_jobs(
        _scenarios_power_worker, jobs, workers=workers,
        context={"structure": structure, "seed": seed, "permutations": permutations, "joint": joint_verdict},
    ):
        _append_rows(path, [
            row for row in rows
            if ("stage46_power", row["test_id"], float(row["effect_size"]), int(row["replication"]))
            not in completed
        ])
    return pd.read_csv(path)


def _reading(result: Any) -> str:
    """Column reading: ``decrease`` / ``increase`` when the two-sided p <= ALPHA, else ``no_change``."""
    p = _finite(getattr(result, "p_two_sided", math.nan))
    estimate = _finite(getattr(result, "estimate", math.nan))
    if str(getattr(result, "status", "")) != "ok" or math.isnan(p) or math.isnan(estimate):
        return "not_estimable"
    if p <= ALPHA:
        return "decrease" if estimate < 0 else "increase"
    return "no_change"


def _attribute_mechanism(readings: Mapping[str, str]) -> str:
    """The single mechanism whose signature equals ``readings``; ``none`` / ``ambiguous`` otherwise."""
    matches = [
        name for name, signature in MECHANISM_SIGNATURES.items()
        if all(readings.get(key) == value for key, value in signature.items())
    ]
    return matches[0] if len(matches) == 1 else ("none" if not matches else "ambiguous")


def _mechanism_records(
    results: Mapping[str, Any],
    mechanism: str,
    tier: str,
    effect: float,
    replication: int,
    draw_seed: int,
    permutations: int,
) -> list[dict[str, Any]]:
    """Per-column rows plus one ``attribution`` row for a simulated mechanism dataset.

    For a column row ``unadjusted_detected`` means the reading equals the planted
    mechanism's signature (so an unchanged ``no_change`` column counts as correct).
    For the ``attribution`` row it means the planted mechanism, and only it, was
    attributed.
    """
    expected = MECHANISM_SIGNATURES[mechanism]
    d = float(effect)
    readings = {key: _reading(results[key]) for key in MECHANISM_KEYS}
    records: list[dict[str, Any]] = []
    for key in MECHANISM_KEYS:
        result = results[key]
        estimate = _finite(getattr(result, "estimate", math.nan))
        records.append({
            "analysis": "mechanism_power", "test_id": f"{mechanism}.{tier}.{key}",
            "scenario": mechanism, "tier": tier, "effect_size": d, "planted_effect": d,
            "replication": replication, "seed": draw_seed,
            "status": str(getattr(result, "status", "")), "n_permutations": permutations,
            "support_p": _finite(getattr(result, "p_two_sided", math.nan)),
            "unadjusted_p": _finite(getattr(result, "p_two_sided", math.nan)),
            "estimate": estimate, "null_mean": _finite(getattr(result, "null_mean", math.nan)),
            "null_sd": _finite(getattr(result, "null_sd", math.nan)),
            "recovered_estimate": estimate,
            "recovery_ratio": estimate / -d if key == "access" and d and math.isfinite(estimate) else math.nan,
            "unadjusted_detected": bool(readings[key] == expected[key]),
            "reading": readings[key], "expected_reading": expected[key],
        })
    attributed = _attribute_mechanism(readings)
    estimable = all(value != "not_estimable" for value in readings.values())
    records.append({
        "analysis": "mechanism_power", "test_id": f"{mechanism}.{tier}.attribution",
        "scenario": mechanism, "tier": tier, "effect_size": d, "planted_effect": d,
        "replication": replication, "seed": draw_seed,
        "status": "ok" if estimable else "not_estimable", "n_permutations": permutations,
        "unadjusted_detected": bool(attributed == mechanism),
        "attributed_mechanism": attributed, "reading": attributed, "expected_reading": mechanism,
    })
    return records


def _mechanism_power_worker(job: tuple[str, str, float, int]) -> list[dict[str, Any]]:
    mechanism, tier, effect, replication = job
    seed = int(_WORKER_STATE["seed"])
    permutations = int(_WORKER_STATE["permutations"])
    structure = _WORKER_STATE["structure"]
    m_index, t_index = MECHANISM_ORDER.index(mechanism), MECHANISM_TIERS.index(tier)
    key = _effect_key(effect)
    draw_seed = _seed(seed, 5, m_index, t_index, key, replication)
    inputs = plant_mechanism(structure, mechanism, float(effect), rng=draw_seed, tiers=(tier,))
    fit_seed = _seed(seed, 6, m_index, t_index, key, replication)
    contrasts = mechanism_components(tier)
    results = {}
    for name in MECHANISM_KEYS:
        contrast = contrasts[name]
        results[name], _ = run_component(
            contrast.component, inputs, n_permutations=permutations, seed=fit_seed,
            extra_controls=contrast.extra_controls,
        )
    return _mechanism_records(results, mechanism, tier, effect, replication, draw_seed, permutations)


def run_mechanism_power(
    output_dir: str,
    structure,
    *,
    effects: Sequence[float] = SCENARIOS_GRID,
    replications: int = 100,
    permutations: int = 200,
    seed: int = MASTER_SEED,
    workers: int = 1,
) -> pd.DataFrame:
    """Rate at which the four-column pattern attributes the planted access mechanism."""
    path = os.path.join(output_dir, "power_results.csv")
    completed = _read_completed(path)
    jobs = []
    for mechanism in MECHANISM_ORDER:
        for tier in MECHANISM_TIERS:
            for effect in effects:
                for replication in range(replications):
                    if all(
                        ("mechanism_power", f"{mechanism}.{tier}.{k}", float(effect), replication) in completed
                        for k in MECHANISM_ROW_KEYS
                    ):
                        continue
                    jobs.append((mechanism, tier, float(effect), replication))
    for rows in _map_jobs(
        _mechanism_power_worker, jobs, workers=workers,
        context={"structure": structure, "seed": seed, "permutations": permutations},
    ):
        _append_rows(path, [
            row for row in rows
            if ("mechanism_power", row["test_id"], float(row["effect_size"]), int(row["replication"]))
            not in completed
        ])
    return pd.read_csv(path)


def _two_sided_rank_p(observed: float, draws: np.ndarray) -> float:
    """Two-sided rank-based permutation p with the +1 correction."""
    valid = np.asarray(draws, dtype=float)
    valid = valid[np.isfinite(valid)]
    if not len(valid) or not math.isfinite(observed):
        return math.nan
    below = (1 + int(np.sum(valid <= observed))) / (1 + len(valid))
    above = (1 + int(np.sum(valid >= observed))) / (1 + len(valid))
    return min(1.0, 2.0 * min(below, above))


def _make_miss_records(
    outputs: Sequence[tuple[str, np.ndarray]],
    delta: float,
    replication: int,
    sim_seed: int,
) -> list[dict[str, Any]]:
    """Rows for the primary test and the four rolling statistics of one dataset.

    The registered primary test is two-sided, so ``unadjusted_detected`` uses the
    two-sided rank p; ``support_p`` keeps the one-sided upper p for reference. The
    primary is a confirmatory singleton (Holm = unadjusted); the rolling
    statistics form one exploratory Holm family.
    """
    stats = []
    for test_id, values in outputs:
        values = np.asarray(values, dtype=float)
        observed, null = float(values[0]), values[1:]
        stats.append((test_id, observed, null, summarize_null(observed, null)))
    rolling_p = {
        test_id: _p_or_one(_two_sided_rank_p(observed, null))
        for test_id, observed, null, _ in stats if test_id != MAKE_MISS_PRIMARY
    }
    rolling_adj = _holm(rolling_p) if rolling_p else {}
    records = []
    for test_id, observed, null, summary in stats:
        two_sided = _clip01(_two_sided_rank_p(observed, null))
        adjusted = two_sided if test_id == MAKE_MISS_PRIMARY else rolling_adj[test_id]
        recovered = observed - summary["null_mean"]
        records.append({
            "analysis": "stage5_power", "test_id": test_id,
            "effect_size": float(delta), "planted_effect": float(delta),
            "replication": replication, "seed": sim_seed,
            "status": "ok" if summary["n_permutations"] >= 2 else "insufficient_null",
            "n_permutations": summary["n_permutations"],
            "unadjusted_p": two_sided, "support_p": _one_sided_p(observed, null, direction=1),
            "estimate": observed, "null_mean": summary["null_mean"], "null_sd": summary["null_sd"],
            "recovered_estimate": recovered,
            "recovery_ratio": recovered / delta if delta else math.nan,
            "unadjusted_detected": bool(two_sided <= ALPHA),
            "component_holm_p": adjusted,
            "component_holm_detected": bool(adjusted <= ALPHA),
        })
    return records


def _make_miss_power_worker(job: tuple[float, int, int]) -> list[dict[str, Any]]:
    delta, replication, permutations = job
    seed = int(_WORKER_STATE["seed"])
    pdata = _WORKER_STATE["pdata"]
    key = _effect_key(delta)
    sim_seed = _seed(seed, 7, key, replication)
    simulated = simulate_serial_outcomes(pdata, float(delta), np.random.default_rng(sim_seed))
    sim_pdata = replace(pdata, y=simulated)
    matrix = generate_permutations(
        sim_pdata, B=permutations,
        rng=np.random.default_rng(_seed(seed, 8, key, replication)),
        include_observed_as_row0=True,
    )
    primary = compute_primary_and_adjusted(matrix, sim_pdata)["t_raw"]
    rolling = compute_rolling_secondary_stats(matrix, sim_pdata)
    outputs = [(MAKE_MISS_PRIMARY, primary)]
    outputs.extend((f"stage5.{name}_adjusted", rolling[f"{name}_slope_adj"]) for name in MAKE_MISS_ROLLING)
    return _make_miss_records(outputs, float(delta), replication, sim_seed)


def run_make_miss_power(
    output_dir: str,
    pdata: PermutationData,
    *,
    effects: Sequence[float] = MAKE_MISS_GRID,
    replications: int = 500,
    permutations: int = 2000,
    seed: int = MASTER_SEED,
    workers: int = 1,
) -> pd.DataFrame:
    """Power curves for the primary serial-dependence test and rolling measures."""
    path = os.path.join(output_dir, "power_results.csv")
    completed = _read_completed(path)
    tests = [MAKE_MISS_PRIMARY] + [f"stage5.{name}_adjusted" for name in MAKE_MISS_ROLLING]
    jobs = []
    for delta in effects:
        for replication in range(replications):
            if all(("stage5_power", test, float(delta), replication) in completed for test in tests):
                continue
            jobs.append((float(delta), replication, permutations))
    for records in _map_jobs(
        _make_miss_power_worker, jobs, workers=workers, context={"pdata": pdata, "seed": seed},
    ):
        _append_rows(path, [
            row for row in records
            if ("stage5_power", row["test_id"], float(row["effect_size"]), int(row["replication"]))
            not in completed
        ])
    return pd.read_csv(path)


def _estimate_make_miss_hours(
    pdata: PermutationData, seed: int, permutations: int, replications: int, effect_points: int
) -> float:
    """Time one probe replication and scale to the full make-vs-miss stage grid."""
    probe = max(2, min(int(permutations), 100))
    _worker_init({"pdata": pdata, "seed": seed})
    start = time.perf_counter()
    _make_miss_power_worker((0.02, 0, probe))
    seconds = (time.perf_counter() - start) * permutations / probe
    return seconds * replications * effect_points / 3600.0


def _run_selection_test(
    panel: pd.DataFrame,
    shots: ShotTable,
    outcome: str,
    permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Fit one of the registered shot-selection stage selection models under its exact null.

    Always returns the full key set (NaN when the observed fit fails), so callers
    cannot hit a KeyError on a degenerate simulated dataset.
    """
    model_panel = selection._make_model_panel(panel, shots)
    spec = next(spec for spec in selection._model_specs() if spec.outcome == outcome)
    observed_flat = flat_anomaly(shots, ANOMALY_DEFINITIONS["q"])
    observed_z = anomaly_at(observed_flat, model_panel.flat_index)["z"]
    observed_cols = model_panel.materialize(None)
    observed_fit = fit_model(
        model_panel, observed_cols, exposure=observed_z, spec=spec, with_covariance=True
    )
    if observed_fit["status"] != "ok":
        return {
            "status": observed_fit["status"], "estimate": math.nan, "observed": math.nan,
            "null_mean": math.nan, "null_sd": math.nan, "p": math.nan, "n_permutations": 0,
        }
    draws = np.full(permutations, np.nan)
    rng = np.random.default_rng(seed)
    for index in range(permutations):
        permutation = shots.draw(rng)
        flat = flat_anomaly(shots, ANOMALY_DEFINITIONS["q"], permutation)
        exposure = anomaly_at(flat, model_panel.flat_index)["z"]
        fitted = fit_model(
            model_panel, model_panel.materialize(permutation), exposure=exposure, spec=spec
        )
        if fitted["status"] == "ok":
            draws[index] = fitted["statistic"]
    summary = summarize_null(float(observed_fit["statistic"]), draws)
    direction = -1 if outcome == "drive_to_shot" else 1
    return {
        "status": "ok" if summary["n_permutations"] >= 2 else "insufficient_null",
        "estimate": float(observed_fit["statistic"] - summary["null_mean"]),
        "observed": float(observed_fit["statistic"]),
        "null_mean": summary["null_mean"],
        "null_sd": summary["null_sd"],
        "p": _one_sided_p(float(observed_fit["statistic"]), draws, direction),
        "n_permutations": summary["n_permutations"],
    }


def _selection_record(
    result: Mapping[str, Any],
    outcome: str,
    effect: float,
    replication: int,
    sim_seed: int,
    permutations: int,
) -> dict[str, Any]:
    """One result row. Holm over the 6 registered models reduces to Bonferroni here.

    Only the planted test carries signal, so it is the smallest p and Holm's
    multiplier for it is the family size.
    """
    direction = -1 if outcome == "drive_to_shot" else 1
    planted = direction * float(effect)
    ok = str(result["status"]) == "ok"
    p = _finite(result.get("p"))
    estimate = _finite(result.get("estimate"))
    normal = _normal_p(estimate, result.get("null_sd"), "decrease" if direction < 0 else "increase") if ok else math.nan
    normal_adj = math.nan if math.isnan(normal) else min(1.0, normal * SELECTION_FAMILY_SIZE)
    perm_adj = math.nan if (not ok or math.isnan(p)) else min(1.0, p * SELECTION_FAMILY_SIZE)
    reachable = SELECTION_FAMILY_SIZE / (int(permutations) + 1) <= ALPHA
    return {
        "analysis": "stage48_power", "test_id": f"stage48.{outcome}", "scenario": outcome,
        "effect_size": float(effect), "planted_effect": planted, "replication": replication,
        "seed": sim_seed, "status": result["status"],
        "n_permutations": result.get("n_permutations", 0),
        "unadjusted_p": p, "support_p": p, "normal_p": normal,
        "estimate": _finite(result.get("observed")),
        "null_mean": _finite(result.get("null_mean")), "null_sd": _finite(result.get("null_sd")),
        "recovered_estimate": estimate,
        "recovery_ratio": estimate / planted if planted and math.isfinite(estimate) else math.nan,
        "unadjusted_detected": bool(p <= ALPHA),
        "component_holm_p": normal_adj,
        "component_holm_detected": bool(normal_adj <= ALPHA),
        "component_holm_perm_p": perm_adj,
        "component_holm_perm_detected": bool(perm_adj <= ALPHA) if reachable and not math.isnan(perm_adj) else math.nan,
    }


def _selection_power_worker(job: tuple[str, float, int]) -> dict[str, Any]:
    outcome, effect, replication = job
    panel = _WORKER_STATE["panel"]
    shots = _WORKER_STATE["shots"]
    seed = int(_WORKER_STATE["seed"])
    permutations = int(_WORKER_STATE["permutations"])
    outcome_index = SELECTION_COMPONENTS.index(outcome)
    key = _effect_key(effect)
    direction = -1 if outcome == "drive_to_shot" else 1
    sim_seed = _seed(seed, 9, outcome_index, key, replication)
    generated = _plant_selection_flags(
        panel, shots, outcome, float(effect), direction, np.random.default_rng(sim_seed),
    )
    result = _run_selection_test(
        generated, shots, outcome, permutations, _seed(seed, 10, outcome_index, key, replication),
    )
    return _selection_record(result, outcome, effect, replication, sim_seed, permutations)


def run_selection_power(
    output_dir: str,
    *,
    panel_path: str = os.path.join("output/selection", "shot_selection_panel.csv"),
    effects: Sequence[float] = SELECTION_GRID,
    replications: int = 100,
    permutations: int = 200,
    seed: int = MASTER_SEED,
    workers: int = 1,
) -> pd.DataFrame:
    """Power curves for the tentative drive and dribble-pull-up selection effects."""
    path = os.path.join(output_dir, "power_results.csv")
    completed = _read_completed(path)
    original = pd.read_csv(panel_path)
    if "residual_primary" not in original and "current_residual" in original:
        original["residual_primary"] = original["current_residual"]
    shots = ShotTable(original)
    original = shots.frame.copy()
    jobs = []
    for outcome in SELECTION_COMPONENTS:
        for effect in effects:
            for replication in range(replications):
                if ("stage48_power", f"stage48.{outcome}", float(effect), replication) in completed:
                    continue
                jobs.append((outcome, float(effect), replication))
    for row in _map_jobs(
        _selection_power_worker, jobs, workers=workers,
        context={"panel": original, "shots": shots, "seed": seed, "permutations": permutations},
    ):
        _append_rows(path, [row])
    return pd.read_csv(path)


def _add_power_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive power estimates and Wilson intervals from detection counts."""
    frame = frame.copy()
    reps = frame["replications"].replace(0, np.nan)
    frame["unidentified"] = frame["replications"] - frame["estimable"]
    frame["unidentified_rate"] = frame["unidentified"] / reps
    frame["not_detected"] = frame["replications"] - frame["detected"] - frame["unidentified"]
    frame["power_unadjusted"] = frame["detected"] / reps
    frame["power_estimable"] = frame["detected"] / frame["estimable"].replace(0, np.nan)
    for name, count, valid in (
        ("component_holm", "holm_detected", "holm_valid"),
        ("component_holm_perm", "holm_perm_detected", "holm_perm_valid"),
        ("scenario_holm", "joint_detected", "joint_valid"),
    ):
        frame[f"power_{name}"] = np.where(frame[valid] > 0, frame[count] / reps, np.nan)
    for name, count in (("unadjusted", "detected"), ("component_holm", "holm_detected")):
        bounds = [_wilson(c, n) for c, n in zip(frame[count], frame["replications"])]
        frame[f"power_{name}_lo"] = [b[0] for b in bounds]
        frame[f"power_{name}_hi"] = [b[1] for b in bounds]
    return frame


def summarize_power(results: pd.DataFrame) -> pd.DataFrame:
    """Per analysis x test x planted effect: power (unadjusted and Holm), identifiability, attenuation."""
    if results.empty:
        return pd.DataFrame()
    df = results.copy()
    df["effect_size"] = pd.to_numeric(df["effect_size"], errors="coerce")
    for column in ("recovered_estimate", "recovery_ratio", "unadjusted_p"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["_unadj"] = _optional_flag(df, "unadjusted_detected")
    df["_holm"] = _optional_flag(df, "component_holm_detected")
    df["_holmp"] = _optional_flag(df, "component_holm_perm_detected")
    df["_joint"] = _optional_flag(df, "scenario_holm_detected")
    summary = df.groupby(["analysis", "test_id", "effect_size"], dropna=False, sort=True).agg(
        replications=("replication", "nunique"),
        detected=("_unadj", "sum"),
        holm_detected=("_holm", "sum"), holm_valid=("_holm", "count"),
        holm_perm_detected=("_holmp", "sum"), holm_perm_valid=("_holmp", "count"),
        joint_detected=("_joint", "sum"), joint_valid=("_joint", "count"),
        estimable=("status", lambda values: int((values == "ok").sum())),
        mean_recovered_estimate=("recovered_estimate", "mean"),
        mean_recovery_ratio=("recovery_ratio", "mean"),
        median_unadjusted_p=("unadjusted_p", "median"),
    ).reset_index()
    return _add_power_columns(summary)


def _power_curve(summary: pd.DataFrame, test_id: str, analysis: str, *, sign: Optional[int] = None) -> pd.DataFrame:
    """One test's curve. Make-vs-miss stage (two-sided) pools +/- effects onto |effect|; ``sign`` keeps one side."""
    group = summary[(summary["test_id"] == test_id) & (summary["analysis"] == analysis)].copy()
    if group.empty or analysis != "stage5_power":
        return group
    if sign is not None:
        group = group[np.sign(group["effect_size"]) == sign]
    group["effect_size"] = group["effect_size"].abs()
    counts = ["replications", "detected", "holm_detected", "holm_valid", "holm_perm_detected",
              "holm_perm_valid", "joint_detected", "joint_valid", "estimable"]
    pooled = group.groupby("effect_size", as_index=False)[counts].sum()
    pooled["analysis"], pooled["test_id"] = analysis, test_id
    return _add_power_columns(pooled)


def _natural(test_id: str, family: str, table_row: pd.Series, mde: float, structure) -> tuple[float, str]:
    """Convert a model-scale MDE to natural units (feet, pp, OR/IRR); NaN with a unit label if unknown."""
    if math.isnan(mde):
        return math.nan, str(table_row.get("natural_unit", "") or "")
    if family == "stage46":
        unit, conversion = _component_natural_scale(test_id.split(".")[1], structure)
        if unit in ("OR", "IRR"):
            sign = -1.0 if table_row.get("direction") == "decrease" else 1.0
            return math.exp(sign * mde), f"{unit} in predicted direction"
        return mde * conversion, unit
    if family == "stage5":
        return mde * 100.0, "percentage points"
    if family == "stage48":
        return math.exp((-1.0 if "drive_to_shot" in test_id else 1.0) * mde), "OR in observed direction"
    return math.nan, "model scale"


def _write_power_outputs(
    output_dir: str,
    results: pd.DataFrame,
    *,
    structure,
    scenarios_dir: str = "output/scenarios",
    make_miss_dir: str = "output/make_miss",
    selection_dir: str = "output/selection",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = summarize_power(results)
    path = os.path.join(output_dir, "mde_table.csv")
    table = pd.read_csv(path) if os.path.isfile(path) else pd.DataFrame(columns=list(TABLE_DEFAULTS))
    for column, default in TABLE_DEFAULTS.items():
        if column not in table:
            table[column] = default
    for column in TABLE_DEFAULTS:
        if isinstance(TABLE_DEFAULTS[column], str):
            table[column] = table[column].astype(object).where(table[column].notna(), "")
    # Tests that were simulated but have no saved real-run row (rolling windows, mechanisms).
    known = set(table["test_id"])
    extra = []
    for analysis, family in (("stage5_power", "stage5"), ("mechanism_power", "mechanism")):
        for test_id in sorted(set(summary.loc[summary["analysis"] == analysis, "test_id"]) - known):
            if family == "mechanism" and not test_id.endswith(".attribution"):
                continue
            extra.append(_blank_row(test_id=test_id, family=family, status="ok",
                                    natural_unit="model scale"))
    if extra:
        table = pd.concat([table, pd.DataFrame(extra)], ignore_index=True)

    for idx, row in table.iterrows():
        test_id, family = str(row["test_id"]), str(row["family"])
        analysis = _FAMILY_ANALYSIS.get(family)
        if analysis is None:
            continue
        if family == "stage46" and str(row["direction"]) not in SUPPORTED_DIRECTIONS:
            for key in ("mde_unadjusted_80_status", "mde_family_80_status", "mde_family_perm_80_status"):
                table.at[idx, key] = "not_applicable"
            continue
        curve = _power_curve(summary, test_id, analysis)
        if curve.empty:
            continue
        for column, prefix in (("power_unadjusted", "unadjusted"),
                               ("power_component_holm", "family"),
                               ("power_component_holm_perm", "family_perm")):
            mde = _interpolated_mde(curve, column)
            table.at[idx, f"mde_{prefix}_80_model"] = mde.value
            table.at[idx, f"mde_{prefix}_80_status"] = mde.status
            natural, unit = _natural(test_id, family, row, mde.value, structure)
            if prefix != "family_perm" or not math.isnan(natural):
                table.at[idx, f"mde_{prefix}_80_natural"] = natural
            if unit:
                table.at[idx, "natural_unit"] = unit
        if family == "stage5":
            for side, label in ((-1, "mde_neg_80_model"), (1, "mde_pos_80_model")):
                table.at[idx, label] = _interpolated_mde(
                    _power_curve(summary, test_id, analysis, sign=side), "power_unadjusted").value
        raw = results[(results["test_id"] == test_id) & (results["analysis"] == analysis)].copy()
        if raw.empty:
            continue
        raw["effect_size"] = pd.to_numeric(raw["effect_size"], errors="coerce")
        nonzero = raw[(raw["effect_size"] != 0) & (raw["status"] == "ok")]
        ratio = float(pd.to_numeric(nonzero["recovery_ratio"], errors="coerce").mean()) if len(nonzero) else math.nan
        table.at[idx, "recovery_ratio_mean"] = ratio
        observed = _finite(row["observed_recovered_model"])
        if math.isfinite(ratio) and ratio > 0.05 and math.isfinite(observed):
            table.at[idx, "observed_deattenuated_model"] = observed / ratio
        raw["magnitude"] = raw["effect_size"].abs()
        rates = raw[raw["magnitude"] > 0].groupby("magnitude")["status"].apply(lambda v: float(np.mean(v != "ok")))
        if rates.empty:
            continue
        target = _finite(table.at[idx, "mde_unadjusted_80_model"])
        table.at[idx, "max_unidentified_rate"] = float(rates.max())
        at_mde = (float(rates.iloc[int(np.argmin(np.abs(rates.index.to_numpy(float) - target)))])
                  if math.isfinite(target) else float(rates.iloc[-1]))
        table.at[idx, "unidentified_rate_at_mde"] = at_mde
        reached = str(table.at[idx, "mde_unadjusted_80_status"]) in ("ok", "censored_low")
        table.at[idx, "identifiable"] = (
            "yes" if reached and at_mde < IDENTIFIABLE_MAX_UNIDENTIFIED_RATE
            else ("no" if at_mde >= IDENTIFIABLE_MAX_UNIDENTIFIED_RATE else "mde_not_reached")
        )
    summary.to_csv(os.path.join(output_dir, "power_summary.csv"), index=False)
    table.to_csv(path, index=False)
    _write_power_figure(summary, table, output_dir)
    return summary, table


def _write_power_figure(
    summary: pd.DataFrame,
    mde_table: pd.DataFrame,
    output_dir: str,
    selected_ids: Sequence[str] = (
        MAKE_MISS_PRIMARY,
        "D.denial_share.moderate_vs_reference",
        "D.any_touch.moderate_vs_reference",
        "C.shot_defender_distance.late_vs_early",
        "stage48.drive_to_shot",
        "stage48.dribble_pull_up",
    ),
) -> str:
    """Headline figure: Holm-adjusted power with Wilson bands; unadjusted as a faint companion."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    family_of = dict(zip(mde_table["test_id"], mde_table["family"]))
    for axis, test_id in zip(axes.flat, selected_ids):
        analysis = _FAMILY_ANALYSIS.get(family_of.get(test_id, ""))
        rows = _power_curve(summary, test_id, analysis).sort_values("effect_size") if analysis else pd.DataFrame()
        axis.set_title(test_id, fontsize=9)
        if rows.empty:
            axis.text(0.5, 0.5, "No power results yet", ha="center", va="center", transform=axis.transAxes)
            continue
        x = rows["effect_size"].to_numpy(float)
        axis.plot(x, rows["power_unadjusted"], color="#9aa5b1", linestyle="--", marker="o", markersize=3,
                  alpha=0.8, label="Unadjusted (one-sided p <= .05)")
        if rows["power_component_holm"].notna().any():
            axis.fill_between(x, rows["power_component_holm_lo"], rows["power_component_holm_hi"],
                              color="#1f5f99", alpha=0.15)
            axis.plot(x, rows["power_component_holm"], color="#1f5f99", marker="s", linewidth=2,
                      label="Holm-adjusted (headline)")
        axis.axhline(TARGET_POWER, color="black", linestyle=":", linewidth=1)
        info = mde_table.loc[mde_table["test_id"] == test_id]
        if len(info):
            info = info.iloc[0]
            for column, color, label in (("mde_family_80_model", "#cc5500", "MDE (Holm)"),
                                         ("mde_unadjusted_80_model", "#9aa5b1", "MDE (unadjusted)")):
                value = _finite(info[column])
                if math.isfinite(value):
                    axis.axvline(value, color=color, linestyle=":", linewidth=1.2, label=label)
            observed = _finite(info["observed_deattenuated_model"])
            if math.isfinite(observed):
                axis.axvline(abs(observed), color="#2e8b57", linestyle="-.", linewidth=1.2,
                             label="Observed |effect|, de-attenuated")
        axis.set_ylim(0, 1)
        axis.set_xlabel("Planted effect (model scale)")
        axis.set_ylabel("Power")
        axis.grid(alpha=0.2)
    handles: dict[str, Any] = {}
    for axis in axes.flat:
        for handle, label in zip(*axis.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    if handles:
        fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = os.path.join(output_dir, "power_curves.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def readme_table(mde_table: pd.DataFrame) -> str:
    """Markdown table for the README: observed effect, MDE in natural units, identifiability."""
    cols = ["test_id", "observed_effect_model", "observed_ci_low_model", "observed_ci_high_model",
            "mde_family_80_natural", "mde_unadjusted_80_natural", "natural_unit", "identifiable"]
    rows = mde_table[mde_table["identifiable"].astype(str) != "" ][cols] if len(mde_table) else mde_table
    lines = ["| Test | Observed (model scale) | 95% null-based interval | MDE, Holm | MDE, unadjusted | Unit | Identifiable |",
             "|---|---|---|---|---|---|---|"]

    def fmt(value: Any) -> str:
        value = _finite(value)
        return "n/r" if math.isnan(value) else f"{value:.3g}"

    for _, row in rows.iterrows():
        ci = f"[{fmt(row['observed_ci_low_model'])}, {fmt(row['observed_ci_high_model'])}]"
        lines.append(f"| {row['test_id']} | {fmt(row['observed_effect_model'])} | {ci} | "
                     f"{fmt(row['mde_family_80_natural'])} | {fmt(row['mde_unadjusted_80_natural'])} | "
                     f"{row['natural_unit']} | {row['identifiable']} |")
    return "\n".join(lines) + "\n"


def _null_family_false_positive_rates(null_results: pd.DataFrame) -> dict[str, tuple[float, int]]:
    """Per-family false-positive rate over null replications, with the replication count used."""
    out = {}
    for column in ("scenario_family_false_positive", "contradiction_family_false_positive",
                   "holm_family_false_positive", "holm_perm_family_false_positive"):
        flags = _optional_flag(null_results, column)
        per_rep = flags.groupby(null_results["replication"].to_numpy()).max().dropna()
        out[column] = (float(per_rep.mean()) if len(per_rep) else math.nan, int(len(per_rep)))
    return out


def write_null_calibration(null: pd.DataFrame, output_dir: str) -> pd.DataFrame:
    """Component type-I rates against the binomial band, plus family-level false-positive rates."""
    replications = int(null["replication"].nunique())
    low = float(binom.ppf(0.025, replications, ALPHA)) / replications
    high = float(binom.ppf(0.975, replications, ALPHA)) / replications
    frame = null.assign(_u=_flag01(null["unadjusted_detected"]), _t=_flag01(null["null_two_sided_reject"]))
    calibration = frame.groupby("test_id").agg(
        replications=("replication", "nunique"),
        rejection_rate=("_u", "mean"), two_sided_rejection_rate=("_t", "mean"),
    ).reset_index()
    calibration["band_low"], calibration["band_high"] = low, high
    calibration["within_binomial_band"] = calibration["rejection_rate"].between(low, high)
    for column, (rate, n) in _null_family_false_positive_rates(null).items():
        lo, hi = _wilson(rate * n, n) if n else (math.nan, math.nan)
        calibration[f"{column}_rate"] = rate
        calibration[f"{column}_ci_low"], calibration[f"{column}_ci_high"] = lo, hi
        calibration[f"{column}_within_5_percent"] = bool(math.isfinite(rate) and rate <= ALPHA)
    calibration.to_csv(os.path.join(output_dir, "null_calibration.csv"), index=False)
    return calibration


def _library_versions() -> dict[str, str]:
    import platform
    import scipy

    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__}


def run_analysis(
    output_dir: str = DEFAULT_OUTPUT_DIR,
    *,
    phase: str = "all",
    replications: Optional[int] = None,
    permutations: Optional[int] = None,
    workers: Optional[int] = None,
    seed: int = MASTER_SEED,
    joint_verdict: bool = False,
    budget_hours: Optional[float] = None,
    force: bool = False,
    scenarios_dir: str = "output/scenarios",
    make_miss_dir: str = "output/make_miss",
    selection_dir: str = "output/selection",
) -> dict[str, Any]:
    """Run the requested phases with design defaults or reduced smoke settings.

    ``budget_hours`` aborts before any compute when the projected total (a lower
    bound) exceeds it, unless ``force``. A rerun at different ``permutations`` or
    grids needs a fresh ``output_dir`` (rows are keyed by test, effect, replication).
    """
    os.makedirs(output_dir, exist_ok=True)
    if phase == "smoke":
        defaults = smoke_configuration()
        replications = defaults["replications"] if replications is None else replications
        permutations = defaults["permutations"] if permutations is None else permutations
        make_miss_permutations = defaults["stage5_permutations"]
        null_replications = alternative_replications = make_miss_replications = replications
        stages = ("null", "scenario", "stage5", "selection")
        scenarios_scenarios, scenarios_effects = ("D", "F"), (0.5, 1.0)
        make_miss_effects, selection_effects = (0.0, 0.04, -0.04), (0.0, 0.4)
    else:
        null_replications = 200 if replications is None else replications
        alternative_replications = 100 if replications is None else replications
        make_miss_replications = 500 if replications is None else replications
        permutations = 300 if permutations is None else permutations
        make_miss_permutations = 2000
        stages = ("null", "scenario", "mechanism", "stage5", "selection") if phase == "all" else (
            () if phase == "analytic" else (phase,))
        scenarios_scenarios, scenarios_effects = SCENARIOS_POWER_SCENARIOS, SCENARIOS_GRID
        make_miss_effects, selection_effects = MAKE_MISS_GRID, SELECTION_GRID
    workers = (1 if phase == "smoke" else min(4, os.cpu_count() or 1)) if workers is None else workers
    if workers < 1:
        raise ValueError(f"workers must be at least one, got {workers}.")

    has46 = os.path.isfile(os.path.join(scenarios_dir, "component_estimates.csv"))
    structure = real_structure(scenarios_dir) if (has46 or any(s in stages for s in ("null", "scenario", "mechanism"))) else None
    analytic = analytic_mde_table(
        output_dir, scenarios_dir=scenarios_dir, make_miss_dir=make_miss_dir,
        selection_dir=selection_dir, structure=structure,
    )
    costs = _write_measure_fit_costs(
        output_dir, scenarios_dir, null_replications=null_replications,
        alternative_replications=alternative_replications, permutations=permutations,
        scenario_count=len(scenarios_scenarios), scenario_effect_points=len(scenarios_effects),
        joint_verdict=joint_verdict,
        mechanism_effect_points=len(scenarios_effects) if "mechanism" in stages else 0,
    )
    pdata = None
    if "stage5" in stages:
        pdata = build_permutation_data(load_hotness_dataset())
    hours = {
        "null": costs["null_hours"] if "null" in stages else 0.0,
        "scenario": costs["scenario_hours"] if "scenario" in stages else 0.0,
        "mechanism": costs["mechanism_hours"] if "mechanism" in stages else 0.0,
        "stage5": 0.0,
    }
    if budget_hours is not None and "stage5" in stages:
        hours["stage5"] = _estimate_make_miss_hours(
            pdata, seed, make_miss_permutations, make_miss_replications, len(make_miss_effects))
    projected = float(np.nansum(list(hours.values())))
    if budget_hours is not None and projected > budget_hours and not force:
        raise RuntimeError(
            f"Projected compute {projected:.1f} h (lower bound; shot-selection excluded) exceeds "
            f"--budget-hours {budget_hours}. Per phase: {hours}. Reduce --replications/--permutations "
            "or pass --force."
        )

    if "null" in stages:
        run_scenarios_null_calibration(
            output_dir, structure, replications=null_replications, permutations=permutations,
            seed=seed, workers=workers)
    if "scenario" in stages:
        run_scenarios_power(
            output_dir, structure, scenarios=scenarios_scenarios, effects=scenarios_effects,
            replications=alternative_replications, permutations=permutations, seed=seed,
            workers=workers, joint_verdict=joint_verdict)
    if "mechanism" in stages:
        run_mechanism_power(
            output_dir, structure, effects=scenarios_effects, replications=alternative_replications,
            permutations=permutations, seed=seed, workers=workers)
    if "stage5" in stages:
        run_make_miss_power(
            output_dir, pdata, effects=make_miss_effects, replications=make_miss_replications,
            permutations=make_miss_permutations, seed=seed, workers=workers)
    if "selection" in stages:
        run_selection_power(
            output_dir, panel_path=os.path.join(selection_dir, "shot_selection_panel.csv"),
            effects=selection_effects, replications=alternative_replications,
            permutations=permutations, seed=seed, workers=workers)

    results_path = os.path.join(output_dir, "power_results.csv")
    results = pd.read_csv(results_path) if os.path.exists(results_path) else pd.DataFrame()
    if not results.empty:
        summary, mde = _write_power_outputs(
            output_dir, results, structure=structure, scenarios_dir=scenarios_dir,
            make_miss_dir=make_miss_dir, selection_dir=selection_dir)
        with open(os.path.join(output_dir, "readme_table.md"), "w", encoding="utf-8") as handle:
            handle.write(readme_table(mde))
    else:
        summary, mde = pd.DataFrame(), analytic
    if "null" in stages and not results.empty:
        null = results[results["analysis"] == "stage46_null"]
        if not null.empty:
            write_null_calibration(null, output_dir)

    files = [name for name in (
        "mde_table.csv", "measure_fit_costs.csv", "power_results.csv", "power_summary.csv",
        "power_curves.png", "null_calibration.csv", "readme_table.md",
    ) if os.path.isfile(os.path.join(output_dir, name))]
    metadata = {
        "status": "complete_for_requested_phases", "phase": phase, "seed": seed,
        "null_replications": null_replications, "alternative_replications": alternative_replications,
        "stage5_replications": make_miss_replications, "permutations": permutations,
        "stage5_permutations": make_miss_permutations, "workers": workers,
        "joint_verdict": joint_verdict, "stage46_scenarios": list(scenarios_scenarios),
        "stage46_effect_grid": list(scenarios_effects), "stage5_effect_grid": list(make_miss_effects),
        "stage48_effect_grid": list(selection_effects),
        "directional_components": [c.id for c in DIRECTIONAL_COMPONENTS],
        "holm_family_size": HOLM_FAMILY_SIZE,
        "holm_perm_reachable": HOLM_FAMILY_SIZE / (permutations + 1) <= ALPHA,
        "projected_hours_lower_bound": hours, "cost_seconds_per_draw": {
            k: v for k, v in costs.items() if k.startswith("seconds")},
        "libraries": _library_versions(), "files": files,
        "interpretation_note": (
            "MDE is on the planted scale. Scenario stage estimates are permutation-bias-corrected and "
            "attenuated relative to planted shifts (see recovery_ratio_mean). The simulator draws "
            "outcomes independently apart from the programmed links, so power is optimistic if real "
            "outcomes are correlated. The Holm criterion is a power criterion over the directional "
            "components, not the frozen verdict rule. Mechanism signatures are assumed; verify them."
        ),
    }
    with open(os.path.join(output_dir, "power_status.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    return {"status": metadata, "analytic_mde": analytic, "power_summary": summary, "mde_table": mde}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--phase", default="all",
        choices=("all", "analytic", "null", "scenario", "mechanism", "stage5", "selection", "smoke"))
    parser.add_argument("--replications", type=int)
    parser.add_argument("--permutations", type=int,
                        help="B for the scenario stage/4.8 fits (default 300). Permutation-p Holm is reported only when m/(B+1) <= 0.05, i.e. B >= 239 for the 12-component family.")
    parser.add_argument("--workers", type=int, help="Worker processes (default: 4 full, 1 smoke).")
    parser.add_argument("--seed", type=int, default=MASTER_SEED)
    parser.add_argument("--joint-verdict", action="store_true",
                        help="Also fit all 21 primary components to report the frozen verdict rule (2x cost).")
    parser.add_argument("--budget-hours", type=float,
                        help="Abort before computing if the projected hours (lower bound) exceed this.")
    parser.add_argument("--force", action="store_true", help="Run even if over --budget-hours.")
    args = parser.parse_args(argv)
    run_analysis(
        args.output_dir, phase=args.phase, replications=args.replications,
        permutations=args.permutations, workers=args.workers, seed=args.seed,
        joint_verdict=args.joint_verdict, budget_hours=args.budget_hours, force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
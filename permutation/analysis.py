"""Shot-level permutation stage models with within-player-game permutation inference."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .exposures import HOTNESS_MEASURES, exposures_for_groups, shot_row_exposures
from .permutation import ModelSpec, Panel, ShotTable, run_permutation_inference

# ``assisted`` is deliberately absent: assisted == True only ever occurs on
# made shots, so it records the shot result rather than a choice by the shooter.
BINARY_OUTCOMES = [
    "contested",
    "high_pressure",
    "catchAndShoot",
    "assigned_defender_changed",
]

CONTINUOUS_OUTCOMES = [
    "closestDefDist",
    "distance",
    "p_primary",
    "releaseTime",
]

COUNT_OUTCOMES = ["dribblesBefore"]

OUTCOME_FAMILY: Dict[str, str] = {
    **{name: "binomial" for name in BINARY_OUTCOMES},
    **{name: "gaussian" for name in CONTINUOUS_OUTCOMES},
    **{name: "poisson" for name in COUNT_OUTCOMES},
}

BASE_COVARIATES = ("player_prior_fg_pct", "shooter_minutesPlayedBefore")
# Shot clock and shot distance only. ``p_primary`` (vendor shot quality) is
# built from defender distance, contest level, catch-and-shoot and dribbles,
# so adjusting for it would condition on a function of the outcomes studied.
CONTEXT_CONTROLS = ("shotClock", "distance")
FACTORS = ("gameId", "period", "quarter_third")

MOVING_SHOT_COLUMNS = [
    "contested", "high_pressure", "catchAndShoot", "closestDefDist", "distance",
    "p_primary", "releaseTime", "dribblesBefore", "shotClock", "matchupDefId",
]

REQUIRED_COLUMNS = {
    "gameId", "canonical_player_id", "startFrame", "shotId", "Y_raw",
    "residual_primary", "player_prior_fg_pct", "shooter_minutesPlayedBefore",
    "prev_shot_make", "prior_make_streak", "prior3_fg_pct", "prior5_fg_pct",
    "prior3_residual_mean", "hot_ewma_resid", "closestDefDist", "contestLevel",
    "contested", "catchAndShoot", "dribblesBefore", "releaseTime", "distance",
    "p_primary", "shotClock", "matchupDefId", "period",
}


def _boolean(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float).where(series.notna())
    text = series.astype("string").str.strip().str.lower()
    out = text.isin(["true", "1", "yes", "y"]).astype(float)
    return out.where(text.isin(["true", "false", "1", "0", "yes", "no", "y", "n"]))


def prepare_permutation_data(df: pd.DataFrame) -> pd.DataFrame:
    """Sort shots and derive outcomes that are defensible at shot level.

    Blocked shots are set to missing for ``contested`` and ``high_pressure``.
    A block is a miss by construction (51 of 51 blocked shots missed), so
    including it as "pressure" would partly measure the shot result.
    """
    missing = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError(f"Permutation stage input is missing required columns: {missing}")

    d = df.sort_values(
        ["gameId", "canonical_player_id", "startFrame"], kind="mergesort"
    ).reset_index(drop=True)
    contest = d["contestLevel"].astype("string").str.strip().str.lower()
    not_blocked = contest.notna() & (contest != "blocked")
    d["contested"] = _boolean(d["contested"]).where(not_blocked)
    d["catchAndShoot"] = _boolean(d["catchAndShoot"])
    d["high_pressure"] = (contest == "plus").astype(float).where(not_blocked)
    d["matchupDefId"] = pd.to_numeric(d["matchupDefId"], errors="coerce")
    d["player_game_cluster"] = (
        d["gameId"].astype(str) + "::" + d["canonical_player_id"].astype(str)
    )
    return d


def assigned_defender_changed(matchup: np.ndarray, previous_slot: np.ndarray) -> np.ndarray:
    """1 if the assigned defender differs from the player's previous shot's."""
    has_previous = previous_slot >= 0
    previous = np.where(has_previous, matchup[np.where(has_previous, previous_slot, 0)], np.nan)
    valid = has_previous & np.isfinite(matchup) & np.isfinite(previous)
    out = np.full(len(matchup), np.nan)
    out[valid] = (matchup[valid] != previous[valid]).astype(float)
    return out


def build_shot_panel(prepared: pd.DataFrame) -> Tuple[Panel, float]:
    """Panel whose rows are shots; returns it with the max |exposure diff| vs input.

    The hotness exposures are recomputed from the shot sequence with the same
    code the permutation draws use. The difference to the hotness stage columns in
    the input is returned so the pipeline can fail loudly on any drift.
    """
    shots = ShotTable(prepared)
    frame = shots.frame

    previous_slot = np.full(shots.n, -1)
    for ix in shots.groups:
        previous_slot[ix[1:]] = ix[:-1]

    flat = exposures_for_groups(shots.y, shots.resid, shots.groups)
    observed = shot_row_exposures(flat, shots.groups, shots.n)
    max_diff = 0.0
    for name in HOTNESS_MEASURES:
        theirs = frame[name].to_numpy(float)
        ours = observed[name]
        if not np.array_equal(np.isfinite(theirs), np.isfinite(ours)):
            raise ValueError(f"Recomputed exposure {name!r} has a different missing pattern than the input.")
        both = np.isfinite(theirs)
        if both.any():
            max_diff = max(max_diff, float(np.abs(theirs[both] - ours[both]).max()))
    if max_diff > 1e-9:
        raise ValueError(f"Recomputed hotness exposures differ from the input by up to {max_diff:.3g}.")

    fixed = {
        name: pd.to_numeric(frame[name], errors="coerce").to_numpy(float)
        for name in BASE_COVARIATES
    }
    moving = {
        name: pd.to_numeric(frame[name], errors="coerce").to_numpy(float)
        for name in MOVING_SHOT_COLUMNS
    }
    factors = {
        name: pd.factorize(frame[name].astype(str))[0] for name in FACTORS
    }
    player_codes = pd.factorize(frame["canonical_player_id"])[0]

    panel = Panel(
        name="shot",
        shots=shots,
        group=shots.group_of,
        k=shots.slot,
        absorb=player_codes,
        cluster=shots.group_of,
        fixed=fixed,
        factors=factors,
        moving=moving,
        derived={
            "assigned_defender_changed": lambda cols: assigned_defender_changed(
                cols["matchupDefId"], previous_slot
            )
        },
    )
    return panel, max_diff


def shot_model_specs() -> List[ModelSpec]:
    specs = []
    for outcome, family in OUTCOME_FAMILY.items():
        specs.append(ModelSpec(
            outcome, family, "baseline_fixed_effects", BASE_COVARIATES, FACTORS
        ))
        context = tuple(c for c in CONTEXT_CONTROLS if c != outcome)
        specs.append(ModelSpec(
            outcome, family, "shot_context_conditional", BASE_COVARIATES + context, FACTORS
        ))
    return specs


def outcome_coverage(prepared: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    cols = panel.materialize(None)
    rows = []
    for outcome, family in OUTCOME_FAMILY.items():
        y = pd.Series(cols[outcome])
        rows.append({
            "outcome": outcome,
            "family": family,
            "n_nonmissing": int(y.notna().sum()),
            "n_total": int(len(y)),
            "n_events_or_mean": float(y.mean()) if y.notna().any() else np.nan,
        })
    return pd.DataFrame(rows)


def run_shot_conditioned_models(
    prepared: pd.DataFrame,
    n_permutations: int = 1000,
    seed: int = 20260918,
    progress: Optional[Callable[[int, int], None]] = None,
    return_null: bool = False,
):
    """Fit every outcome x hotness-measure model and its permutation null.

    Returns ``(estimates, coverage, max_exposure_diff)``, plus the permutation
    draws as a fourth element when ``return_null`` is true.
    """
    panel, max_diff = build_shot_panel(prepared)
    result = run_permutation_inference(
        panel, shot_model_specs(), n_permutations, seed,
        progress=progress, return_null=return_null,
    )
    estimates, draws = result if return_null else (result, None)
    coverage = outcome_coverage(prepared, panel)
    if return_null:
        return estimates, coverage, max_diff, draws
    return estimates, coverage, max_diff


def permutation_limitations() -> List[str]:
    return [
        "Shot-only records contain no complete at-risk player-possession or all-touch denominator, so ball-access questions are answered only in the separate tracking-enabled panel.",
        "Shot-level defender distance, contest and matchup identity describe only attempts that occurred; they cannot establish defensive pressure on possessions without a shot.",
        "Inference is a within-player-game permutation test in which whole shots are exchangeable. It removes the finite-sequence bias of the fixed-effects estimator but does not reproduce real serial dependence in shot characteristics (for example consecutive shots from similar spots).",
        "The models do not include score-margin or explicit lineup controls; shot-context adjustment is limited to shot clock and shot distance.",
        "BH q-values correct across the six hotness measures within each outcome and specification, not across outcomes. With nine outcomes and six measures, a few small p-values are expected by chance.",
        "Estimates are pooled associations conditional on observed attempts, not causal mediation estimates, and the 10-game sample limits precision.",
    ]

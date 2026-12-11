"""Checks that the coach tool's p-values and power statements can be trusted.

Three simulations on the real game structure (same players, games, shot orders
and number of guarded moments):

* **Null calibration.** Defender distances are shuffled within each
  player-game, which removes any link to the shooter's makes. A calibrated test
  rejects at the 5% level about 5% of the time.
* **Simulated shooting.** Makes and misses are redrawn independently at each
  shot's expected-make probability, keeping the real defender distances and
  their in-game time trends. This is the null the tool tests: guarding does not
  depend on the order of makes.
* **Planted response.** Defenders are moved closer by a fixed amount on every
  moment the player is hot in the real order. The share of runs that detect it
  is the tool's power for that size of response.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .defense_response import Metric, ShotTable, _hot_flags, HOT_RULES, defensive_response


def _rerun(rows: pd.DataFrame, shots: ShotTable, metric: Metric, rule: str,
           n_permutations: int, seed: int) -> float:
    res = defensive_response(rows, shots, metric, by="league", rule=rule,
                             n_permutations=n_permutations, seed=seed)
    return float(res["p_value"].iloc[0])


def null_calibration(rows: pd.DataFrame, shots: ShotTable, metric: Metric, rule: str = "streak2",
                     n_sim: int = 100, n_permutations: int = 199, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    p = []
    for i in range(n_sim):
        sim = rows.copy()
        sim["value"] = sim.groupby("group")["value"].transform(
            lambda v: v.to_numpy()[rng.permutation(len(v))])
        p.append(_rerun(sim, shots, metric, rule, n_permutations, seed + 1000 + i))
    p = np.array(p)
    return {"n_sim": n_sim, "rejection_rate_05": float(np.mean(p <= 0.05)),
            "rejection_rate_10": float(np.mean(p <= 0.10))}


def planted_power(rows: pd.DataFrame, shots: ShotTable, metric: Metric, shift: float,
                  rule: str = "streak2", n_sim: int = 50, n_permutations: int = 199,
                  seed: int = 11) -> dict:
    """``shift`` is in raw metric units (feet, or a probability for contest flags)."""
    rng = np.random.default_rng(seed)
    min_prior = HOT_RULES[rule][3]
    flat_index = shots.offsets[rows["group"].to_numpy()] + rows["k"].to_numpy()
    hot = _hot_flags(shots.flat_exposures(None), flat_index, rule) & (rows["k"].to_numpy() >= min_prior)
    p = []
    for i in range(n_sim):
        sim = rows.copy()
        sim["value"] = sim.groupby("group")["value"].transform(
            lambda v: v.to_numpy()[rng.permutation(len(v))])
        sim.loc[hot, "value"] = sim.loc[hot, "value"] - shift
        p.append(_rerun(sim, shots, metric, rule, n_permutations, seed + 2000 + i))
    p = np.array(p)
    return {"shift": shift, "n_sim": n_sim, "power_05": float(np.mean(p <= 0.05))}


def outcome_null_calibration(rows: pd.DataFrame, shots: ShotTable, metric: Metric, rule: str = "streak2",
                             n_sim: int = 100, n_permutations: int = 199, seed: int = 17) -> dict:
    """Redraw every make/miss as Bernoulli(p_primary); real guarding values untouched."""
    rng = np.random.default_rng(seed)
    p_make = pd.to_numeric(shots.frame["p_primary"], errors="coerce").to_numpy(float)
    p_make = np.where(np.isfinite(p_make), p_make, np.nanmean(p_make))
    p = []
    for i in range(n_sim):
        sim = copy.copy(shots)
        sim.y = (rng.random(shots.n) < p_make).astype(float)
        sim.resid = sim.y - p_make
        p.append(_rerun(rows, sim, metric, rule, n_permutations, seed + 3000 + i))
    p = np.array(p)
    return {"n_sim": n_sim, "rejection_rate_05": float(np.mean(p <= 0.05)),
            "rejection_rate_10": float(np.mean(p <= 0.10))}

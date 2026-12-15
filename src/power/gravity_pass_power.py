"""Power and MDE for the gravity and pass-access tests.

    python -m power.gravity_pass_power [--replications 100] [--permutations 100] [--workers 4]

Five headline tests are simulated, each in its own family as the gravity stage reports it:

==========================================  ==========  =======  ===========
test                                        model       family   planted on
==========================================  ==========  =======  ===========
gravity_all ~ hotness z (anomaly q)         gaussian    4        outcome SD per SD of z
gravity_all ~ prior make streak             gaussian    3        outcome SD per SD of streak
help_gravity_offball ~ hotness z            gaussian    5        outcome SD per SD of z
any_pass_received ~ hotness z               binomial    5        log-odds per SD of z
receiver choice (all sets) ~ hotness z      cond. logit 5        log-odds per SD of z
==========================================  ==========  =======  ===========

Data generation keeps the real games, players, shot order and hotness:

* gaussian: the real outcome is split into a context fit (player-game mean plus
  the model's controls) and a residual. Residuals are shuffled within each
  player-game, which removes any real hotness link, and
  ``effect * outcome_sd * standardised exposure`` is added.
* binomial: each player keeps their real pass rate; outcomes are redrawn with a
  per-SD log-odds shift on hotness.
* receiver choice: a conditional logit without hotness (minutes played plus
  player-game effects) is fitted to the real passes; each pass's receiver is
  redrawn from those utilities plus the per-SD hotness shift.

Every simulated dataset is then tested exactly as the gravity stage tests the real data:
observed fit, within-player-game shot re-ordering with hotness recomputed, and
the bias-corrected estimate. Detection uses two-sided p-values because the
Gravity stage tests are two-sided. The headline is the normal-approximation p
(``z = estimate / null_sd``) Holm-adjusted within the test's family; only the
planted test carries signal, so Holm's multiplier for it is the family size.
The permutation-p version is reported when ``m / (B + 1) <= 0.05``.

Residuals are shuffled independently of time within a game, so serial
correlation is lost: like the scenario stage simulator, these MDEs are optimistic.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from permutation.permutation import ModelSpec, fit_model
from scenarios.anomaly import ANOMALY_DEFINITIONS, anomaly_at, flat_anomaly
from power import power as P

DEFAULT_OUTPUT_DIR = "output/power_gravity_pass"
MASTER_SEED = 490_047
ALPHA = P.ALPHA

GRAVITY_GRID = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15)
PASS_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)

# test_id: (kind, outcome, exposure source, exposure name, family size, grid, natural unit)
TESTS: dict[str, dict[str, Any]] = {
    "stage47.gravity_all.z_q": dict(
        kind="gravity", outcome="gravity_all", source="anomaly_q", exposure="z",
        family_size=4, grid=GRAVITY_GRID, unit="gravity units per SD"),
    "stage47.gravity_all.prior_make_streak": dict(
        kind="gravity", outcome="gravity_all", source="observable", exposure="prior_make_streak",
        family_size=3, grid=GRAVITY_GRID, unit="gravity units per SD"),
    "stage47.help_gravity_offball.z_q": dict(
        kind="gravity", outcome="help_gravity_offball", source="anomaly_q", exposure="z",
        family_size=5, grid=GRAVITY_GRID, unit="gravity units per SD"),
    "stage47.any_pass_received": dict(
        kind="any_pass", outcome="any_pass_received", family_size=5, grid=PASS_GRID, unit="OR per SD"),
    "stage47.receiver_choice_all_sets": dict(
        kind="choice", outcome="chosen", family_size=5, grid=PASS_GRID, unit="OR per SD"),
}
TEST_ORDER = tuple(TESTS)
ANY_PASS_SPEC = ModelSpec(
    "any_pass_received", "binomial", "chance_start_player_fe",
    ("minutesPlayedBefore", "log_exposure"), ("gameId", "period", "chance_startType"),
)

_STATE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Data: built once per process from the hotness stage and the gravity stage outputs.
# ---------------------------------------------------------------------------

def load_inputs(gravity_dir: str = "output/gravity") -> dict[str, pd.DataFrame]:
    from scenarios.shots import HOTNESS_HOTNESS_CSV

    paths = {
        "player_chances": os.path.join(gravity_dir, "gravity_player_chances.csv.gz"),
        "opportunity": os.path.join(gravity_dir, "pass_access_opportunity_panel.csv"),
        "choice": os.path.join(gravity_dir, "pass_access_choice_panel.csv"),
    }
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Run scripts/run_gravity.py and scripts/run_pass_access.py first; missing {missing}.")
    frames = {name: pd.read_csv(path, low_memory=False) for name, path in paths.items()}
    frames["hotness"] = pd.read_csv(HOTNESS_HOTNESS_CSV, low_memory=False)
    return frames


def _build(frames: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    from scenarios.opportunity import load_shot_table
    from gravity import gravity as G
    from gravity import pass_access as PA

    shots = load_shot_table(frames["hotness"])
    state: dict[str, Any] = {"shots": shots}
    observed_flat = flat_anomaly(shots, ANOMALY_DEFINITIONS["q"])

    panel, _ = G._make_gravity_model_panel(frames["player_chances"], shots)
    state["gravity_panel"] = panel
    state["gravity_cols"] = panel.materialize(None)
    state["gravity_exposure"] = {
        "observable": panel.exposures(shots.flat_exposures(None)),
        "anomaly_q": anomaly_at(observed_flat, panel.flat_index),
    }

    chance = PA._make_chance_model_panel(frames["opportunity"], shots)
    state["chance_panel"] = chance["model_panel"]
    state["chance_index"] = PA._flat_index(chance["frame"], shots)
    state["chance_cols"] = chance["model_panel"].materialize(None)

    sets = PA._eligible_choice_sets(frames["choice"], tracking=False)
    state["choice_sets"] = sets
    state["choice_index"] = PA._flat_index(sets, shots)
    return state


def _state() -> dict[str, Any]:
    if "built" not in _STATE:
        _STATE["built"] = _build(P._WORKER_STATE["frames"])
    return _STATE["built"]


def _standardise(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    out = np.full(values.shape, np.nan)
    if finite.sum() < 2:
        return out
    sd = float(values[finite].std())
    if sd <= 0:
        raise ValueError("Exposure has no variation.")
    out[finite] = (values[finite] - values[finite].mean()) / sd
    return out


def _gravity_specs() -> list[ModelSpec]:
    numeric = (
        "player_x_ft_all", "player_y_ft_all", "ball_x_ft_all", "ball_y_ft_all",
        "player_ball_distance_ft_all", "teammate_nearest_distance_ft_all",
        "teammate_mean_distance_ft_all", "elapsed_seconds_all", "shot_clock_remaining_all",
        "on_ball_frame_share",
    )
    factors = ("period", "quarter_third", "chance_startType", "transition",
               "mode_possession_phase", "mode_current_action")
    return [ModelSpec(o, "gaussian", "player_game_fe_spatial_context", numeric, factors)
            for o in ("gravity_all", "help_gravity_offball")]


# ---------------------------------------------------------------------------
# Simulators
# ---------------------------------------------------------------------------

def _context_split(panel, cols: Mapping[str, np.ndarray], spec: ModelSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return (context fit, residual) for the outcome: player-game FE plus controls, by OLS."""
    y = np.asarray(cols[spec.outcome], dtype=float)
    blocks = [np.asarray(cols[c], dtype=float)[:, None] for c in spec.covariates]
    for name in spec.factors:
        codes = np.asarray(panel.factors[name])
        levels = np.unique(codes)
        blocks.append((codes[:, None] == levels[1:][None, :]).astype(float))
    X = np.hstack(blocks) if blocks else np.empty((len(y), 0))
    rows = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    groups = np.asarray(panel.absorb)
    fit = np.full(len(y), np.nan)
    if rows.sum() == 0:
        return fit, np.full(len(y), np.nan)
    g = groups[rows]
    yr, Xr = y[rows], X[rows]

    def demean(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        frame = pd.DataFrame(a)
        means = frame.groupby(g).transform("mean").to_numpy()
        return a - means, means

    yd, ym = demean(yr[:, None])
    Xd, Xm = demean(Xr)
    keep = Xd.std(axis=0) > 1e-12
    beta = np.linalg.lstsq(Xd[:, keep], yd[:, 0], rcond=None)[0] if keep.any() else np.zeros(0)
    resid = yd[:, 0] - (Xd[:, keep] @ beta if keep.any() else 0.0)
    fit[rows] = yr - resid
    out_resid = np.full(len(y), np.nan)
    out_resid[rows] = resid
    return fit, out_resid


def _shuffle_within(values: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = values.copy()
    valid = np.isfinite(values)
    for g in np.unique(groups[valid]):
        ix = np.flatnonzero(valid & (groups == g))
        out[ix] = values[rng.permutation(ix)]
    return out


def simulate_gravity(test: Mapping[str, Any], effect: float, rng: np.random.Generator) -> np.ndarray:
    st = _state()
    panel, cols = st["gravity_panel"], st["gravity_cols"]
    spec = next(s for s in _gravity_specs() if s.outcome == test["outcome"])
    key = ("context", test["outcome"])
    if key not in st:
        st[key] = _context_split(panel, cols, spec)
    fit, resid = st[key]
    exposure = st["gravity_exposure"][test["source"]][test["exposure"]]
    x = _standardise(np.where(np.isfinite(fit), exposure, np.nan))
    y = np.asarray(cols[test["outcome"]], dtype=float).copy()
    sd = float(np.nanstd(y[np.isfinite(fit)]))
    simulated = fit + _shuffle_within(resid, np.asarray(panel.absorb), rng)
    simulated = simulated + np.where(np.isfinite(x), effect * sd * x, 0.0)
    y[np.isfinite(fit)] = simulated[np.isfinite(fit)]
    return y


def simulate_any_pass(effect: float, rng: np.random.Generator) -> np.ndarray:
    st = _state()
    panel, cols = st["chance_panel"], st["chance_cols"]
    y = np.asarray(cols["any_pass_received"], dtype=float).copy()
    z = anomaly_at(flat_anomaly(st["shots"], ANOMALY_DEFINITIONS["q"]), st["chance_index"])["z"]
    x = _standardise(z)
    valid = np.isfinite(x) & np.isfinite(y)
    absorb = np.asarray(panel.absorb)
    prob = np.full(len(y), np.nan)
    for g in np.unique(absorb[valid]):
        mask = valid & (absorb == g)
        linear = effect * x[mask]
        prob[mask] = expit(P._logit_intercept_for_mean(linear, float(y[mask].mean())) + linear)
    y[valid] = (rng.random(int(valid.sum())) < prob[valid]).astype(float)
    return y


def _choice_baseline(sets: pd.DataFrame) -> np.ndarray:
    """Utilities from a conditional logit of the real receiver on minutes + player-game effects."""
    order = np.argsort(sets["choice_set_id"].astype(str).to_numpy(), kind="stable")
    data = sets.iloc[order].reset_index(drop=True)
    minutes = pd.to_numeric(data["minutesPlayedBefore"], errors="coerce").to_numpy(float)
    minutes = (minutes - minutes.mean()) / minutes.std()
    codes = pd.factorize(data["choice_set_id"], sort=True)[0]
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    players = pd.factorize(data["player_game_id"], sort=True)[0]
    design = np.column_stack([minutes, np.eye(players.max() + 1)[players][:, 1:]])
    penalty = np.full(design.shape[1], 0.01)
    penalty[0] = 1e-4
    chosen = data["chosen"].to_numpy(float)

    def objective(beta):
        s = design @ beta
        m = np.maximum.reduceat(s, starts)
        e = np.exp(s - m[codes])
        d = np.bincount(codes, weights=e, minlength=len(starts))
        p = e / d[codes]
        loss = float(np.sum(m + np.log(d)) - s @ chosen) + 0.5 * float(penalty @ (beta * beta))
        return loss, design.T @ (p - chosen) + penalty * beta

    res = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1000, "ftol": 1e-9, "gtol": 1e-6})
    util = np.empty(len(sets))
    util[order] = design @ res.x
    return util


def simulate_choice(effect: float, rng: np.random.Generator) -> pd.DataFrame:
    st = _state()
    sets = st["choice_sets"]
    if "choice_baseline" not in st:
        st["choice_baseline"] = _choice_baseline(sets)
    z = anomaly_at(flat_anomaly(st["shots"], ANOMALY_DEFINITIONS["q"]), st["choice_index"])["z"]
    utility = st["choice_baseline"] + effect * _standardise(z) + rng.gumbel(size=len(sets))
    frame = sets.copy()
    best = pd.Series(utility).groupby(frame["choice_set_id"].to_numpy()).transform("max").to_numpy()
    frame["chosen"] = (utility == best).astype(int)
    return frame


# ---------------------------------------------------------------------------
# Tests: the gravity stage statistic under its shot re-ordering null
# ---------------------------------------------------------------------------

def run_test(test_id: str, data: Any, permutations: int, rng: np.random.Generator) -> dict[str, Any]:
    from gravity import pass_access as PA

    test = TESTS[test_id]
    st = _state()
    shots = st["shots"]

    if test["kind"] == "gravity":
        panel = st["gravity_panel"]
        cols = dict(st["gravity_cols"])
        cols[test["outcome"]] = data
        spec = next(s for s in _gravity_specs() if s.outcome == test["outcome"])

        def fit(perm):
            if perm is None:
                exposure = st["gravity_exposure"][test["source"]][test["exposure"]]
            elif test["source"] == "observable":
                exposure = panel.exposures(shots.flat_exposures(perm))[test["exposure"]]
            else:
                exposure = anomaly_at(flat_anomaly(shots, ANOMALY_DEFINITIONS["q"], perm), panel.flat_index)["z"]
            result = fit_model(panel, cols, exposure=exposure, spec=spec)
            return result["statistic"] if result["status"] == "ok" else math.nan
    elif test["kind"] == "any_pass":
        panel = st["chance_panel"]
        cols = dict(st["chance_cols"])
        cols["any_pass_received"] = data

        def fit(perm):
            z = anomaly_at(flat_anomaly(shots, ANOMALY_DEFINITIONS["q"], perm), st["chance_index"])["z"]
            result = fit_model(panel, cols, exposure=z, spec=ANY_PASS_SPEC)
            return result["statistic"] if result["status"] == "ok" else math.nan
    else:
        def fit(perm):
            z = anomaly_at(flat_anomaly(shots, ANOMALY_DEFINITIONS["q"], perm), st["choice_index"])["z"]
            try:
                result = PA._fit_choice_model(data, z)
            except (RuntimeError, ValueError):
                return math.nan
            return result["statistic"] if result["status"] == "ok" else math.nan

    observed = fit(None)
    if not math.isfinite(observed):
        return {"status": "observed_fit_failed", "observed": math.nan, "null_mean": math.nan,
                "null_sd": math.nan, "perm_p": math.nan, "n_permutations": 0}
    draws = np.array([fit(shots.draw(rng)) for _ in range(permutations)])
    valid = draws[np.isfinite(draws)]
    if len(valid) < 2:
        return {"status": "insufficient_null", "observed": observed, "null_mean": math.nan,
                "null_sd": math.nan, "perm_p": math.nan, "n_permutations": int(len(valid))}
    return {"status": "ok", "observed": float(observed), "null_mean": float(valid.mean()),
            "null_sd": float(valid.std(ddof=1)), "perm_p": P._two_sided_rank_p(observed, valid),
            "n_permutations": int(len(valid))}


def _record(test_id: str, effect: float, replication: int, seed: int, permutations: int,
            result: Mapping[str, Any]) -> dict[str, Any]:
    m = TESTS[test_id]["family_size"]
    ok = result["status"] == "ok"
    estimate = result["observed"] - result["null_mean"] if ok else math.nan
    normal = float(2 * norm.sf(abs(estimate / result["null_sd"]))) if ok and result["null_sd"] > 0 else math.nan
    right_sign = effect == 0 or (ok and estimate > 0)
    holm = math.nan if math.isnan(normal) else min(1.0, m * normal)
    perm = result["perm_p"]
    perm_holm = math.nan if not ok or math.isnan(perm) else min(1.0, m * perm)
    reachable = m / (permutations + 1) <= ALPHA
    return {
        "analysis": "stage47_power", "test_id": test_id, "scenario": TESTS[test_id]["kind"],
        "effect_size": float(effect), "planted_effect": float(effect), "replication": replication,
        "seed": seed, "status": result["status"], "n_permutations": result["n_permutations"],
        "unadjusted_p": perm, "support_p": perm, "normal_p": normal,
        "estimate": result["observed"], "null_mean": result["null_mean"], "null_sd": result["null_sd"],
        "recovered_estimate": estimate,
        "recovery_ratio": estimate / effect if effect and math.isfinite(estimate) else math.nan,
        "unadjusted_detected": bool(ok and perm <= ALPHA and right_sign),
        "component_holm_p": holm,
        "component_holm_detected": bool(ok and holm <= ALPHA and right_sign),
        "component_holm_perm_p": perm_holm,
        "component_holm_perm_detected": (bool(perm_holm <= ALPHA and right_sign)
                                         if reachable and not math.isnan(perm_holm) else math.nan),
    }


def _worker(job: tuple[str, float, int]) -> dict[str, Any]:
    test_id, effect, replication = job
    master = int(P._WORKER_STATE["seed"])
    permutations = int(P._WORKER_STATE["permutations"])
    index = TEST_ORDER.index(test_id)
    key = P._effect_key(effect)
    sim_seed = P._seed(master, 47, index, key, replication)
    rng = np.random.default_rng(sim_seed)
    test = TESTS[test_id]
    if test["kind"] == "gravity":
        data = simulate_gravity(test, effect, rng)
    elif test["kind"] == "any_pass":
        data = simulate_any_pass(effect, rng)
    else:
        data = simulate_choice(effect, rng)
    result = run_test(test_id, data, permutations, np.random.default_rng(P._seed(master, 48, index, key, replication)))
    return _record(test_id, effect, replication, sim_seed, permutations, result)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def observed_rows(gravity_dir: str = "output/gravity") -> dict[str, dict[str, float]]:
    """Observed bias-corrected estimates on the simulated scale (outcome SD or log-odds)."""
    g = pd.read_csv(os.path.join(gravity_dir, "gravity_permutation_estimates.csv"))
    pa = pd.read_csv(os.path.join(gravity_dir, "pass_access_estimates.csv"))
    pc = pd.read_csv(os.path.join(gravity_dir, "gravity_player_chances.csv.gz"), low_memory=False)
    out = {}
    for test_id, t in TESTS.items():
        if t["kind"] == "gravity":
            label = "z_q" if t["exposure"] == "z" else t["exposure"]
            row = g[(g.outcome == t["outcome"]) & (g.label == label)].iloc[0]
            sd = float(pd.to_numeric(pc[t["outcome"]], errors="coerce").std())
            out[test_id] = dict(estimate=row.bias_corrected_effect / sd, null_sd=row.null_sd / sd, outcome_sd=sd)
        else:
            model = "any_pass_received" if t["kind"] == "any_pass" else "receiver_choice_hotness_all_sets"
            row = pa[pa.model == model].iloc[0]
            out[test_id] = dict(estimate=row.bias_corrected_log_scale, null_sd=row.null_sd, outcome_sd=math.nan)
    return out


def summarise(output_dir: str, gravity_dir: str = "output/gravity") -> pd.DataFrame:
    results = pd.read_csv(os.path.join(output_dir, "power_results.csv"))
    summary = P.summarize_power(results)
    summary.to_csv(os.path.join(output_dir, "power_summary.csv"), index=False)
    observed = observed_rows(gravity_dir)
    rows = []
    for test_id, t in TESTS.items():
        group = summary[summary.test_id == test_id]
        unadj = P._interpolated_mde(group, "power_unadjusted")
        holm = P._interpolated_mde(group, "power_component_holm")
        obs = observed[test_id]
        null_rate = group.loc[group.effect_size == 0, "power_unadjusted"]
        recov = group.loc[group.effect_size > 0, "mean_recovery_ratio"].mean()

        def natural(v):
            if math.isnan(v):
                return math.nan
            return v * obs["outcome_sd"] if t["kind"] == "gravity" else math.exp(v)

        rows.append({
            "test_id": test_id, "family_size": t["family_size"], "unit": t["unit"],
            "observed_effect_model": obs["estimate"], "null_sd_model": obs["null_sd"],
            "observed_ci_low_model": obs["estimate"] - 1.959963984540054 * obs["null_sd"],
            "observed_ci_high_model": obs["estimate"] + 1.959963984540054 * obs["null_sd"],
            "mde_unadjusted_80_model": unadj.value, "mde_unadjusted_80_status": unadj.status,
            "mde_family_80_model": holm.value, "mde_family_80_status": holm.status,
            "mde_family_80_natural": natural(holm.value),
            "mde_analytic_family_model": (norm.ppf(1 - ALPHA / (2 * t["family_size"])) + norm.ppf(P.TARGET_POWER)) * obs["null_sd"],
            "null_rejection_rate": float(null_rate.iloc[0]) if len(null_rate) else math.nan,
            "recovery_ratio_mean": recov,
            "max_unidentified_rate": float(group.unidentified_rate.max()) if len(group) else math.nan,
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(output_dir, "mde_table.csv"), index=False)
    return table


def run(output_dir: str, *, replications: int, permutations: int, workers: int, seed: int,
        tests: Sequence[str] = TEST_ORDER, gravity_dir: str = "output/gravity") -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "power_results.csv")
    completed = P._read_completed(path)
    jobs = [(t, float(e), r) for t in tests for e in TESTS[t]["grid"] for r in range(replications)
            if ("stage47_power", t, float(e), r) not in completed]
    started = time.time()
    frames = load_inputs(gravity_dir)
    done = 0
    for row in P._map_jobs(_worker, jobs, workers=workers,
                           context={"frames": frames, "seed": seed, "permutations": permutations}):
        P._append_rows(path, [row])
        done += 1
        if done % 50 == 0:
            print(f"{done}/{len(jobs)} replications, {time.time() - started:.0f} s", flush=True)
    table = summarise(output_dir, gravity_dir)
    with open(os.path.join(output_dir, "power_status.json"), "w", encoding="utf-8") as f:
        json.dump({"replications": replications, "permutations": permutations, "seed": seed,
                   "tests": list(tests), "elapsed_seconds": round(time.time() - started, 1),
                   "criterion": "two-sided normal-approximation p, Holm within the gravity stage family",
                   "families": {t: TESTS[t]["family_size"] for t in tests}}, f, indent=2)
    return table


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--gravity-dir", default="output/gravity")
    p.add_argument("--replications", type=int, default=100)
    p.add_argument("--permutations", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=MASTER_SEED)
    p.add_argument("--tests", nargs="*", choices=TEST_ORDER, default=list(TEST_ORDER))
    p.add_argument("--smoke", action="store_true", help="3 replications, 19 permutations, 1 worker.")
    a = p.parse_args(argv)
    if a.smoke:
        a.replications, a.permutations, a.workers = 3, 19, 1
    table = run(a.output_dir, replications=a.replications, permutations=a.permutations,
                workers=a.workers, seed=a.seed, tests=a.tests, gravity_dir=a.gravity_dir)
    pd.set_option("display.width", 200)
    print(table.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

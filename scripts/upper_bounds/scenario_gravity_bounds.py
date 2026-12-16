"""Bounds (lower and upper) for the scenario components and the gravity and pass tests.

Three routes per test, all read from saved outputs (nothing is refit):

1. Null-spread interval (what the pipeline already reports): estimate +/- z * null SD,
   in natural units. The 90% interval doubles as the TOST equivalence bound: the
   smallest margin m for which "the effect lies inside +/- m" is accepted at the 5% level.
2. De-attenuated interval: the same limits divided by the mean recovery ratio from the
   power study, i.e. on the scale of the true (planted) shift rather than the
   bias-corrected statistic.
3. Neyman inversion of the power simulations: for each planted effect on the power
   grid the simulations give the distribution of the estimate. The one-sided 95% bound
   is the largest planted effect (in the hypothesised direction) whose simulated
   estimates still reach the observed value at least 5% of the time.

Writes output/upper_bounds/scenario_bounds.csv and gravity_pass_bounds.csv.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "output")
OUT = os.path.join(RES, "upper_bounds")
Z95, Z90 = 1.959963984540054, 1.6448536269514722

# Outcome SDs used by the scenario simulator (std of the measure in the scenario panel);
# recomputed here from output/scenarios panels, they match the power-study conversions.
PANEL_OF = {"shot_defender_distance": "shot", "p_primary": "shot", "touch_defender_distance": "touch",
            "catch_dist_to_hoop": "touch", "denial_share": "opportunity"}
PP = {"p_primary", "denial_share"}


def outcome_sd(measure: str) -> float:
    panel = PANEL_OF[measure]
    path = os.path.join(RES, "scenarios", f"{panel}_panel.csv")
    values = pd.read_csv(path, usecols=[measure])[measure].to_numpy(float)
    return float(np.nanstd(values))


def to_natural(x, kind, factor):
    x = np.asarray(x, float)
    return np.exp(x) if kind == "ratio" else x * factor


def neyman_bound(sims: pd.DataFrame, observed: float, sign: float) -> tuple[float, str]:
    """Largest planted |effect| (model scale) in direction ``sign`` consistent with ``observed``.

    ``sims`` has columns effect_size (>= 0, planted = sign * effect_size) and estimate.
    Consistent at one-sided 5%: P_delta(estimate reaches observed towards 0) >= 5%.
    """
    rows = []
    for eff, g in sims.groupby("effect_size"):
        est = g["estimate"].dropna().to_numpy(float)
        if len(est) < 20:
            continue
        # tail probability that the estimate is no further in the planted direction than observed
        tail = np.mean(sign * est <= sign * observed)
        rows.append((float(eff), tail))
    if not rows:
        return math.nan, "no_sims"
    grid = pd.DataFrame(rows, columns=["eff", "tail"]).sort_values("eff")
    ok = grid["tail"] >= 0.05
    if ok.all():
        return float(grid["eff"].max()), "beyond_grid"
    first_bad = int(np.argmax(~ok.to_numpy()))
    if first_bad == 0:
        return 0.0, "rejects_zero"
    e0, t0 = grid.iloc[first_bad - 1]
    e1, t1 = grid.iloc[first_bad]
    return float(e0 + (t0 - 0.05) / (t0 - t1) * (e1 - e0)), "ok"


def two_sided_bounds(est: float, sd: float, rec: float, sign: float, neyman_model: float = np.nan,
                     neyman_status: str = "") -> dict:
    """One-sided 95% limits on both sides, model (planted) scale, with the route used for each.

    The hypothesised side (``sign``) uses the power-simulation bound when there is one; the
    simulations plant effects only in that direction, so the other side uses the 90% null-spread
    limit divided by the mean recovery ratio. Components with no hypothesised direction, or no
    recovery ratio, use the 90% null-spread limits as they are (the bias-corrected scale).
    """
    deatt = np.isfinite(rec) and rec > 0
    scale = rec if deatt else 1.0
    lo, hi = (est - Z90 * sd) / scale, (est + Z90 * sd) / scale
    spread = "null spread, de-attenuated" if deatt else "null spread"
    out = dict(lower=lo, upper=hi, route_lower=spread, route_upper=spread)
    if sign and np.isfinite(neyman_model):
        route = "power-simulation inversion" + ("" if neyman_status in ("", "ok") else f" ({neyman_status})")
        side = "upper" if sign > 0 else "lower"
        out[side], out[f"route_{side}"] = neyman_model, route
    return out


def _add_bounds(row: dict, bounds: dict, kind: str, factor: float) -> None:
    row.update(bound95_lower_model=bounds["lower"], bound95_upper_model=bounds["upper"],
               bound95_lower=float(to_natural(bounds["lower"], kind, factor)),
               bound95_upper=float(to_natural(bounds["upper"], kind, factor)),
               bound_route_lower=bounds["route_lower"], bound_route_upper=bounds["route_upper"])


def scenario_bounds() -> pd.DataFrame:
    comp = pd.read_csv(os.path.join(RES, "scenarios", "component_estimates.csv"))
    comp = comp[comp["primary"].astype(str).str.lower() == "true"] if "primary" in comp else comp
    mde = pd.read_csv(os.path.join(RES, "power", "mde_table.csv")).set_index("test_id")
    power = pd.read_csv(os.path.join(RES, "power", "power_results.csv"), low_memory=False,
                        usecols=["analysis", "test_id", "effect_size", "status", "estimate"])
    power = power[power["status"] == "ok"]
    out = []
    for _, r in comp.iterrows():
        cid, measure, family = r["component"], r["measure"], r["family"]
        if family == "gaussian":
            kind, factor = "linear", outcome_sd(measure) * (100.0 if measure in PP else 1.0)
            unit = "pp" if measure in PP else "ft"
        else:
            kind, factor, unit = "ratio", 1.0, "OR" if family == "binomial" else "IRR"
        est, sd = float(r["estimate"]), float(r["null_sd"])
        row = dict(test=cid, family="stage46", measure=measure, direction=r["direction"], unit=unit,
                   model_to_natural=factor if kind == "linear" else np.nan,
                   estimate=to_natural(est, kind, factor),
                   ci95_low=to_natural(est - Z95 * sd, kind, factor),
                   ci95_high=to_natural(est + Z95 * sd, kind, factor),
                   ci90_low=to_natural(est - Z90 * sd, kind, factor),
                   ci90_high=to_natural(est + Z90 * sd, kind, factor))
        rec = float(mde["recovery_ratio_mean"].get(cid, np.nan)) if cid in mde.index else np.nan
        row["recovery_ratio"] = rec
        if np.isfinite(rec) and rec > 0:
            row["deatt_ci90_low"] = to_natural((est - Z90 * sd) / rec, kind, factor)
            row["deatt_ci90_high"] = to_natural((est + Z90 * sd) / rec, kind, factor)
        sign = {"increase": 1.0, "decrease": -1.0}.get(r["direction"], 0.0)
        if sign:
            sims = power[(power["test_id"] == cid) & power["analysis"].isin(["stage46_power", "stage46_null"])]
            b, status = neyman_bound(sims, est, sign)
            row["neyman_bound_model"] = sign * b
            row["neyman_bound_natural"] = to_natural(sign * b, kind, factor)
            row["neyman_status"] = status
            row["mde_unadjusted_natural"] = mde["mde_unadjusted_80_natural"].get(cid, np.nan)
        _add_bounds(row, two_sided_bounds(est, sd, rec, sign, row.get("neyman_bound_model", np.nan),
                                          row.get("neyman_status", "")), kind, factor)
        out.append(row)
    return pd.DataFrame(out)


def gravity_pass_bounds() -> pd.DataFrame:
    mde = pd.read_csv(os.path.join(RES, "power_gravity_pass", "mde_table.csv"))
    power = pd.read_csv(os.path.join(RES, "power_gravity_pass", "power_results.csv"), low_memory=False)
    power = power[power["status"] == "ok"]
    out = []
    for _, r in mde.iterrows():
        tid = r["test_id"]
        est, sd = float(r["observed_effect_model"]), float(r["null_sd_model"])
        if str(r["unit"]).startswith("OR"):
            kind, factor, unit = "ratio", 1.0, "OR per SD of hotness"
        else:
            kind, factor = "linear", float(r["mde_family_80_natural"]) / float(r["mde_family_80_model"])
            unit = "pressure units per SD of hotness"
        rec = float(r["recovery_ratio_mean"])
        row = dict(test=tid, family="stage47", unit=unit, model_to_natural=factor if kind == "linear" else np.nan,
                   estimate=to_natural(est, kind, factor),
                   ci95_low=to_natural(est - Z95 * sd, kind, factor), ci95_high=to_natural(est + Z95 * sd, kind, factor),
                   ci90_low=to_natural(est - Z90 * sd, kind, factor), ci90_high=to_natural(est + Z90 * sd, kind, factor),
                   recovery_ratio=rec,
                   deatt_ci90_low=to_natural((est - Z90 * sd) / rec, kind, factor),
                   deatt_ci90_high=to_natural((est + Z90 * sd) / rec, kind, factor))
        sims = power[power["test_id"] == tid]
        planted_sign = np.sign(sims.loc[sims["planted_effect"] != 0, "planted_effect"]).median()
        sign = float(planted_sign) if np.isfinite(planted_sign) else 1.0
        b, status = neyman_bound(sims, est, sign)
        row.update(direction="increase" if sign > 0 else "decrease", neyman_bound_model=sign * b,
                   neyman_bound_natural=to_natural(sign * b, kind, factor), neyman_status=status,
                   mde_unadjusted_natural=to_natural(sign * float(r["mde_unadjusted_80_model"]), kind, factor))
        _add_bounds(row, two_sided_bounds(est, sd, rec, sign, sign * b, status), kind, factor)
        out.append(row)
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    s46, s47 = scenario_bounds(), gravity_pass_bounds()
    s46.to_csv(os.path.join(OUT, "scenario_bounds.csv"), index=False)
    s47.to_csv(os.path.join(OUT, "gravity_pass_bounds.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s46.round(3).to_string(index=False))
        print(s47.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

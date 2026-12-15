"""Bounds on offensive responses to a hot streak (shooter and teammates).

Routes, as in coach_bounds.py and stage_bounds.py:

1. Permutation test inversion of the within-player-game hot-minus-not-hot
   difference (the coach-tool statistic) for shot-level and touch-level
   offensive measures. Shot attributes move with their shot under the
   reordering, as in the permutation stage (a shot's distance, type and make travel
   together); touch measures stay with their touch. Under H_delta the
   values minus delta * observed-hot are tested with the same draws, so one
   set of permutations serves every delta. Shot-level defensive measures are
   re-run here the same way, to check the coach tool, which keeps shot values
   fixed by slot.
2. Neyman inversion of the power-study power simulations (make-vs-miss make after
   make, shot-selection drive and pull-up), two-sided.
3. Null-spread intervals (and 90% / TOST bounds) for the the permutation stage per-SD
   regressions and the shot-selection selection models, in natural units.

Writes output/upper_bounds/offense_*.csv.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT, HERE]

from coach_bounds import ALPHA, SEED, invert, pg_sums  # noqa: E402
from coach_tool.defense_response import HOT_RULES, _hot_flags, load_shots  # noqa: E402
from permutation.tracking import attach_shot_context  # noqa: E402

RES = os.path.join(ROOT, "output")
OUT = os.path.join(RES, "upper_bounds")
B = int(os.environ.get("UB_PERMS", 1999))  # --permutations overrides
Z95, Z90 = 1.959963984540054, 1.6448536269514722


def _flag(series, values):
    s = series.astype(str).str.lower()
    out = s.isin([str(v).lower() for v in values]).astype(float)
    return out.where(series.notna(), np.nan).to_numpy().copy()


def shot_metrics(f: pd.DataFrame) -> dict:
    """name -> (values aligned with the shot table, unit). Display units."""
    blocked = f["blocked"].astype(str).str.lower().isin(["true", "1", "1.0"])
    contested = _flag(f["contested"], ["true", "1", "1.0"])
    contested[blocked.to_numpy()] = np.nan
    cst = f["complexShotType"]
    return {
        # offense: shooter
        "made": (100 * f["Y_raw"].to_numpy(float), "pp"),
        "make_minus_expected": (100 * f["residual_primary"].to_numpy(float), "pp"),
        "expected_make_of_shot_taken": (100 * f["p_primary"].to_numpy(float), "pp"),
        "shot_distance": (pd.to_numeric(f["distance"], errors="coerce").to_numpy(float), "ft"),
        "three_point_share": (100 * _flag(f["three"], ["true", "1", "1.0"]), "pp"),
        "catch_and_shoot_share": (100 * _flag(f["catchAndShoot"], ["true", "1", "1.0"]), "pp"),
        "dribble_pull_up_share": (100 * _flag(cst, ["dribblePullUp"]), "pp"),
        "rim_share_layup_dunk": (100 * _flag(cst, ["layup", "dunk"]), "pp"),
        "dribbles_before_shot": (pd.to_numeric(f["dribblesBefore"], errors="coerce").to_numpy(float), "dribbles"),
        "shot_clock_at_shot": (pd.to_numeric(f["shotClock"], errors="coerce").to_numpy(float), "s"),
        # defence measured at the shot, re-run with values moving with their shot
        "DEF_shot_defender_ft": (pd.to_numeric(f["closestDefDist"], errors="coerce").to_numpy(float), "ft"),
        "DEF_shot_contested": (100 * contested, "pp"),
    }


def shot_rows(shots, rule):
    """Shot-table positions of shots with enough prior shots for the rule."""
    pos = np.arange(shots.n)
    keep = shots.slot >= HOT_RULES[rule][3]
    return pos[keep]


def run_shot_metric(name, values, unit, rule, shots, perms, flat_obs, flat_perm):
    pos = shot_rows(shots, rule)
    ok = np.isfinite(values[pos])
    pos = pos[ok]
    group = shots.group_of[pos]
    fi = shots.offsets[group] + shots.slot[pos]
    pg_names, pg = np.unique(group, return_inverse=True)
    n_pg = len(pg_names)
    v = values[pos]
    h0 = _hot_flags(flat_obs, fi, rule)
    h0_all = np.zeros(shots.n)
    h0_all[pos] = h0
    nv0, w0 = pg_sums(v, h0, pg, n_pg)
    nh0, _ = pg_sums(h0.astype(float), h0, pg, n_pg)
    a_b = np.full(len(perms), np.nan)
    c_b = np.full(len(perms), np.nan)
    for b, perm in enumerate(perms):
        src = perm[pos]                          # shot now in each slot
        vb = values[src]
        hb = _hot_flags(flat_perm[b], fi, rule)
        okb = np.isfinite(vb)                    # the moved shot may lack the measure
        nv, w = pg_sums(vb[okb], hb[okb], pg[okb], n_pg)
        nh, _ = pg_sums(h0_all[src][okb], hb[okb], pg[okb], n_pg)
        if w.sum() > 0:
            a_b[b] = nv.sum() / w.sum()
            c_b[b] = nh.sum() / w.sum()
    a = nv0.sum() / w0.sum()
    c = nh0.sum() / w0.sum()
    est = a - np.nanmean(a_b)
    rec = c - np.nanmean(c_b)
    span = max(5 * np.nanstd(a_b), 1.0) * 3
    grid = np.linspace(est - span, est + span, 6001)
    res = dict(measure=name, unit=unit, hot_rule=rule, n_shots=int(len(pos)), n_hot=int(h0.sum()),
               n_player_games=int((w0 > 0).sum()), estimate_bias_corrected=est, null_sd=np.nanstd(a_b, ddof=1),
               recovery_ratio=rec, estimate_deattenuated=est / rec)
    res.update({f"inv_{k}": val for k, val in invert(a, c, a_b, c_b, grid).items()})
    return res


def run_touch_metrics(shots, perms, flat_obs, flat_perm):
    touch = pd.read_csv(os.path.join(RES, "permutation_tracking", "touch_panel.csv"))
    rows = attach_shot_context(touch, shots)
    metrics = {"touch_seconds": (rows["touch_seconds"], "s"),
               "dribbles_per_touch": (rows["num_dribbles"], "dribbles"),
               "touch_ends_in_shot": (100 * rows["led_to_shot"].astype(float), "pp")}
    out = []
    for name, (series, unit) in metrics.items():
        for rule in ("streak2", "streak3", "prev_make"):
            d = rows.assign(value=pd.to_numeric(series, errors="coerce"))
            d = d[(d["group"] >= 0) & d["value"].notna() & (d["k"] >= HOT_RULES[rule][3])]
            v = d["value"].to_numpy(float)
            pg_names, pg = np.unique(d["group"].to_numpy(), return_inverse=True)
            n_pg = len(pg_names)
            fi = shots.offsets[d["group"].to_numpy()] + d["k"].to_numpy()
            h0 = _hot_flags(flat_obs, fi, rule)
            nv0, w0 = pg_sums(v, h0, pg, n_pg)
            a_b = np.empty(len(perms)); c_b = np.empty(len(perms))
            for b in range(len(perms)):
                hb = _hot_flags(flat_perm[b], fi, rule)
                nv, w = pg_sums(v, hb, pg, n_pg)
                nh, _ = pg_sums(h0.astype(float), hb, pg, n_pg)
                a_b[b], c_b[b] = nv.sum() / w.sum(), nh.sum() / w.sum()
            a = nv0.sum() / w0.sum()
            est = a - a_b.mean()
            grid = np.linspace(est - 15 * a_b.std(), est + 15 * a_b.std(), 6001)
            r = dict(measure=name, unit=unit, hot_rule=rule, n_shots=int(len(d)), n_hot=int(h0.sum()),
                     n_player_games=int((w0 > 0).sum()), estimate_bias_corrected=est,
                     null_sd=a_b.std(ddof=1), recovery_ratio=1 - c_b.mean(), estimate_deattenuated=est / (1 - c_b.mean()))
            r.update({f"inv_{k}": val for k, val in invert(a, 1.0, a_b, c_b, grid).items()})
            out.append(r)
    return out


def neyman_two_sided(sims, observed, est_col="estimate"):
    """Planted effects consistent with ``observed``: two-sided 95% set and one-sided 95% limits."""
    rows = []
    for planted, g in sims.groupby("planted_effect"):
        e = g[est_col].dropna().to_numpy(float)
        if len(e) >= 20:
            rows.append((planted, np.mean(e <= observed), np.mean(e >= observed)))
    t = pd.DataFrame(rows, columns=["planted", "p_le", "p_ge"]).sort_values("planted").reset_index(drop=True)

    def edge(col, level, side):
        ok = t[col] >= level
        if ok.all():
            return t["planted"].iloc[0 if side == "low" else -1], "beyond_grid"
        if not ok.any():
            return np.nan, "none"
        idx = np.where(ok)[0]
        i = idx[0] if side == "low" else idx[-1]
        j = i - 1 if side == "low" else i + 1
        if j < 0 or j >= len(t):
            return t["planted"].iloc[i], "beyond_grid"
        x0, y0, x1, y1 = t["planted"][i], t[col][i], t["planted"][j], t[col][j]
        return x0 + (y0 - level) / (y0 - y1) * (x1 - x0), "ok"

    # low planted effects are rejected when the estimate sits too high: use p_ge
    lo2, s1 = edge("p_ge", 0.025, "low")
    hi2, s2 = edge("p_le", 0.025, "high")
    lo1, _ = edge("p_ge", 0.05, "low")
    hi1, _ = edge("p_le", 0.05, "high")
    return dict(ney_ci95_low=lo2, ney_ci95_high=hi2, ney_one_sided95_low=lo1, ney_one_sided95_high=hi1,
                ney_status=f"{s1}/{s2}")


def simulation_bounds():
    power = pd.read_csv(os.path.join(RES, "power", "power_results.csv"), low_memory=False)
    power = power[power["status"] == "ok"]
    mde = pd.read_csv(os.path.join(RES, "power", "mde_table.csv")).set_index("test_id")
    out = []
    s5 = power[power["test_id"] == "stage5.previous_make_vs_miss"]
    obs5 = float(mde.loc["stage5.previous_make_vs_miss", "observed_recovered_model"])
    r = dict(test="stage5.previous_make_vs_miss", unit="pp make rate after make vs after miss",
             estimate=100 * obs5)
    r.update({k: (100 * v if isinstance(v, float) else v)
              for k, v in neyman_two_sided(s5, obs5, "recovered_estimate").items()})
    out.append(r)
    for tid in ("stage48.drive_to_shot", "stage48.dribble_pull_up"):
        s = power[power["test_id"] == tid]
        obs = float(mde.loc[tid, "observed_effect_model"])
        r = dict(test=tid, unit="OR per SD of hotness", estimate=np.exp(obs))
        r.update({k: (np.exp(v) if isinstance(v, float) else v) for k, v in neyman_two_sided(s, obs).items()})
        out.append(r)
    return pd.DataFrame(out)


def main():
    global B
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--permutations", type=int, default=B)
    parser.add_argument("--simulation-only", action="store_true",
                        help="Only the power-simulation bounds (needs output/power).")
    args = parser.parse_args()
    B = args.permutations
    os.makedirs(OUT, exist_ok=True)
    if args.simulation_only:
        sims = simulation_bounds()
        sims.to_csv(os.path.join(OUT, "offense_simulation_bounds.csv"), index=False)
        print(sims.round(3).to_string(index=False))
        return
    shots = load_shots()
    rng = np.random.default_rng(SEED)
    t = time.time()
    perms = [shots.draw(rng) for _ in range(B)]
    flat_obs = shots.flat_exposures(None)
    flat_perm = [{k: v for k, v in shots.flat_exposures(p).items() if k in ("prior_make_streak", "prev_shot_make")}
                 for p in perms]
    print(f"permutations ready in {time.time() - t:.0f}s", flush=True)
    rows = []
    for name, (values, unit) in shot_metrics(shots.frame).items():
        for rule in ("streak2", "streak3", "prev_make"):
            rows.append(run_shot_metric(name, values, unit, rule, shots, perms, flat_obs, flat_perm))
        print(name, f"{time.time() - t:.0f}s", flush=True)
    rows += run_touch_metrics(shots, perms, flat_obs, flat_perm)
    inv = pd.DataFrame(rows)
    inv.to_csv(os.path.join(OUT, "offense_inversion.csv"), index=False)
    if os.path.isfile(os.path.join(RES, "power", "power_results.csv")):
        sims = simulation_bounds()
        sims.to_csv(os.path.join(OUT, "offense_simulation_bounds.csv"), index=False)
    else:
        print("output/power not found: skipping the power-simulation bounds (run_all.py --with-power).")
        sims = pd.DataFrame()
    cols = ["measure", "unit", "hot_rule", "n_hot", "estimate_bias_corrected", "null_sd", "recovery_ratio",
            "inv_ci95_low", "inv_ci95_high", "inv_one_sided95_low", "inv_one_sided95_high", "inv_edge_hit"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(inv[cols].round(2).to_string(index=False))
        print(sims.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

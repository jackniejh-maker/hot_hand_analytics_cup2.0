"""Upper bounds on the coach-tool defensive-response measures.

Two routes per (metric, hot rule, unit):

1. Permutation test inversion (exact, the main route). Hypothesis H_delta:
   "being hot shifts the measure by delta on hot moments; after removing that
   shift the values do not depend on the order of the shooter's makes".
   Under H_delta the adjusted values v - delta * hot_obs are exchangeable under
   the project's within-player-game shot reordering, so the existing
   permutation engine tests every delta. The 95% confidence set is every
   delta that is not rejected. Because the statistic is linear in the values,
   one set of permutation draws serves every delta. This automatically
   accounts for the attenuation that the bias correction causes (a
   player-game that is hot keeps part of its hot flags under reordering).

2. Player-game cluster bootstrap of the de-attenuated estimate
   (estimate / (1 - mean overlap)), as a sampling-based cross-check. A
   game-cluster bootstrap is reported too but only 10 games exist.

Writes output/upper_bounds/coach_bounds.csv.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from coach_tool.defense_response import (  # noqa: E402
    HOT_RULES, METRICS, _hot_flags, _moments, _pg_sums, build_rows, load_shots,
)

OUT = os.path.join(ROOT, "output", "upper_bounds")
B = int(os.environ.get("UB_PERMS", 1999))  # --permutations overrides
N_BOOT = int(os.environ.get("UB_BOOT", 2000))
SEED = 2026
ALPHA = 0.05


def pg_sums(value, hot, pg, n_pg):
    """Per player-game numerator (w * diff) and weight w of the coach statistic; NaN values skipped."""
    return _pg_sums(value, hot, pg, n_pg)


def invert(a, c, a_b, c_b, grid):
    """Confidence limits for delta from T = a - delta*c vs null a_b - delta*c_b.

    Returns two-sided 95% limits and one-sided 95% limits (lower, upper).
    """
    T = a - grid * c                                   # (G,)
    null = a_b[:, None] - grid[None, :] * c_b[:, None]  # (B, G)
    ok = np.isfinite(null)
    nb = ok.sum(0)
    p_up = (1 + ((null >= T) & ok).sum(0)) / (1 + nb)   # small when delta too low
    p_dn = (1 + ((null <= T) & ok).sum(0)) / (1 + nb)   # small when delta too high

    def first(mask):
        idx = np.where(mask)[0]
        return (grid[idx[0]], grid[idx[-1]]) if len(idx) else (np.nan, np.nan)

    lo2, _ = first(p_up > ALPHA / 2)
    _, hi2 = first(p_dn > ALPHA / 2)
    lo1, _ = first(p_up > ALPHA)
    _, hi1 = first(p_dn > ALPHA)
    # point estimate: delta where the statistic sits at the null median
    med = np.nanmedian(null, axis=0) - T
    j = np.argmin(np.abs(med))
    return dict(ci95_low=lo2, ci95_high=hi2, one_sided95_low=lo1, one_sided95_high=hi1,
                point_estimate_inverted=grid[j],
                edge_hit=bool(np.isclose(lo2, grid[0]) or np.isclose(hi2, grid[-1])))


def run(metric_key, rule, shots, rows_cache):
    metric = METRICS[metric_key]
    if metric_key not in rows_cache:
        rows_cache[metric_key] = build_rows(metric, shots)
    rows = rows_cache[metric_key]
    # Shot measures travel with their shot under permutation (as in the coach tool and the
    # permutation stage); touch measures stay in their slot.
    d, value_all = _moments(rows, shots, metric, HOT_RULES[rule][3])
    moving = value_all is not None
    if moving:
        pos = d["shot_pos"].to_numpy(int)
        all_flat = shots.offsets[np.maximum(shots.group_of, 0)] + shots.slot
        hot_all = np.zeros(shots.n, bool)
        ok_all = shots.group_of >= 0
        hot_all[ok_all] = _hot_flags(shots.flat_exposures(None), all_flat[ok_all], rule)
        value = value_all[pos] * metric.scale
    else:
        value = d["value"].to_numpy(float) * metric.scale
    pg_names, pg = np.unique(d["group"].to_numpy(), return_inverse=True)
    n_pg = len(pg_names)
    flat_index = shots.offsets[d["group"].to_numpy()] + d["k"].to_numpy()
    h0 = _hot_flags(shots.flat_exposures(None), flat_index, rule)
    hf = h0.astype(float)

    rng = np.random.default_rng(SEED)
    NV = np.zeros((B, n_pg)); NH = np.zeros((B, n_pg)); W = np.zeros((B, n_pg))
    for b in range(B):
        perm = shots.draw(rng)
        hb = _hot_flags(shots.flat_exposures(perm), flat_index, rule)
        if moving:
            vb = value_all[perm[pos]] * metric.scale
            src = hot_all[perm[pos]].astype(float)
        else:
            vb, src = value, hf
        NV[b], W[b] = pg_sums(vb, hb, pg, n_pg)
        NH[b], _ = pg_sums(np.where(np.isfinite(vb), src, np.nan), hb, pg, n_pg)
    nv0, w0 = pg_sums(value, h0, pg, n_pg)
    nh0, _ = pg_sums(np.where(np.isfinite(value), hf, np.nan), h0, pg, n_pg)

    # unit membership of each player-game
    pg_first = pd.Series(np.arange(len(d))).groupby(pg).first().to_numpy()
    pg_def = d["defTeamName"].fillna("unknown").to_numpy()[pg_first]
    pg_game = d["gameId"].to_numpy()[pg_first]
    units = [("All games", np.ones(n_pg, bool))] + [
        (t, pg_def == t) for t in sorted(np.unique(pg_def))]

    span = 12.0 if metric.unit == "ft" else 60.0
    grid = np.round(np.arange(-span, span + 1e-9, 0.005 if metric.unit == "ft" else 0.05), 4)
    out = []
    for name, sel in units:
        den0 = w0[sel].sum()
        if den0 <= 0:
            continue
        a = nv0[sel].sum() / den0
        c = nh0[sel].sum() / den0  # == 1
        denb = W[:, sel].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            a_b = np.where(denb > 0, NV[:, sel].sum(1) / denb, np.nan)
            c_b = np.where(denb > 0, NH[:, sel].sum(1) / denb, np.nan)
        null_mean, null_sd = np.nanmean(a_b), np.nanstd(a_b, ddof=1)
        est = a - null_mean
        recovery = c - np.nanmean(c_b)
        res = dict(metric=metric_key, unit_of_display=metric.unit, hot_rule=rule, unit=name,
                   n_player_games=int(sel.sum()), n_hot_rows=int(h0[np.isin(pg, np.where(sel)[0])].sum()),
                   estimate_bias_corrected=est, null_sd=null_sd,
                   nullspread_ci95_low=est - 1.96 * null_sd, nullspread_ci95_high=est + 1.96 * null_sd,
                   recovery_ratio=recovery, estimate_deattenuated=est / recovery,
                   mde80_planted=2.8 * null_sd / recovery)
        res.update({f"inv_{k}": v for k, v in invert(a, c, a_b, c_b, grid).items()})
        if name == "All games":
            res.update(bootstrap(nv0[sel], w0[sel], nh0[sel], NV[:, sel], W[:, sel], NH[:, sel],
                                 pg_game[sel]))
        out.append(res)
    return out


def bootstrap(nv0, w0, nh0, NV, W, NH, game):
    """Cluster bootstrap of the de-attenuated estimate, by player-game and by game."""
    rng = np.random.default_rng(SEED + 1)
    n = len(nv0)
    res = {}
    for label, clusters in (("pg", np.arange(n)), ("game", pd.factorize(game)[0])):
        k = clusters.max() + 1
        member = np.zeros((k, n)); member[clusters, np.arange(n)] = 1
        draws = rng.integers(0, k, size=(N_BOOT, k))
        counts = np.zeros((N_BOOT, k))
        np.add.at(counts, (np.repeat(np.arange(N_BOOT), k), draws.ravel()), 1)
        m = counts @ member                     # (N_BOOT, n) multiplicity of each player-game
        a = (m @ nv0) / (m @ w0)
        db = m @ W.T                            # (N_BOOT, B)
        with np.errstate(invalid="ignore", divide="ignore"):
            ab = np.nanmean(np.where(db > 0, (m @ NV.T) / db, np.nan), 1)
            cb = np.nanmean(np.where(db > 0, (m @ NH.T) / db, np.nan), 1)
        c = (m @ nh0) / (m @ w0)
        est = (a - ab) / (c - cb)
        res[f"boot_{label}_ci95_low"], res[f"boot_{label}_ci95_high"] = np.nanpercentile(est, [2.5, 97.5])
        res[f"boot_{label}_one_sided95_low"], res[f"boot_{label}_one_sided95_high"] = np.nanpercentile(est, [5, 95])
    return res


def main():
    global B
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--permutations", type=int, default=B)
    B = parser.parse_args().permutations
    os.makedirs(OUT, exist_ok=True)
    shots = load_shots()
    cache, rows = {}, []
    for metric_key in ("catch_defender_ft", "shot_defender_ft", "shot_contested"):
        for rule in ("streak2", "streak3", "prev_make"):
            t = time.time()
            rows += run(metric_key, rule, shots, cache)
            print(f"{metric_key} {rule}: {time.time() - t:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "coach_bounds.csv"), index=False)
    cols = ["metric", "hot_rule", "estimate_bias_corrected", "nullspread_ci95_low", "nullspread_ci95_high",
            "recovery_ratio", "estimate_deattenuated", "inv_ci95_low", "inv_ci95_high",
            "inv_one_sided95_low", "inv_one_sided95_high", "boot_pg_ci95_low", "boot_pg_ci95_high",
            "boot_game_ci95_low", "boot_game_ci95_high", "mde80_planted"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df[df.unit == "All games"][cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

"""
Make-vs-miss stage -- synthetic null sanity check.

Simulates outcomes under a model with NO serial dependence (each shot an
independent Bernoulli draw at its own real `p_hat`, keeping the real
data's exact group structure and shot difficulty fixed), runs the exact
same permutation-testing code used on the real data, and checks the
resulting empirical p-values are approximately Uniform(0,1) across many
replications. This does not touch the real outcome data at all -- its only
purpose is to catch a bug that would manufacture spurious significance.
"""
from __future__ import annotations

import copy
from typing import Dict

import numpy as np
from scipy import stats as scipy_stats

from .data import PermutationData
from .permute import compute_primary_and_adjusted, generate_permutations
from .inference import summarize_null


def run_synthetic_null_check(pdata: PermutationData, n_replications: int = 200, B: int = 1000,
                              seed: int = 20260917) -> Dict:
    rng = np.random.default_rng(seed)
    phat_fill = np.where(pdata.valid_phat, pdata.phat, np.nanmean(pdata.phat))

    p_values_raw = []
    p_values_adj = []
    for r in range(n_replications):
        y_sim = (rng.random(pdata.n) < phat_fill).astype(np.float64)
        sim_pdata = copy.copy(pdata)
        sim_pdata.y = y_sim

        rep_rng = np.random.default_rng(seed * 1000 + r)
        y_matrix = generate_permutations(sim_pdata, B=B, rng=rep_rng, include_observed_as_row0=True)
        stats_out = compute_primary_and_adjusted(y_matrix, sim_pdata)

        summ_raw = summarize_null(stats_out["t_raw"][0], stats_out["t_raw"][1:])
        summ_adj = summarize_null(stats_out["t_adj"][0], stats_out["t_adj"][1:])
        p_values_raw.append(summ_raw["empirical_p_value_two_sided"])
        p_values_adj.append(summ_adj["empirical_p_value_two_sided"])

    p_values_raw = np.array(p_values_raw)
    p_values_adj = np.array(p_values_adj)

    ks_raw = scipy_stats.kstest(p_values_raw, "uniform")
    ks_adj = scipy_stats.kstest(p_values_adj, "uniform")

    return {
        "n_replications": n_replications, "B_per_replication": B, "seed": seed,
        "p_values_raw": p_values_raw.tolist(), "p_values_adj": p_values_adj.tolist(),
        "raw_fraction_below_0.05": float(np.mean(p_values_raw < 0.05)),
        "adj_fraction_below_0.05": float(np.mean(p_values_adj < 0.05)),
        "raw_ks_stat": float(ks_raw.statistic), "raw_ks_pvalue": float(ks_raw.pvalue),
        "adj_ks_stat": float(ks_adj.statistic), "adj_ks_pvalue": float(ks_adj.pvalue),
        "well_calibrated": bool(0.02 < np.mean(p_values_raw < 0.05) < 0.10 and ks_raw.pvalue > 0.01),
    }

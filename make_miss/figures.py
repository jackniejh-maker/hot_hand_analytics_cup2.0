"""
Make-vs-miss stage figures.
"""
from __future__ import annotations

import os
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _hist_with_observed(null_draws, observed, title, xlabel, out_path, p_value=None):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(null_draws, bins=60, color="#bbbbbb", edgecolor="white", density=True)
    ax.axvline(observed, color="#bb2c2c", lw=2, label=f"Observed = {observed:.4f}")
    lo, hi = np.percentile(null_draws, [2.5, 97.5])
    ax.axvline(lo, color="#2c6fbb", lw=1, ls="--", label="Null 95% interval")
    ax.axvline(hi, color="#2c6fbb", lw=1, ls="--")
    title_full = title if p_value is None else f"{title}\n(empirical two-sided p = {p_value:.4f})"
    ax.set_title(title_full)
    ax.set_xlabel(xlabel); ax.set_ylabel("Density under the within-player/game null")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)


def figure1_primary_null(t_raw_null, t_raw_obs, p_value, out_path):
    _hist_with_observed(t_raw_null, t_raw_obs,
                         "Figure 1: Primary null distribution\nP(Make_t | Make_t-1) - P(Make_t | Miss_t-1)",
                         "Statistic value", out_path, p_value)


def figure2_adjusted_null(t_adj_null, t_adj_obs, p_value, out_path):
    _hist_with_observed(t_adj_null, t_adj_obs,
                         "Figure 2: Adjusted-residual null distribution\nE[r_t | Make_t-1] - E[r_t | Miss_t-1]",
                         "Statistic value", out_path, p_value)


def figure3_secondary_forest(secondary_summaries: Dict[str, dict], out_path: str):
    labels = list(secondary_summaries.keys())
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(labels) + 2))
    for i, name in enumerate(labels):
        s = secondary_summaries[name]
        ax.plot([s["null_p2.5"], s["null_p97.5"]], [i, i], color="#2c6fbb", lw=3, solid_capstyle="round")
        ax.plot(s["observed"], i, "o", color="#bb2c2c", markersize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.axvline(0, color="grey", lw=0.5, ls=":")
    ax.set_xlabel("OLS slope (95% null interval, blue) vs. observed (red)")
    ax.set_title("Figure 3: Secondary rolling-hotness statistics\nvs. their null distributions", fontsize=12)
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)


def figure4_synthetic_calibration(p_values_raw, out_path):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.hist(p_values_raw, bins=20, range=(0, 1), color="#6f8f2c", edgecolor="white", density=True)
    ax.axhline(1.0, color="#bb2c2c", lw=2, ls="--", label="Uniform(0,1) reference")
    ax.set_title("Figure 4: Synthetic-null p-value calibration check\n(known true null -- should look ~ Uniform(0,1))")
    ax.set_xlabel("Empirical p-value"); ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)


def build_all_figures(results: Dict, out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    paths["fig1"] = os.path.join(out_dir, "fig1_primary_null_distribution.png")
    figure1_primary_null(results["t_raw_null"], results["primary_summary"]["observed"],
                          results["primary_summary"]["empirical_p_value_rank_based"], paths["fig1"])
    paths["fig2"] = os.path.join(out_dir, "fig2_adjusted_null_distribution.png")
    figure2_adjusted_null(results["t_adj_null"], results["adjusted_summary"]["observed"],
                           results["adjusted_summary"]["empirical_p_value_rank_based"], paths["fig2"])
    paths["fig3"] = os.path.join(out_dir, "fig3_secondary_rolling_forest.png")
    figure3_secondary_forest(results["secondary_summaries"], paths["fig3"])
    paths["fig4"] = os.path.join(out_dir, "fig4_synthetic_calibration.png")
    figure4_synthetic_calibration(results["synthetic_check"]["p_values_raw"], paths["fig4"])
    return paths

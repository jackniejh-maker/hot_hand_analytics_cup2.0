"""
Hotness stage, Part 4 -- figures. All point estimates
plotted WITH 95% CI and N (never a bare bar chart), matplotlib only (no
network access needed), saved as PNGs.
"""
from __future__ import annotations

import os
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import descriptive as desc

BUCKET_ORDER = ["0", "1", "2", "3", "4+"]


def _errorbar_plot(ax, tbl: pd.DataFrame, y_col: str, lo_col: str, hi_col: str, title: str, ylabel: str):
    x = np.arange(len(tbl))
    y = tbl[y_col].to_numpy()
    lo = tbl[lo_col].to_numpy()
    hi = tbl[hi_col].to_numpy()
    yerr = np.vstack([y - lo, hi - y])
    ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=4, color="#2c6fbb")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(tbl["bucket"], tbl["n"])])
    ax.set_title(title)
    ax.set_xlabel("Prior consecutive makes")
    ax.set_ylabel(ylabel)
    ax.axhline(0 if "residual" in y_col else None, color="grey", lw=0.5, ls="--") if "residual" in y_col else None
    ax.grid(alpha=0.3)


def figure_make_prob_by_streak(d: pd.DataFrame, out_path: str):
    tbl = desc.streak_bucket_table(d, "prior_make_streak_bucket")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    _errorbar_plot(ax, tbl, "raw_fg_pct", "raw_fg_pct_ci_lo", "raw_fg_pct_ci_hi",
                    "Figure 1: Make probability by prior make streak", "Raw FG% (95% CI)")
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)
    return tbl


def figure_residual_by_streak(d: pd.DataFrame, out_path: str):
    tbl = desc.streak_bucket_table(d, "prior_make_streak_bucket")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    _errorbar_plot(ax, tbl, "mean_residual", "residual_ci_lo", "residual_ci_hi",
                    "Figure 2: Mean difficulty-adjusted residual by prior make streak", "Mean residual (95% CI)")
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)
    return tbl


def figure_phat_by_streak(d: pd.DataFrame, out_path: str):
    tbl = desc.streak_bucket_table(d, "prior_make_streak_bucket")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = np.arange(len(tbl))
    ax.bar(x, tbl["mean_p_hat"], color="#bbbbbb")
    ax.set_xticks(x); ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(tbl["bucket"], tbl["n"])])
    ax.set_title("Figure 3: Mean expected make probability by prior make streak")
    ax.set_xlabel("Prior consecutive makes"); ax.set_ylabel("Mean p_hat")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)
    return tbl


def figure_prevmake_vs_prevmiss_by_difficulty(d: pd.DataFrame, out_path: str, n_bins: int = 3):
    dd = d.dropna(subset=["p_primary", "prev_shot_make"]).copy()
    dd["difficulty_bin"] = pd.qcut(dd["p_primary"], q=n_bins, labels=["hard", "medium", "easy"], duplicates="drop")
    rows = []
    for b, sub in dd.groupby("difficulty_bin", observed=True):
        for label, val in [("prev_make", 1), ("prev_miss", 0)]:
            s2 = sub[sub["prev_shot_make"] == val]
            n = len(s2)
            makes = s2["Y_raw"].sum()
            lo, hi = desc.wilson_ci(makes, n)
            rows.append({"difficulty_bin": b, "prev_result": label, "n": n,
                         "fg_pct": makes / n if n else np.nan, "lo": lo, "hi": hi})
    tbl = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = tbl["difficulty_bin"].cat.categories.tolist() if hasattr(tbl["difficulty_bin"], "cat") else tbl["difficulty_bin"].unique()
    width = 0.35
    x = np.arange(len(bins))
    for i, (label, color) in enumerate([("prev_make", "#2c6fbb"), ("prev_miss", "#bb2c2c")]):
        sub = tbl[tbl["prev_result"] == label].set_index("difficulty_bin").reindex(bins)
        y = sub["fg_pct"].to_numpy()
        yerr = np.vstack([y - sub["lo"].to_numpy(), sub["hi"].to_numpy() - y])
        ax.errorbar(x + (i - 0.5) * width, y, yerr=yerr, fmt="o", capsize=4, color=color, label=label)
    ax.set_xticks(x); ax.set_xticklabels([str(b) for b in bins])
    ax.set_title("Figure 4: Previous make vs. miss, by expected-difficulty bin")
    ax.set_xlabel("Shot difficulty bin (by p_hat)"); ax.set_ylabel("FG% (95% CI)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)
    return tbl


def figure_ability_vs_hotness_frequency(d: pd.DataFrame, out_path: str, n_groups: int = 3):
    dd = d.dropna(subset=["player_prior_fg_pct"]).copy()
    labels = ["low", "mid", "high"][:n_groups]
    dd["ability_group"] = pd.qcut(dd["player_prior_fg_pct"], q=n_groups, labels=labels, duplicates="drop")
    tbl = dd.groupby("ability_group", observed=True).agg(
        n=("shotId", "size"),
        pct_streak_2plus=("prior_make_streak", lambda s: (s >= 2).mean()),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar(tbl["ability_group"].astype(str), tbl["pct_streak_2plus"], color="#6f8f2c")
    for i, (n, v) in enumerate(zip(tbl["n"], tbl["pct_streak_2plus"])):
        ax.text(i, v, f"n={n}", ha="center", va="bottom", fontsize=8)
    ax.set_title("Figure 5: Player baseline ability vs. frequency of a 2+ make streak\n(diagnostic, not causal)")
    ax.set_xlabel("Player baseline-ability tertile (leave-this-game-out FG%)")
    ax.set_ylabel("Share of shots preceded by a 2+ make streak")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)
    return tbl


def figure_difficulty_and_defense_by_streak(d: pd.DataFrame, out_path: str):
    sel = desc.shot_selection_by_streak(d)
    dfn = desc.defensive_response_by_streak(d)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].bar(sel["group"], sel["mean_p_hat"], color="#2c6fbb")
    axes[0].set_title("Mean p_hat by prior streak"); axes[0].set_ylabel("mean p_hat")
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].bar(dfn["group"], dfn["mean_closestDefDist"], color="#bb8f2c")
    axes[1].set_title("Mean closest-defender distance by prior streak"); axes[1].set_ylabel("feet")
    axes[1].tick_params(axis="x", rotation=30)
    fig.suptitle("Figure 6: Shot difficulty and defensive pressure after streaks")
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)
    return sel, dfn


def figure_shot_selection_difficulty(d: pd.DataFrame, out_path: str):
    tbl = d if "mean_p_hat" in d.columns and "mean_distance" in d.columns else desc.shot_selection_by_streak(d)
    labels = ["0", "1+", "2+", "3+"]
    x = np.arange(len(tbl))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].plot(x, tbl["mean_p_hat"], marker="o", linewidth=2, color="#2c6fbb")
    axes[0].set_title("Expected shot difficulty")
    axes[0].set_ylabel("Mean p_hat")
    axes[0].set_ylim(bottom=max(0, tbl["mean_p_hat"].min() - 0.03),
                     top=min(1, tbl["mean_p_hat"].max() + 0.03))

    axes[1].plot(x, tbl["mean_distance"], marker="o", linewidth=2, color="#bb6f2c")
    axes[1].set_title("Shot distance")
    axes[1].set_ylabel("Mean distance (feet)")
    axes[1].set_ylim(bottom=0)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{label}\n(n={n})" for label, n in zip(labels, tbl["n"])])
        ax.set_xlabel("Prior consecutive makes")
        ax.grid(alpha=0.3)

    fig.suptitle("Shot difficulty and distance after make streaks")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return tbl


def figure_shot_selection_type(d: pd.DataFrame, out_path: str):
    tbl = d if "three_rate" in d.columns and "catch_and_shoot_rate" in d.columns else desc.shot_selection_by_streak(d)
    labels = ["0", "1+", "2+", "3+"]
    x = np.arange(len(tbl))
    three_pct = tbl["three_rate"].to_numpy() * 100
    catch_pct = tbl["catch_and_shoot_rate"].to_numpy() * 100

    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.35
    ax.bar(x - width / 2, three_pct, width, color="#6f8f2c", label="Three-point")
    ax.bar(x + width / 2, catch_pct, width, color="#2c6fbb", label="Catch-and-shoot")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{label}\n(n={n})" for label, n in zip(labels, tbl["n"])])
    ax.set_xlabel("Prior consecutive makes")
    ax.set_ylabel("Share of shots (%)")
    ax.set_ylim(0, max(65, float(np.nanmax(three_pct)), float(np.nanmax(catch_pct)) + 10))
    ax.set_title("Shot type and creation after make streaks")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return tbl


def figure_shot_selection_contest(d: pd.DataFrame, out_path: str):
    tbl = d if "pct_contest_open" in d.columns and "pct_contest_plus_or_blocked" in d.columns else desc.shot_selection_by_streak(d)
    labels = ["0", "1+", "2+", "3+"]
    x = np.arange(len(tbl))
    open_pct = tbl["pct_contest_open"].to_numpy() * 100
    plus_blocked_pct = tbl["pct_contest_plus_or_blocked"].to_numpy() * 100

    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.35
    ax.bar(x - width / 2, open_pct, width, color="#74a892", label="Open")
    ax.bar(x + width / 2, plus_blocked_pct, width, color="#bb6f2c",
           label="Plus or blocked")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{label}\n(n={n})" for label, n in zip(labels, tbl["n"])])
    ax.set_xlabel("Prior consecutive makes")
    ax.set_ylabel("Share of shots (%)")
    ax.set_ylim(0, max(60, open_pct.max(), plus_blocked_pct.max()) + 10)
    ax.set_title("Contest level after make streaks")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return tbl


def build_all_figures(d: pd.DataFrame, out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    paths["fig1_make_prob_by_streak"] = os.path.join(out_dir, "fig1_make_prob_by_streak.png")
    figure_make_prob_by_streak(d, paths["fig1_make_prob_by_streak"])
    paths["fig2_residual_by_streak"] = os.path.join(out_dir, "fig2_residual_by_streak.png")
    figure_residual_by_streak(d, paths["fig2_residual_by_streak"])
    paths["fig3_phat_by_streak"] = os.path.join(out_dir, "fig3_phat_by_streak.png")
    figure_phat_by_streak(d, paths["fig3_phat_by_streak"])
    paths["fig4_prevmake_vs_prevmiss_by_difficulty"] = os.path.join(out_dir, "fig4_prevmake_vs_prevmiss_by_difficulty.png")
    figure_prevmake_vs_prevmiss_by_difficulty(d, paths["fig4_prevmake_vs_prevmiss_by_difficulty"])
    paths["fig5_ability_vs_hotness_frequency"] = os.path.join(out_dir, "fig5_ability_vs_hotness_frequency.png")
    figure_ability_vs_hotness_frequency(d, paths["fig5_ability_vs_hotness_frequency"])
    paths["fig6_difficulty_and_defense_by_streak"] = os.path.join(out_dir, "fig6_difficulty_and_defense_by_streak.png")
    figure_difficulty_and_defense_by_streak(d, paths["fig6_difficulty_and_defense_by_streak"])
    paths["fig7_shot_selection_difficulty"] = os.path.join(out_dir, "fig7_shot_selection_difficulty.png")
    figure_shot_selection_difficulty(d, paths["fig7_shot_selection_difficulty"])
    paths["fig8_shot_selection_type"] = os.path.join(out_dir, "fig8_shot_selection_type.png")
    figure_shot_selection_type(d, paths["fig8_shot_selection_type"])
    paths["fig9_shot_selection_contest"] = os.path.join(out_dir, "fig9_shot_selection_contest.png")
    figure_shot_selection_contest(d, paths["fig9_shot_selection_contest"])
    return paths

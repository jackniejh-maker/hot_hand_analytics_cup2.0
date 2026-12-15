"""Rebuildable scenario stage figures from saved CSV outputs."""
from __future__ import annotations

import os
from typing import Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FIGURE_FILES: Mapping[str, str] = {
    "verdict_matrix": "stage46_verdict_matrix.png",
    "tier_response_defense": "stage46_tier_response_defense.png",
    "tier_response_offense": "stage46_tier_response_offense.png",
    "scenario_c_timeline": "stage46_scenario_c_timeline.png",
    "access_by_tier": "stage46_access_by_tier.png",
}

_TIER_ORDER = ("reference", "ordinary", "moderate", "far")
_TIER_COLORS = {
    "reference": "#777777",
    "ordinary": "#4C78A8",
    "moderate": "#F58518",
    "far": "#E45756",
}


def _save(fig: plt.Figure, path: str | os.PathLike) -> str:
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def _bools(values: pd.Series) -> np.ndarray:
    return values.astype(str).str.strip().str.lower().isin(("true", "1")).to_numpy()


def plot_verdict_matrix(scenarios: pd.DataFrame, path: str | os.PathLike) -> str:
    """Plot each scenario's verdict and its primary component pass/contradiction states."""
    verdict_colors = {"supported": "#59A14F", "contradicted": "#E15759", "inconclusive": "#BAB0AC"}
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for row_index, row in scenarios.reset_index(drop=True).iterrows():
        color = verdict_colors.get(str(row.get("verdict", "inconclusive")), "#BAB0AC")
        ax.scatter(row_index, 0, s=650, color=color, edgecolor="black", linewidth=0.5)
        ax.text(row_index, 0, str(row["scenario_id"]), ha="center", va="center",
                color="white", weight="bold", fontsize=11)
        ax.text(row_index, -0.35, str(row.get("verdict", "")), ha="center", va="top", fontsize=8)
    ax.set_xlim(-0.7, max(len(scenarios) - 0.3, 0.7))
    ax.set_ylim(-0.8, 0.6)
    ax.set_yticks([])
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(scenarios["name"].astype(str), rotation=20, ha="right")
    ax.set_title("scenario verdicts (Holm-adjusted)")
    ax.spines[["left", "right", "top"]].set_visible(False)
    return _save(fig, path)


def plot_tier_response(
    component_estimates: pd.DataFrame,
    role: str,
    path: str | os.PathLike,
) -> str:
    """Plot bias-corrected primary estimates in pre-registered margin units."""
    table = component_estimates.copy()
    if "primary" in table:
        table = table[_bools(table["primary"])]
    table = table[table["role"].astype(str) == role].copy()
    table = table[np.isfinite(pd.to_numeric(table["estimate"], errors="coerce"))]
    table = table[np.isfinite(pd.to_numeric(table["margin"], errors="coerce"))]
    table = table.reset_index(drop=True)
    height = max(4.0, 0.34 * max(len(table), 1))
    fig, ax = plt.subplots(figsize=(10.5, height))
    if table.empty:
        ax.text(0.5, 0.5, "No estimable primary components", ha="center", va="center")
        ax.set_axis_off()
    else:
        estimates = pd.to_numeric(table["estimate"]).to_numpy() / pd.to_numeric(table["margin"]).to_numpy()
        low = pd.to_numeric(table["ci_low"], errors="coerce").to_numpy() / pd.to_numeric(table["margin"]).to_numpy()
        high = pd.to_numeric(table["ci_high"], errors="coerce").to_numpy() / pd.to_numeric(table["margin"]).to_numpy()
        y = np.arange(len(table))
        ax.errorbar(estimates, y, xerr=np.vstack([estimates - low, high - estimates]),
                    fmt="o", color="#3B6FB6", ecolor="#8FAAD1", capsize=2)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.axvline(1, color="#888888", linewidth=0.6, linestyle="--")
        ax.axvline(-1, color="#888888", linewidth=0.6, linestyle="--")
        ax.set_yticks(y)
        ax.set_yticklabels(table["component"].astype(str))
        ax.invert_yaxis()
        ax.set_xlabel("Bias-corrected estimate / pre-registered margin")
        ax.set_title(f"Primary {role} responses; intervals use permutation-null SD")
    ax.grid(axis="x", alpha=0.2)
    return _save(fig, path)


def plot_scenario_c_timeline(opportunity: pd.DataFrame, path: str | os.PathLike) -> str:
    """Plot observed denial share by prior-make count for moderate/far anomaly tiers."""
    frame = opportunity.copy()
    frame["prior_makes"] = pd.to_numeric(frame["prior_makes"], errors="coerce")
    frame["denial_share"] = pd.to_numeric(frame["denial_share"], errors="coerce")
    frame = frame[
        frame["tier"].isin(("moderate", "far"))
        & frame["prior_makes"].notna()
        & frame["denial_share"].notna()
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    for tier in ("moderate", "far"):
        sub = frame[frame["tier"] == tier]
        summary = sub.groupby("prior_makes", sort=True)["denial_share"].agg(["mean", "count", "std"])
        if summary.empty:
            continue
        se = summary["std"].fillna(0) / np.sqrt(summary["count"].clip(lower=1))
        ax.errorbar(summary.index, summary["mean"], yerr=1.96 * se, marker="o", capsize=2,
                    color=_TIER_COLORS[tier], label=f"{tier} (n={int(summary['count'].sum())})")
    ax.set_xlabel("Makes before chance start")
    ax.set_ylabel("Observed off-ball denial share")
    ax.set_title("Scenario C diagnostic: pressure by prior makes")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    return _save(fig, path)


def plot_access_by_tier(
    opportunity: pd.DataFrame,
    player_possession: pd.DataFrame,
    path: str | os.PathLike,
) -> str:
    """Plot observed touch access and touches per possession across anomaly tiers."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, frame, measure, title, ylabel in (
        (axes[0], opportunity, "any_touch", "Chance-level access", "Share with a touch"),
        (axes[1], player_possession, "touches_per_100_poss", "Touches per possession", "Mean touches"),
    ):
        data = frame.copy()
        data[measure] = pd.to_numeric(data[measure], errors="coerce")
        data = data[data["tier"].isin(_TIER_ORDER)]
        summary = data.groupby("tier")[measure].agg(["mean", "count", "std"]).reindex(_TIER_ORDER)
        se = summary["std"].fillna(0) / np.sqrt(summary["count"].clip(lower=1))
        valid = summary["count"].fillna(0).to_numpy() > 0
        x = np.arange(len(_TIER_ORDER))[valid]
        means = summary.loc[valid, "mean"].to_numpy()
        errors = (1.96 * se.loc[valid]).to_numpy()
        labels = np.asarray(_TIER_ORDER)[valid]
        ax.errorbar(x, means, yerr=errors, marker="o", capsize=3, color="#4C78A8")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Observed opportunity and touch outcomes by hotness tier")
    fig.tight_layout()
    return _save(fig, path)


def write_figures(output_dir: str | os.PathLike) -> dict[str, str]:
    """Rebuild all scenario stage figures from the saved result and panel CSVs."""
    output_dir = os.fspath(output_dir)
    component = pd.read_csv(os.path.join(output_dir, "component_estimates.csv"))
    scenarios = pd.read_csv(os.path.join(output_dir, "scenario_verdicts.csv"))
    opportunity = pd.read_csv(os.path.join(output_dir, "opportunity_panel.csv"), low_memory=False)
    possession = pd.read_csv(os.path.join(output_dir, "player_possession_panel.csv"), low_memory=False)
    paths = {
        "verdict_matrix": plot_verdict_matrix(scenarios, os.path.join(output_dir, FIGURE_FILES["verdict_matrix"])),
        "tier_response_defense": plot_tier_response(
            component, "defense", os.path.join(output_dir, FIGURE_FILES["tier_response_defense"])
        ),
        "tier_response_offense": plot_tier_response(
            component, "offense", os.path.join(output_dir, FIGURE_FILES["tier_response_offense"])
        ),
        "scenario_c_timeline": plot_scenario_c_timeline(
            opportunity, os.path.join(output_dir, FIGURE_FILES["scenario_c_timeline"])
        ),
        "access_by_tier": plot_access_by_tier(
            opportunity, possession, os.path.join(output_dir, FIGURE_FILES["access_by_tier"])
        ),
    }
    return paths

"""Integrated plots for shot-level and tracking-enabled permutation stage results.

Every estimate shown is bias-corrected (observed minus the within-player-game
permutation null mean) with a 95% null-based interval (estimate +/- 1.96 null SD); q is the BH
adjustment of the permutation p-value across the six hotness measures.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .formatting import format_q_labeled as _format_q

TRACKING_COLOR = "#167D8D"
SHOT_COLOR = "#D47732"

RATIO_OUTCOMES = [
    ("tracking", "chance", "offense_touch", "Chance: any touch", "binomial"),
    ("tracking", "chance", "touch_count", "Chance: touch count", "poisson"),
    ("tracking", "chance", "complete_passes_received", "Chance: completed passes", "poisson"),
    ("tracking", "touch", "led_to_shot", "Touch led to shot", "binomial"),
    ("tracking", "touch", "num_dribbles", "Touch: dribble count", "poisson"),
    ("shot", None, "catchAndShoot", "Shot: catch-and-shoot", "binomial"),
    ("shot", None, "contested", "Shot: contested", "binomial"),
    ("shot", None, "high_pressure", "Shot: plus-level contest", "binomial"),
    ("shot", None, "assigned_defender_changed", "Shot: assigned defender changed", "binomial"),
    ("tracking", "shot", "made", "Shot: made", "binomial"),
    ("shot", None, "dribblesBefore", "Shot: pre-release dribbles", "poisson"),
]

CONTINUOUS_OUTCOMES = [
    ("tracking", "chance", "tracking_defender_distance_mean", "Chance: defender distance"),
    ("tracking", "chance", "tight_coverage_frame_rate", "Chance: tight-coverage share"),
    ("tracking", "touch", "tracking_defender_distance_start", "Touch: defender distance"),
    ("tracking", "shot", "tracking_defender_distance_start", "Shot: defender dist. (tracking)"),
    ("shot", None, "closestDefDist", "Shot: defender dist. (event)"),
    ("shot", None, "releaseTime", "Shot: release time"),
    ("shot", None, "distance", "Shot: distance"),
    ("shot", None, "p_primary", "Shot: expected make probability"),
]

PRIMARY_EXPOSURE = "prior_make_streak"
SHOT_SPEC = "baseline_fixed_effects"
TRACKING_SPEC = "tracking_baseline_fixed_effects"

REQUIRED_COLUMNS = {
    "outcome", "exposure", "status", "n", "family", "specification",
    "bias_corrected_statistic", "ci95_lo", "ci95_hi", "p_value_bh",
}


def _find_estimate(
    estimates: pd.DataFrame,
    source: str,
    panel: Optional[str],
    outcome: str,
) -> pd.Series:
    required = set(REQUIRED_COLUMNS)
    if source == "tracking":
        required.add("panel")
    missing = required - set(estimates.columns)
    if missing:
        raise ValueError(f"{source} permutation stage estimates are missing columns: {sorted(missing)}")
    specification = TRACKING_SPEC if source == "tracking" else SHOT_SPEC
    selected = estimates[
        (estimates["outcome"] == outcome)
        & (estimates["exposure"] == PRIMARY_EXPOSURE)
        & (estimates["status"] == "ok")
        & (estimates["specification"] == specification)
    ]
    if source == "tracking":
        selected = selected[selected["panel"] == panel]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one successful {source} estimate for {panel or 'shot'}:{outcome}; "
            f"found {len(selected)}."
        )
    row = selected.iloc[0]
    if pd.isna(row["p_value_bh"]):
        raise ValueError(f"Missing adjusted p-value for {source} estimate {panel or 'shot'}:{outcome}.")
    return row


def _ratio_rows(shot_estimates: pd.DataFrame, tracking_estimates: pd.DataFrame) -> List[Dict]:
    rows = []
    frames = {"shot": shot_estimates, "tracking": tracking_estimates}
    for source, panel, outcome, label, family in RATIO_OUTCOMES:
        row = _find_estimate(frames[source], source, panel, outcome)
        if row["family"] != family:
            raise ValueError(f"Unexpected model family for {source}:{outcome}: {row['family']}")
        rows.append({
            "label": label,
            "source": source,
            "estimate": float(np.exp(row["bias_corrected_statistic"])),
            "low": float(np.exp(row["ci95_lo"])),
            "high": float(np.exp(row["ci95_hi"])),
            "n": int(row["n"]),
            "q": float(row["p_value_bh"]),
            "family": family,
        })
    return rows


def _continuous_rows(shot_estimates: pd.DataFrame, tracking_estimates: pd.DataFrame) -> List[Dict]:
    rows = []
    frames = {"shot": shot_estimates, "tracking": tracking_estimates}
    for source, panel, outcome, label in CONTINUOUS_OUTCOMES:
        row = _find_estimate(frames[source], source, panel, outcome)
        rows.append({
            "label": label,
            "source": source,
            "estimate": float(row["bias_corrected_statistic"]),
            "low": float(row["ci95_lo"]),
            "high": float(row["ci95_hi"]),
            "n": int(row["n"]),
            "q": float(row["p_value_bh"]),
        })
    return rows


def _draw_estimate_panel(
    axis: plt.Axes,
    notes_axis: plt.Axes,
    rows: List[Dict],
    ratio: bool,
) -> None:
    positions = np.arange(len(rows))
    for position, row in zip(positions, rows):
        point = row["estimate"]
        color = TRACKING_COLOR if row["source"] == "tracking" else SHOT_COLOR
        axis.errorbar(
            point,
            position,
            xerr=[[point - row["low"]], [row["high"] - point]],
            fmt="o",
            markersize=6,
            capsize=3,
            elinewidth=1.5,
            color=color,
            zorder=3,
        )
        if ratio:
            interval = f"{point:.2f} [{row['low']:.2f}, {row['high']:.2f}]"
        else:
            interval = f"{point:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}]"
        notes_axis.text(
            0.02,
            position,
            f"{interval}\nn={row['n']:,}; {_format_q(row['q'])}",
            transform=notes_axis.get_yaxis_transform(),
            va="center",
            fontsize=7.3,
            linespacing=1.2,
            color="#333333",
        )
    axis.set_yticks(positions, [row["label"] for row in rows])
    axis.invert_yaxis()
    axis.grid(axis="x", color="#D9DEE2", linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)
    notes_axis.set_xlim(0, 1)
    notes_axis.set_xticks([])
    notes_axis.tick_params(left=False, labelleft=False)
    for spine in notes_axis.spines.values():
        spine.set_visible(False)


def create_permutation_tracking_figure(
    shot_estimates: pd.DataFrame,
    tracking_estimates: pd.DataFrame,
    output_path: str,
) -> str:
    """Create the integrated permutation stage effect figure and return its path."""
    ratio_rows = _ratio_rows(shot_estimates, tracking_estimates)
    continuous_rows = _continuous_rows(shot_estimates, tracking_estimates)

    fig = plt.figure(figsize=(17, 15))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[5.2, 1.8],
        height_ratios=[len(ratio_rows), len(continuous_rows)],
        left=0.20,
        right=0.99,
        top=0.84,
        bottom=0.17,
        wspace=0.03,
        hspace=0.30,
    )
    ratio_axis = fig.add_subplot(grid[0, 0])
    ratio_notes = fig.add_subplot(grid[0, 1], sharey=ratio_axis)
    continuous_axis = fig.add_subplot(grid[1, 0])
    continuous_notes = fig.add_subplot(grid[1, 1], sharey=continuous_axis)

    _draw_estimate_panel(ratio_axis, ratio_notes, ratio_rows, ratio=True)
    _draw_estimate_panel(continuous_axis, continuous_notes, continuous_rows, ratio=False)
    ratio_axis.tick_params(axis="y", labelsize=8.5, pad=5)
    continuous_axis.tick_params(axis="y", labelsize=8.5, pad=5)

    ratio_axis.set_xscale("log")
    lowest = min(row["low"] for row in ratio_rows)
    highest = max(row["high"] for row in ratio_rows)
    ratio_axis.set_xlim(min(0.55, lowest * 0.95), max(1.5, highest * 1.05))
    ratio_axis.set_xticks([0.6, 0.8, 1.0, 1.25, 1.5, 2.0])
    ratio_axis.set_xticklabels(["0.60", "0.80", "1.00", "1.25", "1.50", "2.00"])
    ratio_axis.axvline(1.0, color="#555555", linestyle="--", linewidth=1)
    ratio_axis.set_xlabel("Odds ratio / incidence-rate ratio (bias-corrected)")
    ratio_axis.set_title("A. Access, action, and shot outcomes", loc="left", fontsize=11, weight="bold")
    ratio_notes.set_title("Estimate [95% null-based]\nN; adjusted q", fontsize=8, loc="left")

    continuous_axis.set_xlim(-0.23, 0.23)
    continuous_axis.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    continuous_axis.axvline(0.0, color="#555555", linestyle="--", linewidth=1)
    continuous_axis.set_xlabel("Standardized outcome change (SD, bias-corrected)")
    continuous_axis.set_title("B. Defender distance and shot context", loc="left", fontsize=11, weight="bold")
    continuous_notes.set_title("Estimate [95% null-based]\nN; adjusted q", fontsize=8, loc="left")

    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TRACKING_COLOR,
               markeredgecolor=TRACKING_COLOR, label="Tracking panel"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SHOT_COLOR,
               markeredgecolor=SHOT_COLOR, label="Shot-only panel"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.105))
    fig.suptitle(
        "Permutation stage: associations with prior make streak after removing the finite-sequence bias",
        fontsize=16,
        weight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.925,
        "Each estimate is per 1 SD higher strictly prior within-game streak; models include player, game, and period effects.",
        ha="center",
        fontsize=10,
        color="#444444",
    )
    fig.text(
        0.5,
        0.055,
        "Estimates are observed minus the within-player-game permutation null mean; intervals use the null SD. "
        "q adjusts the permutation p-value across six hotness measures within each outcome, not across outcomes. "
        "Defender-distance estimates are not adjusted for shot distance (longer shots have more distant defenders); "
        "see stage45_exposure_heatmap.png. Observational and exploratory; not causal.",
        ha="center",
        fontsize=8.5,
        color="#444444",
        wrap=True,
    )

    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)
    return output_path

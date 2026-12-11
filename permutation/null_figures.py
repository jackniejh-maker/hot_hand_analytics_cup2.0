"""Permutation-null and all-measures figures for the permutation stage.

* ``create_null_distribution_figure``: for selected outcomes, the within-player-game
  permutation null of the prior-make-streak coefficient against the observed value.
  The gap between the observed value and the null centre is the estimator's
  built-in bias; the gap between the observed value and the null spread is the
  evidence.
* ``create_exposure_heatmap``: permutation z-score for every outcome and every
  hotness measure, so a pattern can be judged for consistency across measures.
* ``build_permutation_figures``: regenerate all permutation stage figures from saved CSVs
  (no permutations are rerun).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .exposures import HOTNESS_MEASURES
from .figures import (
    SHOT_COLOR,
    SHOT_SPEC,
    TRACKING_COLOR,
    TRACKING_SPEC,
    create_permutation_tracking_figure,
)
from .permutation import null_column
from .tracking import SHOT_CONTEXT_SPEC
from .formatting import format_q_labeled as _q_text

PRIMARY_EXPOSURE = "prior_make_streak"
OBSERVED_COLOR = "#C0392B"
NULL_COLOR = "#9DB7D5"
NULL_MEAN_COLOR = "#1F3A5F"

EXPOSURE_LABELS = {
    "prev_shot_make": "Previous\nshot made",
    "prior_make_streak": "Make\nstreak",
    "prior3_fg_pct": "FG% last 3",
    "prior5_fg_pct": "FG% last 5",
    "prior3_residual_mean": "Residual\nlast 3",
    "hot_ewma_resid": "Residual\nEWMA",
}

# (source, panel, outcome, label, unit)
NULL_PANELS: List[Tuple[str, Optional[str], str, str, str]] = [
    ("tracking", "shot", "made", "Shot made", "log-odds"),
    ("shot", None, "distance", "Shot distance", "outcome SD"),
    ("shot", None, "p_primary", "Expected make probability", "outcome SD"),
    ("tracking", "shot", "tracking_defender_distance_start", "Defender distance at shot start (tracking)", "outcome SD"),
    ("tracking", "touch", "led_to_shot", "Touch led to shot", "log-odds"),
    ("tracking", "chance", "offense_touch", "Any touch in chance", "log-odds"),
    ("tracking", "chance", "tracking_defender_distance_mean", "Defender distance, chance mean", "outcome SD"),
    ("tracking", "shot", "tracking_defender_distance_start",
     "Same, holding shot distance and clock fixed", "outcome SD", SHOT_CONTEXT_SPEC),
]

# (source, panel, outcome, label)
HEATMAP_ROWS: List[Tuple[str, Optional[str], str, str]] = [
    ("shot", None, "distance", "Shot distance"),
    ("shot", None, "p_primary", "Expected make probability"),
    ("shot", None, "closestDefDist", "Defender distance (event)"),
    ("shot", None, "contested", "Contested"),
    ("shot", None, "high_pressure", "Plus-level contest"),
    ("shot", None, "assigned_defender_changed", "Assigned defender changed"),
    ("shot", None, "catchAndShoot", "Catch-and-shoot"),
    ("shot", None, "releaseTime", "Release time"),
    ("shot", None, "dribblesBefore", "Dribbles before shot"),
    ("tracking", "shot", "tracking_defender_distance_start", "Defender distance at shot start (tracking)"),
    ("tracking", "shot", "tracking_defender_distance_start", "  ...holding shot distance and clock fixed", SHOT_CONTEXT_SPEC),
    ("tracking", "shot", "made", "Shot made"),
    ("tracking", "touch", "led_to_shot", "Touch led to shot"),
    ("tracking", "touch", "num_dribbles", "Dribbles during touch"),
    ("tracking", "touch", "touch_seconds", "Touch duration"),
    ("tracking", "touch", "tracking_defender_distance_start", "Defender distance at touch start"),
    ("tracking", "chance", "offense_touch", "Any touch in chance"),
    ("tracking", "chance", "touch_count", "Touch count in chance"),
    ("tracking", "chance", "complete_passes_received", "Completed passes received"),
    ("tracking", "chance", "tracking_defender_distance_mean", "Defender distance, chance mean"),
    ("tracking", "chance", "tight_coverage_frame_rate", "Tight-coverage share"),
]


def _spec(source: str) -> str:
    return SHOT_SPEC if source == "shot" else TRACKING_SPEC


def _panel_name(source: str, panel: Optional[str]) -> str:
    return "shot" if source == "shot" else str(panel)


def _estimate(estimates: pd.DataFrame, source: str, panel: Optional[str],
              outcome: str, exposure: str, spec: Optional[str] = None) -> pd.Series:
    selected = estimates[
        (estimates["outcome"] == outcome)
        & (estimates["exposure"] == exposure)
        & (estimates["specification"] == (spec or _spec(source)))
        & (estimates["status"] == "ok")
    ]
    if source == "tracking":
        selected = selected[selected["panel"] == panel]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one successful {source} estimate for {panel or 'shot'}:{outcome}:{exposure}; "
            f"found {len(selected)}."
        )
    return selected.iloc[0]


def create_null_distribution_figure(
    shot_estimates: pd.DataFrame,
    tracking_estimates: pd.DataFrame,
    shot_draws: pd.DataFrame,
    tracking_draws: pd.DataFrame,
    output_path: str,
    exposure: str = PRIMARY_EXPOSURE,
) -> str:
    frames = {"shot": (shot_estimates, shot_draws), "tracking": (tracking_estimates, tracking_draws)}
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.6))
    for ax, (source, panel, outcome, label, unit, *rest) in zip(axes.ravel(), NULL_PANELS):
        estimates, draws = frames[source]
        spec = rest[0] if rest else _spec(source)
        row = _estimate(estimates, source, panel, outcome, exposure, spec)
        column = null_column(_panel_name(source, panel), outcome, spec, exposure)
        if column not in draws.columns:
            raise ValueError(f"Permutation draws are missing column {column!r}.")
        null = draws[column].to_numpy(float)
        null = null[np.isfinite(null)]
        observed, centre = float(row["statistic"]), float(row["null_mean"])

        ax.hist(null, bins=32, color=NULL_COLOR, edgecolor="white", linewidth=0.5, zorder=2)
        ax.axvline(0.0, color="#777777", linestyle=":", linewidth=1.1, zorder=3)
        ax.axvline(centre, color=NULL_MEAN_COLOR, linewidth=2, zorder=4)
        ax.axvline(observed, color=OBSERVED_COLOR, linewidth=2.4, zorder=5)
        spread = max(abs(observed - centre), 3.2 * float(null.std(ddof=1)))
        ax.set_xlim(min(centre, observed, 0.0) - 0.6 * spread, max(centre, observed, 0.0) + 0.6 * spread)
        ax.set_title(label, fontsize=10, weight="bold", loc="left", pad=31)
        ax.set_xlabel(f"Coefficient per 1 SD of streak ({unit})", fontsize=8.5)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", color="#E3E7EA", linewidth=0.6, zorder=0)
        ax.text(
            0.0, 1.015,
            f"observed {observed:+.3f}   null mean {centre:+.3f}   corrected {float(row['bias_corrected_statistic']):+.3f}\n"
            f"permutation p = {float(row['p_value_permutation']):.3f}   BH {_q_text(float(row['p_value_bh']))}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6, linespacing=1.4, color="#333333",
        )
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)

    handles = [
        Line2D([0], [0], color=OBSERVED_COLOR, linewidth=2.4, label="Observed (real shot order)"),
        Line2D([0], [0], color=NULL_MEAN_COLOR, linewidth=2, label="Null mean = estimator's built-in bias"),
        Line2D([0], [0], color="#777777", linestyle=":", label="Zero"),
        plt.Rectangle((0, 0), 1, 1, color=NULL_COLOR, label="Re-ordered shots (permutation null)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.045), fontsize=9)
    fig.suptitle(
        "The bias to remove, and the evidence left after removing it (prior make streak, baseline models)",
        fontsize=14, weight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.945,
        "Each panel refits the same model on re-ordered shots. An observed value inside the blue distribution is what chance reordering produces; "
        "the null centre can sit far from zero.",
        ha="center", fontsize=9.5, color="#444444",
    )
    fig.text(
        0.5, 0.012,
        "q adjusts the permutation p-value across six hotness measures within each outcome, not across outcomes. Exploratory and observational.",
        ha="center", fontsize=8.5, color="#444444",
    )
    fig.tight_layout(rect=(0, 0.075, 1, 0.93))
    _save(fig, output_path)
    return output_path


def create_exposure_heatmap(
    shot_estimates: pd.DataFrame,
    tracking_estimates: pd.DataFrame,
    output_path: str,
    z_limit: float = 3.5,
) -> str:
    frames = {"shot": shot_estimates, "tracking": tracking_estimates}
    z = np.full((len(HEATMAP_ROWS), len(HOTNESS_MEASURES)), np.nan)
    marks = [[""] * len(HOTNESS_MEASURES) for _ in HEATMAP_ROWS]
    for i, (source, panel, outcome, _label, *rest) in enumerate(HEATMAP_ROWS):
        for j, exposure in enumerate(HOTNESS_MEASURES):
            row = _estimate(frames[source], source, panel, outcome, exposure, rest[0] if rest else None)
            z[i, j] = float(row["z_vs_null"])
            mark = "†" if row["p_value_bh"] <= 0.05 else ("*" if row["p_value_permutation"] <= 0.05 else "")
            marks[i][j] = f"{z[i, j]:+.1f}{mark}"

    fig, ax = plt.subplots(figsize=(11.5, 11))
    image = ax.imshow(np.clip(z, -z_limit, z_limit), cmap="RdBu_r", vmin=-z_limit, vmax=z_limit, aspect="auto")
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            strong = abs(z[i, j]) > 2.2
            ax.text(j, i, marks[i][j], ha="center", va="center", fontsize=8.6,
                    color="white" if strong else "#222222", weight="bold" if "*" in marks[i][j] or "†" in marks[i][j] else "normal")
    ax.set_xticks(range(len(HOTNESS_MEASURES)))
    ax.set_xticklabels([EXPOSURE_LABELS[m] for m in HOTNESS_MEASURES], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(HEATMAP_ROWS)))
    ax.set_yticklabels([r[3] for r in HEATMAP_ROWS], fontsize=9)
    for i, (source, *_rest) in enumerate(HEATMAP_ROWS):
        ax.get_yticklabels()[i].set_color(TRACKING_COLOR if source == "tracking" else SHOT_COLOR)
    boundaries = [i for i in range(1, len(HEATMAP_ROWS)) if HEATMAP_ROWS[i][:2] != HEATMAP_ROWS[i - 1][:2]]
    for b in boundaries:
        ax.axhline(b - 0.5, color="white", linewidth=3)
    ax.set_xticks(np.arange(-0.5, len(HOTNESS_MEASURES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(HEATMAP_ROWS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    bar.set_label("Permutation z: (observed - null mean) / null SD\nred = higher after a hot stretch, blue = lower", fontsize=9)
    fig.legend(
        handles=[
            Line2D([0], [0], marker="s", color="none", markerfacecolor=SHOT_COLOR, markersize=9, label="Shot-only panel"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor=TRACKING_COLOR, markersize=9, label="Tracking panel"),
        ],
        loc="lower left", frameon=False, ncol=2, bbox_to_anchor=(0.08, 0.035), fontsize=9,
    )
    fig.suptitle("Every outcome against every hotness measure, after removing the finite-sequence bias",
                 fontsize=13.5, weight="bold", x=0.5, y=0.985)
    fig.text(
        0.5, 0.012,
        "* permutation p <= 0.05;  † BH q <= 0.05 (across six measures within outcome). Cells show z; baseline models, "
        "except the row marked 'holding shot distance and clock fixed'. "
        "The six measures are strongly correlated, so agreement across a row is weaker evidence than six independent tests.",
        ha="center", fontsize=8.3, color="#444444", wrap=True,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.965))
    _save(fig, output_path)
    return output_path


def _save(fig: plt.Figure, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def build_permutation_figures(shot_dir: str, tracking_dir: str) -> Dict[str, str]:
    """Regenerate every permutation stage figure from the saved estimate and null-draw CSVs."""
    from .pipeline import plot_primary

    shot = pd.read_csv(os.path.join(shot_dir, "stage45_model_estimates.csv"))
    tracking = pd.read_csv(os.path.join(tracking_dir, "tracking_model_estimates.csv"))
    shot_draws = pd.read_csv(os.path.join(shot_dir, "stage45_null_draws.csv"))
    tracking_draws = pd.read_csv(os.path.join(tracking_dir, "tracking_null_draws.csv"))

    paths = {
        "shot_primary_effects": os.path.join(shot_dir, "stage45_primary_effects.png"),
        "mechanism_summary": os.path.join(tracking_dir, "stage45_mechanism_summary.png"),
        "null_distributions": os.path.join(tracking_dir, "stage45_null_distributions.png"),
        "exposure_heatmap": os.path.join(tracking_dir, "stage45_exposure_heatmap.png"),
    }
    plot_primary(shot, paths["shot_primary_effects"])
    create_permutation_tracking_figure(shot, tracking, paths["mechanism_summary"])
    create_null_distribution_figure(shot, tracking, shot_draws, tracking_draws, paths["null_distributions"])
    create_exposure_heatmap(shot, tracking, paths["exposure_heatmap"])
    return paths

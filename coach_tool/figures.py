"""Matplotlib figures shared by the dashboard and the command-line report."""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .defense_response import Metric

INK = "#1f2933"
MUTED = "#8a94a6"
ACCENT = "#2f6fb0"
SIGNAL = "#c2410c"


def response_forest(table: pd.DataFrame, league: pd.Series, metric: Metric, title: str,
                    highlight: str | None = None):
    """One row per defense: hot-minus-not-hot estimate with its 95% test-inversion interval.

    The grey band marks changes smaller than the practical threshold, so a reader
    sees at a glance whether an interval could even rule a useful response in or out.
    """
    t = table.dropna(subset=["estimate"]).sort_values("estimate")
    rows = [("All games", league)] + [(r["unit"], r) for _, r in t.iterrows()]
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(rows) + 1.4))
    pc = metric.practical_change
    ax.axvspan(-pc, pc, color="#eef1f5", zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    for i, (name, r) in enumerate(rows):
        y = len(rows) - 1 - i
        colour = SIGNAL if (r["p_holm"] <= 0.05 or name == highlight) else (ACCENT if name == "All games" else INK)
        ax.plot([r["ci95_low"], r["ci95_high"]], [y, y], color=colour, lw=1.6 if name == "All games" else 1.1)
        ax.plot(r["estimate"], y, "o", color=colour, ms=6 if name == "All games" else 4.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _ in rows][::-1], fontsize=8.5)
    for lab in ax.get_yticklabels():
        if lab.get_text() in ("All games", highlight):
            lab.set_fontweight("bold")
    if metric.unit == "ft":
        side, other = "defender closer", "defender farther"
    else:
        side, other = "contested less often", "contested more often"
    ax.set_xlabel(f"Hot minus not hot, {metric.unit}  (left: {side}; right: {other})", fontsize=9)
    ax.set_title(textwrap.fill(title, 70), fontsize=10, loc="left", color=INK)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(0, -1.1, f"grey band: changes under {pc:g} {metric.unit}", ha="center", fontsize=7.5, color=MUTED)
    ax.set_ylim(-1.4, len(rows) - 0.4)
    fig.tight_layout()
    return fig


def timeline(moments: pd.DataFrame, shots: pd.DataFrame, metric: Metric, title: str):
    """A player's game: defender distance at each guarded moment, coloured by make streak."""
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    hot = moments["make_streak"] >= 2
    ax.scatter(moments.loc[~hot, "frame"], moments.loc[~hot, "value_display"], s=16, color=MUTED, label="make streak 0-1")
    ax.scatter(moments.loc[hot, "frame"], moments.loc[hot, "value_display"], s=22, color=SIGNAL, label="make streak 2+")
    lo, hi = ax.get_ylim()
    for _, s in shots.iterrows():
        ax.axvline(s["frame"], color=ACCENT if s["made"] == 1 else MUTED, lw=0.8,
                   ls="-" if s["made"] == 1 else ":", zorder=0)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Game time (tracking frame); solid lines = his makes, dotted = misses", fontsize=8.5)
    ax.set_ylabel(f"{metric.label} ({metric.unit})", fontsize=8.5)
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------- scouting views

def shot_quality_bars(tl: pd.DataFrame, title: str):
    """One player's game, shot by shot: expected make chance, made or missed.

    Filled bars went in, outlined bars missed; the shaded band marks runs of two
    or more straight makes. Shots with no shot-quality data show as a grey tick.
    """
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    x = tl["shot"].to_numpy()
    p = tl["expected_make"].to_numpy(float)
    made = tl["made"].to_numpy() == 1
    rated = np.isfinite(p)
    for start, stop in _spans(tl["in_run_of_2plus"].to_numpy()):
        ax.axvspan(x[start] - 0.5, x[stop] + 0.5, color="#fdebd3", zorder=0)
    ax.bar(x[made & rated], 100 * p[made & rated], color=ACCENT, width=0.7, label="made")
    ax.bar(x[~made & rated], 100 * p[~made & rated], facecolor="white", edgecolor=INK, width=0.7, label="missed")
    if (~rated).any():
        ax.plot(x[~rated], np.full((~rated).sum(), 2.0), "|", color=MUTED, ms=10, label="no shot-quality data")
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xlabel("Shots in game order (shaded: run of 2+ straight makes)", fontsize=8.5)
    ax.set_ylabel("Expected make chance (%)", fontsize=8.5)
    ax.set_title(textwrap.fill(title, 80), fontsize=10, loc="left", color=INK)
    ax.legend(fontsize=8, frameon=False, loc="upper right", ncol=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


def _spans(flags: np.ndarray):
    spans, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        if not f and start is not None:
            spans.append((start, i - 1))
            start = None
    if start is not None:
        spans.append((start, len(flags) - 1))
    return spans


def streak_odds_chart(card: pd.DataFrame, k: int, title: str):
    """Chance a shooter makes ``k`` in a row in a game with no hot hand at all."""
    c = card.sort_values(f"p_run{k}")
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(c) + 1.2))
    y = np.arange(len(c))
    ax.barh(y, 100 * c[f"p_run{k}"], color=ACCENT, height=0.6)
    labels = [f"{r.player}  ({100 * r.season_fg_pct:.0f}% FG, {r.shots_per_game} shots)" for r in c.itertuples()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    for yi, v in zip(y, c[f"p_run{k}"]):
        ax.text(100 * v + 1, yi, f"{100 * v:.0f}%", va="center", fontsize=7.5, color=INK)
    ax.set_xlim(0, 105)
    ax.set_xlabel(f"Chance of {k}+ straight makes in a game from luck alone (%)", fontsize=8.5)
    ax.set_title(textwrap.fill(title, 80), fontsize=10, loc="left", color=INK)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    return fig


def coverage_forest(cov: pd.DataFrame, title: str, highlight: str | None = None):
    """Each defense: distance at the catch minus what the league gives the same catches."""
    c = cov.sort_values("over_expected_ft")
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(c) + 1.3))
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, r in enumerate(c.itertuples()):
        y = len(c) - 1 - i
        colour = SIGNAL if r.defense == highlight else (ACCENT if not r.reading.startswith("Within") else INK)
        ax.plot([r.ci95_low, r.ci95_high], [y, y], color=colour, lw=1.3)
        ax.plot(r.over_expected_ft, y, "o", color=colour, ms=5)
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels([f"{r.defense}  (vs {r.seen_against})" for r in c.itertuples()][::-1], fontsize=8)
    ax.set_xlabel("Feet vs league expectation (left: tighter, right: looser)", fontsize=8.5)
    ax.set_title(textwrap.fill(title, 80), fontsize=10, loc="left", color=INK)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    return fig

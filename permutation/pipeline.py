"""Permutation stage outputs for shot-conditioned defensive/offensive mechanisms."""
from __future__ import annotations

import json
import os
import sys
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import (
    prepare_permutation_data,
    run_shot_conditioned_models,
    permutation_limitations,
)
from .formatting import format_q_plain as format_q

PRIMARY_EXPOSURE = "prior_make_streak"
PRIMARY_SPEC = "baseline_fixed_effects"
BH_THRESHOLD = 0.05
RAW_P_THRESHOLD = 0.05

LABELS = {
    "closestDefDist": "Nearest defender distance (ft)",
    "contested": "Contested",
    "high_pressure": "Plus-level contest",
    "catchAndShoot": "Catch-and-shoot",
    "assigned_defender_changed": "Assigned defender changed",
    "dribblesBefore": "Dribbles before shot",
    "releaseTime": "Release time",
    "distance": "Shot distance",
    "p_primary": "Expected make probability",
}
DEFENSIVE = ["closestDefDist", "contested", "high_pressure", "assigned_defender_changed"]
OFFENSIVE = ["catchAndShoot", "dribblesBefore", "releaseTime", "distance", "p_primary"]


def effect_columns(row) -> Dict:
    """Bias-corrected estimate and CI on the reporting scale for one estimate row."""
    family = row["family"]
    est, lo, hi = row["bias_corrected_statistic"], row["ci95_lo"], row["ci95_hi"]
    if family == "gaussian":
        return {"scale": "SD", "estimate": est, "lo": lo, "hi": hi}
    return {
        "scale": "OR" if family == "binomial" else "IRR",
        "estimate": float(np.exp(est)), "lo": float(np.exp(lo)), "hi": float(np.exp(hi)),
    }


def primary_rows(estimates: pd.DataFrame) -> pd.DataFrame:
    return estimates[
        (estimates["exposure"] == PRIMARY_EXPOSURE)
        & (estimates["specification"] == PRIMARY_SPEC)
        & (estimates["status"] == "ok")
    ]


def plot_primary(estimates: pd.DataFrame, path: str) -> None:
    primary = primary_rows(estimates).copy()
    if primary.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, family, title, null in [
        (axes[0], "binomial", "Binary outcomes (odds ratio)", 1.0),
        (axes[1], "gaussian", "Continuous outcomes (SD units)", 0.0),
        (axes[2], "poisson", "Count outcomes (rate ratio)", 1.0),
    ]:
        subset = primary[primary["family"] == family].copy()
        cols = pd.DataFrame([effect_columns(r) for _, r in subset.iterrows()], index=subset.index)
        subset = pd.concat([subset, cols], axis=1).sort_values("estimate")
        y = np.arange(len(subset))
        ax.errorbar(
            subset["estimate"], y,
            xerr=[subset["estimate"] - subset["lo"], subset["hi"] - subset["estimate"]],
            fmt="o", capsize=3, color="#2c6fbb",
        )
        ax.axvline(null, color="grey", lw=0.8, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[o] for o in subset["outcome"]])
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(
        "Permutation stage: shot-level associations per 1 SD higher prior make streak\n"
        "bias-corrected (observed minus permutation-null mean); 95% null-based interval (estimate +/- 1.96 null SD)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _names(frame: pd.DataFrame, outcomes) -> list:
    return [LABELS[o] for o in frame[frame["outcome"].isin(outcomes)]["outcome"]]


def readout(primary: pd.DataFrame, outcomes, what: str) -> str:
    """One generated sentence: BH-passing outcomes, plus unadjusted-p near-misses."""
    sub = primary[primary["outcome"].isin(outcomes)]
    passing = _names(sub[sub["p_value_bh"] <= BH_THRESHOLD], outcomes)
    unadjusted = sub[(sub["p_value_bh"] > BH_THRESHOLD) & (sub["p_value_permutation"] <= RAW_P_THRESHOLD)]
    text = (
        f"BH q <= {BH_THRESHOLD} for: {', '.join(passing)}" if passing
        else f"no {what} passes BH q <= {BH_THRESHOLD}"
    )
    if len(unadjusted):
        details = "; ".join(
            f"{LABELS[r['outcome']]} (p = {r['p_value_permutation']:.3f}, q = {format_q(r['p_value_bh'])})"
            for _, r in unadjusted.iterrows()
        )
        text += f". Unadjusted permutation p <= {RAW_P_THRESHOLD} but not BH-significant: {details}"
    return text


def write_report(estimates: pd.DataFrame, status: Dict, output_dir: str) -> None:
    """Write STAGE45_REPORT.md from the estimate table and run settings."""
    primary = primary_rows(estimates)
    defensive = readout(primary, DEFENSIVE, "defender-distance, contest or matchup-change outcome")
    offensive = readout(primary, OFFENSIVE, "offensive shot characteristic")
    max_diff = status["max_abs_diff_recomputed_vs_stage4_exposures"]
    lines = [
        "# Permutation stage: Defensive and Offensive Behavior",
        "",
        "Exploratory, shot-conditioned analysis of whether within-player-game hotness is",
        "associated with defensive treatment and offensive shot characteristics.",
        "",
        f"- Input: `{os.path.basename(status['input'])}`",
        f"- Shots: {status['n_shots']:,}; games: {status['n_games']}; player-game clusters: {status['n_player_game_clusters']}",
        f"- Permutations per model: {status['n_permutations']:,} (seed {status['permutation_seed']}).",
        "- Hotness measures are strictly prior within the player-game and are recomputed from the shot order for every permutation; the recomputed observed values match the hotness stage "
        f"(max abs difference {max_diff:.1e}).",
        "- Each hotness measure is fit in its own model; estimates are per one standard deviation of that measure.",
        "- Baseline specification: player, game, period and quarter-third fixed effects, player baseline FG% and minutes played before. "
        "The shot-context specification adds shot clock and shot distance (never the vendor expected-make probability, which is built from the defender and contest fields).",
        "- Outcomes: `assisted` is not modeled because assisted shots are always makes. Blocked shots are treated as missing for `contested` and `high_pressure` because a block is a miss by construction.",
        f"- Headline measure: `{PRIMARY_EXPOSURE}`. {status['primary_exposure_note']}",
        "",
        "## Inference",
        "",
        "With about 7 shots per player-game and a player effect in every model, regressions on prior-shot results are biased even when shots are unrelated to streaks: "
        "a run of makes early in a sequence leaves fewer makes among the remaining shots. Wald tests ignore this. Here, whole shots are re-ordered at random within each player-game "
        "(slot attributes stay put), the exposures are rebuilt from the new order, and every model is refit. The spread of those refits is the null.",
        "",
        "- `null_mean` is the estimator's built-in bias. `bias_corrected_statistic` = observed minus `null_mean`.",
        "- `p_value_permutation` is the rank-based two-sided p-value (same convention as the make-vs-miss stage). `p_value_bh` adjusts across the six hotness measures within each outcome and specification.",
        "- Intervals are the corrected estimate +/- 1.96 null SD. `cluster_robust_se` and `p_value_wald_reference` are kept for comparison only.",
        "",
        "## Limitations",
    ]
    lines.extend(f"- {item}" for item in status["not_estimable"])
    lines.extend([
        "",
        "## Mechanism readout (prior make streak, baseline specification)",
        "",
        f"- **Defensive adjustment:** {defensive}. This does not test off-ball pressure or denial.",
        f"- **Offensive behavior:** {offensive}. These describe shot attempts, not the decision to shoot given a touch, and are not direct evidence of confidence.",
        "- **Combined pathway:** ball access and off-ball defensive response are not observable in shot-only data; see the tracking panel.",
        "",
        f"## Primary hotness measure: {PRIMARY_EXPOSURE} (baseline specification)",
        "",
        "| Outcome | N | Observed | Null mean (bias) | Corrected estimate (95% null-based interval) | Scale | Permutation p | BH q |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ])
    for _, row in primary.iterrows():
        eff = effect_columns(row)
        lines.append(
            f"| {LABELS[row['outcome']]} | {int(row['n'])} | {row['statistic']:+.3f} | {row['null_mean']:+.3f} | "
            f"{eff['estimate']:.3f} ({eff['lo']:.3f}, {eff['hi']:.3f}) | {eff['scale']} | "
            f"{row['p_value_permutation']:.3f} | {format_q(row['p_value_bh'])} |"
        )
    lines.extend([
        "",
        "Observed and null mean are on the model scale (log-odds, log-rate, or outcome SD).",
        "",
        "## Model fit status",
        "",
        f"- Successful fits: {int((estimates['status'] == 'ok').sum())} / {len(estimates)}.",
        "- Non-successful fits remain in the estimate table with their status and should not be interpreted.",
        "",
        "## Outputs",
        "",
        "- `stage45_model_estimates.csv`: observed statistic, permutation null summary, corrected estimate, p-values, reference Wald results, sample sizes and status.",
        "- `stage45_null_draws.csv`: the permutation draws behind every null summary (one column per model, one row per permutation).",
        "- `stage45_outcome_coverage.csv`: observed coverage for modeled outcomes.",
        "- `stage45_status.json`: data scope, settings and explicit estimability limits.",
        "- `stage45_primary_effects.png`: corrected estimates for the prior-make-streak exposure.",
        "",
        "Do not interpret the shot-level models as evidence about denied touches, full-possession behavior,",
        "or off-ball defensive response. Those questions need the tracking-enabled panel.",
    ])
    with open(os.path.join(output_dir, "STAGE45_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_permutation(
    input_path: str,
    output_dir: str,
    n_permutations: int = 1000,
    seed: int = 20260918,
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(input_path)
    prepared = prepare_permutation_data(df)

    def progress(done, total):
        print(f"  permutations {done}/{total}", file=sys.stderr, flush=True)

    estimates, coverage, max_exposure_diff, draws = run_shot_conditioned_models(
        prepared, n_permutations=n_permutations, seed=seed, progress=progress, return_null=True
    )

    estimates.to_csv(os.path.join(output_dir, "stage45_model_estimates.csv"), index=False)
    draws.to_csv(os.path.join(output_dir, "stage45_null_draws.csv"), index=False)
    coverage.to_csv(os.path.join(output_dir, "stage45_outcome_coverage.csv"), index=False)

    status = {
        "stage": "4.5",
        "input": os.path.abspath(input_path),
        "n_shots": int(len(df)),
        "n_games": int(df["gameId"].nunique()),
        "n_player_game_clusters": int(prepared["player_game_cluster"].nunique()),
        "n_tracking_files": 0,
        "n_permutations": int(n_permutations),
        "permutation_seed": int(seed),
        "max_abs_diff_recomputed_vs_stage4_exposures": max_exposure_diff,
        "model_fit_status_counts": estimates["status"].value_counts().to_dict(),
        "primary_exposure": PRIMARY_EXPOSURE,
        "primary_exposure_note": (
            "Exploratory exposure for this stage; the confirmatory make-vs-miss test uses "
            "previous make vs previous miss."
        ),
        "estimable": [
            "shot-conditioned defender distance, contest/high-pressure status, and change in observed matchup assignment",
            "shot-conditioned catch-and-shoot, dribbles before shot, release time, distance, and expected shot quality",
            "six hotness measures, each fit separately, with player/game/period fixed effects and player baseline ability",
        ],
        "not_estimable": permutation_limitations(),
        "model_summary": (
            "Pooled shot-level logistic, Gaussian and Poisson models with the player effect absorbed exactly. "
            "Logistic and Poisson fits carry a ridge penalty of 0.01 on the log-likelihood scale. "
            "Primary inference is a within-player-game permutation test (whole shots exchangeable): "
            "p-values are rank-based against the permutation null of the same estimator, "
            "estimates are corrected by the null mean, and intervals use the null SD. "
            "Player-game cluster-robust standard errors (penalised-Hessian sandwich) are kept for reference."
        ),
    }
    with open(os.path.join(output_dir, "stage45_status.json"), "w") as f:
        json.dump(status, f, indent=2)

    plot_primary(estimates, os.path.join(output_dir, "stage45_primary_effects.png"))
    write_report(estimates, status, output_dir)
    return {"estimates": estimates, "coverage": coverage, "status": status}


def regenerate_report(output_dir: str) -> None:
    """Rebuild the figure and report from saved estimates (no permutations rerun)."""
    estimates = pd.read_csv(os.path.join(output_dir, "stage45_model_estimates.csv"))
    with open(os.path.join(output_dir, "stage45_status.json")) as f:
        status = json.load(f)
    plot_primary(estimates, os.path.join(output_dir, "stage45_primary_effects.png"))
    write_report(estimates, status, output_dir)

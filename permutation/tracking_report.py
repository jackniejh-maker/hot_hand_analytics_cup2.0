"""Generate STAGE45_TRACKING_REPORT.md from the estimate table (no hand-written results)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .formatting import format_q_plain as _q

PRIMARY_EXPOSURE = "prior_make_streak"
BH_THRESHOLD = 0.05

LABELS = {
    ("chance", "offense_touch"): "Any touch in the chance",
    ("chance", "touch_count"): "Touch count in the chance",
    ("chance", "complete_passes_received"): "Completed passes received",
    ("chance", "tracking_defender_distance_mean"): "Nearest-defender distance, chance mean (ft)",
    ("chance", "tight_coverage_frame_rate"): "Share of sampled frames with a defender within 3 ft",
    ("touch", "led_to_shot"): "Touch led to a shot",
    ("touch", "num_dribbles"): "Dribbles during touch",
    ("touch", "touch_seconds"): "Touch duration (s)",
    ("touch", "tracking_defender_distance_start"): "Nearest-defender distance at touch start (ft)",
    ("shot", "made"): "Shot made",
    ("shot", "tracking_defender_distance_start"): "Nearest-defender distance at shot start (ft)",
}

SECTIONS = [
    ("Ball access", [("chance", "offense_touch"), ("chance", "touch_count"), ("chance", "complete_passes_received")]),
    ("Off-ball defensive distance", [("chance", "tracking_defender_distance_mean"), ("chance", "tight_coverage_frame_rate")]),
    ("Touch behavior", [("touch", "led_to_shot"), ("touch", "num_dribbles"), ("touch", "touch_seconds"), ("touch", "tracking_defender_distance_start")]),
    ("Shot defense and result", [("shot", "tracking_defender_distance_start"), ("shot", "made")]),
]


def _scale(family: str) -> str:
    return {"binomial": "OR", "poisson": "IRR", "gaussian": "SD"}[family]


def _effect(row: pd.Series) -> str:
    est, lo, hi = row["bias_corrected_statistic"], row["ci95_lo"], row["ci95_hi"]
    if row["family"] != "gaussian":
        est, lo, hi = np.exp(est), np.exp(lo), np.exp(hi)
    return f"{est:.3f} ({lo:.3f}, {hi:.3f})"


def _lookup(primary: pd.DataFrame, panel: str, outcome: str) -> pd.Series:
    sub = primary[(primary["panel"] == panel) & (primary["outcome"] == outcome)]
    if len(sub) != 1:
        raise ValueError(f"Expected one primary estimate for {panel}:{outcome}, found {len(sub)}.")
    return sub.iloc[0]


def _sentence(row: pd.Series, label: str) -> str:
    verdict = "passes" if row["p_value_bh"] <= BH_THRESHOLD else "does not pass"
    return (
        f"{label}: corrected {_scale(row['family'])} {_effect(row)}, permutation p = {row['p_value_permutation']:.3f}, "
        f"BH q = {_q(row['p_value_bh'])} ({verdict} q <= {BH_THRESHOLD})"
    )


def write_tracking_report(
    estimates: pd.DataFrame,
    summary: Dict,
    settings: Dict,
    figure_name: str,
    path: str,
    extra_figures: Optional[List[Tuple[str, str]]] = None,
) -> None:
    streak = estimates[
        (estimates["exposure"] == PRIMARY_EXPOSURE) & (estimates["status"] == "ok")
    ]
    primary = streak[streak["specification"] == "tracking_baseline_fixed_effects"]
    adjusted = streak[streak["specification"] == "tracking_shot_context_conditional"]
    lines: List[str] = [
        "# Permutation stage Tracking: Defensive and Offensive Behavior",
        "",
        f"![Integrated shot-level and tracking estimates]({figure_name})",
        "",
        "Exploratory associations between a strictly prior make streak and ball access, off-ball defensive",
        "distance, touch behavior and shot-start defender distance. All numbers below are generated from",
        "`tracking_model_estimates.csv`.",
        "",
        "## Scope",
        "",
        f"- {summary['n_tracking_files']} tracking files aligned with the dynamic-event files.",
        f"- {summary['n_chance_player_rows']:,} player-chance rows, {summary['n_touch_rows']:,} touches and {summary['n_shot_rows']:,} shots.",
        f"- {summary['tracking_models']} models fit; {summary['tracking_models_ok']} converged. Permutations per model: {settings['n_permutations']:,} (seed {settings['seed']}).",
        f"- Tracking made/missed outcomes equal hotness stage `Y_raw` for every shot ({summary['n_makes']} makes, {summary['n_misses']} misses).",
        "- Hotness is computed from the player's shots strictly before each chance, touch or shot frame, by the same code for the observed order and every permuted order.",
        "- Models include player, game, period and quarter-third effects, player baseline FG% and minutes played before. "
        "Chance and touch models also adjust for whether the row starts in the same possession as the player's previous shot (offensive-rebound and putback sequences) and for the chance start type. "
        "Spatial chance outcomes additionally adjust for log chance duration, which sets how many frames are averaged; touch counts and passes are not adjusted for duration because it is partly a consequence of them.",
        "",
        "## Inference",
        "",
        "Whole shots are re-ordered at random within each player-game, the hotness exposures are rebuilt, and every model is refit with the same estimator. "
        "`null_mean` is the estimator's built-in bias (a run of makes early in a short sequence leaves fewer makes later). "
        "Estimates are corrected by it, p-values are rank-based against the null, and intervals use the null SD. "
        "BH q-values adjust across the six hotness measures within each panel and outcome, not across outcomes. Wald results are kept in the CSV for reference only.",
        "",
        f"## Prior make-streak estimates (per 1 SD, baseline tracking specification)",
        "",
        "| Panel | Outcome | N | Observed | Null mean | Corrected estimate (95% null-based interval) | Scale | Permutation p | BH q |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for _, outcomes in SECTIONS:
        for panel, outcome in outcomes:
            row = _lookup(primary, panel, outcome)
            lines.append(
                f"| {panel} | {LABELS[(panel, outcome)]} | {int(row['n']):,} | {row['statistic']:+.3f} | {row['null_mean']:+.3f} | "
                f"{_effect(row)} | {_scale(row['family'])} | {row['p_value_permutation']:.3f} | {_q(row['p_value_bh'])} |"
            )
    lines.extend(["", "Observed and null mean are on the model scale (log-odds, log-rate, or outcome SD).", ""])
    if extra_figures:
        lines.extend(["## Figures", ""])
        for caption, name in extra_figures:
            lines.extend([f"**{caption}**", "", f"![{caption}]({name})", ""])
    lines.extend(["## Readout", ""])
    for title, outcomes in SECTIONS:
        lines.append(f"**{title}**")
        lines.append("")
        for panel, outcome in outcomes:
            lines.append(f"- {_sentence(_lookup(primary, panel, outcome), LABELS[(panel, outcome)])}.")
        lines.append("")

    if len(adjusted) == 1:
        row = adjusted.iloc[0]
        base = _lookup(primary, "shot", "tracking_defender_distance_start")
        lines.extend([
            "**Does the shot-start defender-distance result survive holding shot distance fixed?**",
            "",
            f"- Baseline: corrected SD {_effect(base)}, permutation p = {base['p_value_permutation']:.3f}.",
            f"- Adding shot distance and shot clock: corrected SD {_effect(row)}, permutation p = {row['p_value_permutation']:.3f}, "
            f"BH q = {_q(row['p_value_bh'])}. The estimate is {abs(row['bias_corrected_statistic']) / abs(base['bias_corrected_statistic']):.0%} "
            "of the baseline size. Longer shots come with more distant defenders, so part of the baseline association is shot distance, not defensive treatment.",
            "",
        ])

    passing = primary[primary["p_value_bh"] <= BH_THRESHOLD]
    if passing.empty:
        lines.append(f"No tracking outcome passes BH q <= {BH_THRESHOLD} for the prior make streak.")
    else:
        names = ", ".join(f"{r['panel']}:{r['outcome']}" for _, r in passing.iterrows())
        lines.append(f"Outcomes passing BH q <= {BH_THRESHOLD} for the prior make streak: {names}.")
    lines.extend([
        "",
        "## Caveats",
        "",
        "- The earlier `denied_proxy` (no touch and mean nearest-defender distance within 3 ft) is no longer modeled. It was driven by chances that start right after the player's own miss and by chances with only one or two sampled frames, and it is not a labeled denial event. "
        "The continuous distance and tight-coverage outcomes above replace it.",
        "- Nearest-defender distance uses the nearest of the five defenders, not the assigned matchup. Chance means are sampled once per second, so they are representative, not frame-exact.",
        "- The null treats whole shots as exchangeable within a player-game. It removes the finite-sequence bias but does not reproduce real serial dependence in shot characteristics.",
        "- BH correction is within panel and outcome across hotness measures only. Across all outcomes and measures a few small p-values are expected by chance.",
        "- The shot panel repeats the shot-level analysis with tracked defender distance; it shares shots and exposures with the permutation stage and is not independent evidence.",
        "- Associations are observational and exploratory. Pass intent and defender assignments outside these 10 games should not be generalized.",
        "",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

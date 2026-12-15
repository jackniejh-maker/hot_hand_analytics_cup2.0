"""
Make-vs-miss stage orchestration: load hotness stage -> build permutation data -> primary
test -> secondary tests -> synthetic calibration check -> figures -> outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Dict, Optional

import numpy as np
import pandas as pd
from ingest.serialization import json_safe as _json_safe

from . import data as data_mod
from . import figures as fig_mod
from . import inference as inf_mod
from . import permute as perm_mod
from . import synthetic as synth_mod

B_PRIMARY = 10000
SEED = 20260917


def _code_fingerprint() -> str:
    """A lightweight stand-in for a git commit hash (no git repo in this
    environment): a SHA-256 of every make_miss source file's contents,
    concatenated in a fixed order, so at least a byte-for-byte code change
    is detectable even without version control.
    """
    h = hashlib.sha256()
    d = os.path.dirname(os.path.abspath(__file__))
    for fname in sorted(os.listdir(d)):
        if fname.endswith(".py"):
            with open(os.path.join(d, fname), "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:16]


def run_make_miss(output_dir: str, hotness_path: Optional[str] = None,
               B: int = B_PRIMARY, seed: int = SEED) -> Dict:
    os.makedirs(output_dir, exist_ok=True)

    df = data_mod.load_hotness_dataset(hotness_path)
    readiness = data_mod.verify_hotness_input(df)
    if readiness["missing_required_columns"]:
        raise ValueError(f"Hotness stage input is missing required columns: {readiness['missing_required_columns']}")

    pdata = data_mod.build_permutation_data(df)
    shot_count_report = data_mod.shot_count_distribution_report(pdata)

    rng = np.random.default_rng(seed)
    y_matrix = perm_mod.generate_permutations(pdata, B=B, rng=rng, include_observed_as_row0=True)

    # ---- primary + adjusted ----
    pw = perm_mod.compute_primary_and_adjusted(y_matrix, pdata)
    t_raw, t_adj = pw["t_raw"], pw["t_adj"]
    primary_summary = inf_mod.summarize_null(t_raw[0], t_raw[1:])
    adjusted_summary = inf_mod.summarize_null(t_adj[0], t_adj[1:])
    primary_summary["n_prev1"] = int(pw["n_prev1"][0]); primary_summary["n_prev0"] = int(pw["n_prev0"][0])
    adjusted_summary["n_prev1_valid"] = int(pw["n_prev1_valid"][0]); adjusted_summary["n_prev0_valid"] = int(pw["n_prev0_valid"][0])
    primary_classification = inf_mod.classify_outcome(primary_summary)
    adjusted_classification = inf_mod.classify_outcome(adjusted_summary)

    # ---- secondary: streak-based ----
    streak_results = {}
    for name, k in [("streak_2plus", 2), ("streak_3plus", 3)]:
        stat = perm_mod.compute_streak_stat(y_matrix, pdata, min_streak=k)
        streak_results[name] = inf_mod.summarize_null(stat[0], stat[1:])

    # ---- secondary: rolling hotness ----
    rolling = perm_mod.compute_rolling_secondary_stats(y_matrix, pdata)
    secondary_summaries = {}
    for name in ["prior3", "prior5", "prior7", "ewma"]:
        arr = rolling[f"{name}_slope_adj"]
        secondary_summaries[f"{name}_adjusted"] = inf_mod.summarize_null(arr[0], arr[1:])
        arr_raw = rolling[f"{name}_slope_raw"]
        secondary_summaries[f"{name}_raw"] = inf_mod.summarize_null(arr_raw[0], arr_raw[1:])

    # ---- synthetic null sanity check ----
    synthetic_check = synth_mod.run_synthetic_null_check(pdata, n_replications=200, B=1000, seed=seed)

    # ---- figures ----
    fig_results = {
        "t_raw_null": t_raw[1:], "t_adj_null": t_adj[1:],
        "primary_summary": primary_summary, "adjusted_summary": adjusted_summary,
        "secondary_summaries": {k: v for k, v in secondary_summaries.items() if k.endswith("_adjusted")},
        "synthetic_check": synthetic_check,
    }
    fig_paths = fig_mod.build_all_figures(fig_results, os.path.join(output_dir, "figures"))

    # ---- write null-distribution dataset ----
    null_df = pd.DataFrame({
        "permutation_id": np.arange(len(t_raw)),
        "is_observed": np.arange(len(t_raw)) == 0,
        "t_raw": t_raw, "t_adj": t_adj,
        "streak_2plus": streak_results["streak_2plus"]["observed"] if False else None,  # placeholder overwritten below
    })
    null_df = null_df.drop(columns=["streak_2plus"])
    for name, k in [("streak_2plus", 2), ("streak_3plus", 3)]:
        stat = perm_mod.compute_streak_stat(y_matrix, pdata, min_streak=k)
        null_df[name] = stat
    for name in ["prior3", "prior5", "prior7", "ewma"]:
        null_df[f"{name}_slope_raw"] = rolling[f"{name}_slope_raw"]
        null_df[f"{name}_slope_adj"] = rolling[f"{name}_slope_adj"]
    null_df.to_csv(os.path.join(output_dir, "stage5_null_distribution.csv"), index=False)

    # ---- write summary / metadata files ----
    primary_file = {
        "statistic_name": "P(Make_t | Make_t-1) - P(Make_t | Miss_t-1)",
        "observed_value": primary_summary["observed"],
        "n_shots_total": pdata.n, "n_pairs": len(pdata.pair_prev_idx),
        "n_player_games": shot_count_report["n_player_games"],
        "n_player_games_contributing_pairs": shot_count_report["n_player_games_contributing_pairs"],
        "random_seed": seed, "n_permutations": B,
    }
    with open(os.path.join(output_dir, "stage5_primary_observed_statistic.json"), "w") as f:
        json.dump(_json_safe(primary_file), f, indent=2)

    summary_file = {
        "primary": {**primary_summary, "classification": primary_classification},
        "adjusted_secondary": {**adjusted_summary, "classification": adjusted_classification},
        "streak_secondary": streak_results,
        "rolling_secondary": secondary_summaries,
        "shot_count_distribution": shot_count_report,
        "synthetic_null_check": {k: v for k, v in synthetic_check.items() if not k.startswith("p_values")},
    }
    with open(os.path.join(output_dir, "stage5_summary.json"), "w") as f:
        json.dump(_json_safe(summary_file), f, indent=2)

    repro = {
        "stage4_dataset_path": data_mod.find_file(
            data_mod.HOTNESS_CANDIDATE_DIRS, "stage4_hotness_dataset.pkl", hotness_path
        ),
        "stage3_model_version": df["model_version"].unique().tolist() if "model_version" in df else None,
        "primary_model_spec": df["primary_model_spec"].unique().tolist() if "primary_model_spec" in df else None,
        "stage5_code_fingerprint_sha256_16": _code_fingerprint(),
        "random_seed": seed, "n_permutations_primary": B,
        "n_replications_synthetic_check": synthetic_check["n_replications"],
        "B_per_synthetic_replication": synthetic_check["B_per_replication"],
        "python_version": sys.version, "numpy_version": np.__version__, "pandas_version": pd.__version__,
    }
    with open(os.path.join(output_dir, "stage5_reproducibility_metadata.json"), "w") as f:
        json.dump(_json_safe(repro), f, indent=2)

    status = {
        "stage": 5,
        "primary_test": "within-player/game outcome permutation test, previous-make vs previous-miss",
        "primary_p_value_literal_formula": primary_summary["empirical_p_value_two_sided"],
        "primary_p_value_rank_based": primary_summary["empirical_p_value_rank_based"],
        "primary_classification": primary_classification,
        "adjusted_p_value_literal_formula": adjusted_summary["empirical_p_value_two_sided"],
        "adjusted_p_value_rank_based": adjusted_summary["empirical_p_value_rank_based"],
        "adjusted_classification": adjusted_classification,
        "synthetic_null_well_calibrated": synthetic_check["well_calibrated"],
        "sections_completed": "primary permutation test, secondary rolling/streak tests, "
                               "synthetic calibration check, invariant tests, figures",
        "not_started": "GLMM, Bayesian hierarchical model, player-specific random slopes, formal mediation, "
                        "defender-quality estimation, tracking-derived help-defense features, quarter/halftime inference",
    }
    with open(os.path.join(output_dir, "stage5_status.json"), "w") as f:
        json.dump(_json_safe(status), f, indent=2)

    return {
        "pdata": pdata, "shot_count_report": shot_count_report,
        "primary_summary": primary_summary, "adjusted_summary": adjusted_summary,
        "primary_classification": primary_classification, "adjusted_classification": adjusted_classification,
        "streak_results": streak_results, "secondary_summaries": secondary_summaries,
        "synthetic_check": synthetic_check, "fig_paths": fig_paths, "status": status,
        "t_raw": t_raw, "t_adj": t_adj, "null_df": null_df,
    }

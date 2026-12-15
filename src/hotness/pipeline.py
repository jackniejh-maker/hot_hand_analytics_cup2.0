"""
Hotness stage orchestration: ability -> hotness -> descriptive analysis ->
figures -> outputs. See scripts/run_hotness.py for the CLI entry point.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import pandas as pd

from ingest import canonicalize as canon_mod
from ingest import loading as s1_loading
from ingest import opendata
from ingest.config import discover_paths
from ingest.serialization import json_safe as _json_safe

from . import ability as ability_mod
from . import data as data_mod
from . import descriptive as desc_mod
from . import figures as fig_mod
from . import hotness as hotness_mod
from . import validate as validate_mod


def run_hotness(output_dir: str, ingest_path: Optional[str] = None, expected_make_path: Optional[str] = None,
               aggregates_path: Optional[str] = None, aliases_path: Optional[str] = None) -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    fig_dir = os.path.join(output_dir, "figures")

    # ---- 1. load frozen expected-make stage + ingest stage context ----
    df = data_mod.load_frozen_and_context(ingest_path, expected_make_path)
    readiness = data_mod.modeling_readiness_check(df)

    # ---- 2. player ability ----
    paths = discover_paths()
    alias_path = aliases_path or paths.reference_files.get("player_id_aliases")
    agg_path = aggregates_path or paths.reference_files.get("shots_aggregates")
    alias_df = s1_loading.load_player_id_aliases(alias_path)
    canon_result = canon_mod.build_canonicalization(alias_df)
    agg = opendata.read_csv(agg_path)

    season_totals = ability_mod.build_season_totals(agg, canon_result)
    overall_ability = ability_mod.leave_this_game_out_overall_ability(df, season_totals)
    zone_ability = ability_mod.leave_this_game_out_zone_ability(df, season_totals, overall_ability)
    ability_validation = ability_mod.validate_ability(overall_ability, df, season_totals)

    df = df.merge(overall_ability, on=["gameId", "canonical_player_id"], how="left")
    df["zone_family"] = df["region"].map(ability_mod.ZONE_FAMILY_MAP)
    df = df.merge(
        zone_ability[["gameId", "canonical_player_id", "zone_family", "zone_prior_attempts",
                      "zone_prior_makes", "zone_ability_fg_pct", "zone_ability_source"]],
        on=["gameId", "canonical_player_id", "zone_family"], how="left"
    )

    # ---- 3. hotness construction ----
    d = hotness_mod.build_hotness_dataset(df)
    quarter_len_check = hotness_mod.verify_quarter_length_assumption(d)
    hotness_coverage = validate_mod.hotness_coverage_report(d)

    # ---- 4. descriptive analysis ----
    baseline = desc_mod.overall_baseline(d)
    prev_tbl = desc_mod.prev_make_vs_miss(d)
    make_streak_tbl = desc_mod.streak_bucket_table(d, "prior_make_streak_bucket")
    miss_streak_tbl = desc_mod.streak_bucket_table(d, "prior_miss_streak_bucket")
    ability_strat_tbl = desc_mod.ability_stratified_prev_shot_effect(d)
    selection_tbl = desc_mod.shot_selection_by_streak(d)
    defense_tbl = desc_mod.defensive_response_by_streak(d)
    blocked_report = desc_mod.blocked_shots_report(d)
    catch_shoot_tbl = desc_mod.catch_shoot_directional_analysis(d)

    # ---- 5. figures ----
    fig_paths = fig_mod.build_all_figures(d, fig_dir)

    # ---- write everything ----
    d.to_csv(os.path.join(output_dir, "stage4_hotness_dataset.csv"), index=False)
    d.to_pickle(os.path.join(output_dir, "stage4_hotness_dataset.pkl"))

    overall_ability.to_csv(os.path.join(output_dir, "stage4_player_ability_overall.csv"), index=False)
    zone_ability.to_csv(os.path.join(output_dir, "stage4_player_ability_by_zone.csv"), index=False)

    prev_tbl.to_csv(os.path.join(output_dir, "stage4_prev_make_vs_miss.csv"), index=False)
    make_streak_tbl.to_csv(os.path.join(output_dir, "stage4_make_streak_analysis.csv"), index=False)
    miss_streak_tbl.to_csv(os.path.join(output_dir, "stage4_miss_streak_analysis.csv"), index=False)
    ability_strat_tbl.to_csv(os.path.join(output_dir, "stage4_ability_stratified_prev_effect.csv"), index=False)
    selection_tbl.to_csv(os.path.join(output_dir, "stage4_shot_selection_by_streak.csv"), index=False)
    defense_tbl.to_csv(os.path.join(output_dir, "stage4_defensive_response_by_streak.csv"), index=False)
    catch_shoot_tbl.to_csv(os.path.join(output_dir, "stage4_catch_shoot_directional_analysis.csv"), index=False)

    with open(os.path.join(output_dir, "stage4_readiness_check.json"), "w") as f:
        json.dump(_json_safe(readiness), f, indent=2)
    with open(os.path.join(output_dir, "stage4_ability_validation.json"), "w") as f:
        json.dump(_json_safe(ability_validation), f, indent=2)
    with open(os.path.join(output_dir, "stage4_hotness_coverage.json"), "w") as f:
        json.dump(_json_safe(hotness_coverage), f, indent=2)
    with open(os.path.join(output_dir, "stage4_quarter_length_check.json"), "w") as f:
        json.dump(_json_safe(quarter_len_check), f, indent=2)
    with open(os.path.join(output_dir, "stage4_overall_baseline.json"), "w") as f:
        json.dump(_json_safe(baseline), f, indent=2)
    with open(os.path.join(output_dir, "stage4_blocked_shots_report.json"), "w") as f:
        json.dump(_json_safe(blocked_report), f, indent=2)
    with open(os.path.join(output_dir, "stage4_catch_shoot_directional_analysis.json"), "w") as f:
        json.dump(_json_safe(catch_shoot_tbl.to_dict(orient="records")), f, indent=2)

    status = {
        "stage": 4,
        "sections_completed": "player ability + hotness construction + descriptive analysis + catch/shoot directionality extension + figures",
        "not_started": "permutation test, GLMM/Bayesian model, formal mediation, defender-quality estimation, advanced tracking features",
        "n_shots": len(d),
        "n_games": int(d["gameId"].nunique()),
        "primary_p_hat_source": d["primary_model_spec"].unique().tolist(),
        "ability_coverage_pct_shots": ability_validation["pct_shots_with_valid_ability_prior"],
    }
    with open(os.path.join(output_dir, "stage4_status.json"), "w") as f:
        json.dump(_json_safe(status), f, indent=2)

    return {
        "df": d, "readiness": readiness, "overall_ability": overall_ability, "zone_ability": zone_ability,
        "ability_validation": ability_validation, "hotness_coverage": hotness_coverage,
        "quarter_len_check": quarter_len_check, "baseline": baseline, "prev_tbl": prev_tbl,
        "make_streak_tbl": make_streak_tbl, "miss_streak_tbl": miss_streak_tbl,
        "ability_strat_tbl": ability_strat_tbl, "selection_tbl": selection_tbl, "defense_tbl": defense_tbl,
        "blocked_report": blocked_report, "catch_shoot_tbl": catch_shoot_tbl,
        "fig_paths": fig_paths, "status": status,
    }

"""
Ingest stage pipeline orchestration.

Public entry point: `run_ingest(output_dir=..., extra_raw_dirs=None)`.
Discovers whatever per-game raw files and reference files are actually on
disk (see config.py), builds the shot-level table for every discovered
game, canonicalizes player ids, sorts/indexes chronologically, validates,
and writes all ingest stage deliverables to `output_dir`.

No game ids are hard-coded anywhere in this module.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import pandas as pd

from . import config as config_mod
from . import loading
from . import canonicalize as canon_mod
from . import joins as joins_mod
from . import actions as actions_mod
from . import chronological as chrono_mod
from . import validate as validate_mod
from .serialization import json_safe as _json_safe


def run_ingest(output_dir: str, extra_raw_dirs: Optional[List[str]] = None) -> Dict:
    """Run the full ingest stage pipeline and write all deliverables to
    `output_dir`. Returns a dict with the key in-memory artifacts (mainly
    useful for tests), so callers don't have to re-read the files back in.
    """
    os.makedirs(output_dir, exist_ok=True)

    paths = config_mod.discover_paths(extra_dirs=extra_raw_dirs)

    alias_df = loading.load_player_id_aliases(paths.reference_files.get("player_id_aliases"))
    canon_result = canon_mod.build_canonicalization(alias_df)

    per_game_tables = []
    per_game_actions = []
    action_diag_by_game = {}
    load_errors = {}
    ft_points_by_game: Dict[int, Dict[int, int]] = {}

    for game_id, game_paths in sorted(paths.games.items()):
        try:
            dyn = loading.load_dynamic_events(game_paths["dynamic_events"])
        except ValueError as e:
            load_errors[game_id] = str(e)
            continue
        game_data = loading.load_game_data(game_paths.get("game_data"))

        shot_table, touch_actions_long = joins_mod.build_game_shot_table(dyn, game_data, game_id)
        per_game_tables.append(shot_table)
        touch_actions_long["gameId"] = game_id
        per_game_actions.append(touch_actions_long)
        action_diag_by_game[game_id] = actions_mod.diagnose_action_table_overlap(dyn)

        # ALL free throws (not just those linked to a specific fouled shot --
        # non-shooting/technical/bonus free throws belong to no shot row at
        # all, since ingest stage's grain is one-row-per-field-goal-attempt), by
        # offensive team, for the score-reconciliation validation check.
        team_ft_points: Dict[int, int] = {}
        for ft in dyn["free_throws"]:
            if ft.get("outcome"):
                team_ft_points[ft["offTeamId"]] = team_ft_points.get(ft["offTeamId"], 0) + 1
        ft_points_by_game[game_id] = team_ft_points

    if not per_game_tables:
        raise RuntimeError(
            "Ingest stage found no usable per-game dynamic_events files. "
            f"Paths searched: {paths.raw_dirs_searched}"
        )

    shots_df = pd.concat(per_game_tables, ignore_index=True)
    touch_actions_long_all = pd.concat(per_game_actions, ignore_index=True) if per_game_actions else pd.DataFrame()

    # --- canonicalization (applied once, across every game) ---
    shots_df["source_shooterId"] = shots_df["shooterId"]
    shots_df["canonical_player_id"] = shots_df["shooterId"].apply(canon_result.canonicalize)
    # keep the pass/matchup/touch defender ids traceable too, without
    # silently rewriting them into new "primary" columns the plan didn't ask for
    for col in ("touch_defenderId", "matchupDefId", "closestDefId"):
        if col in shots_df.columns:
            shots_df[f"{col}_canonical"] = shots_df[col].apply(
                lambda v: canon_result.canonicalize(v) if pd.notna(v) else v
            )

    # --- chronological ordering + leakage-safe index fields ---
    shots_df, chrono_diag = chrono_mod.sort_and_index(shots_df, player_col="canonical_player_id")

    # --- validation ---
    action_overlap_summary = {
        "by_game": action_diag_by_game,
    }
    matches_df = loading.load_matches(paths.reference_files.get("matches"))
    report = validate_mod.build_full_report(shots_df, chrono_diag, canon_result, action_overlap_summary, matches_df,
                                             ft_points_by_game=ft_points_by_game)
    report["games_discovered"] = sorted(paths.games.keys())
    report["games_with_load_errors"] = load_errors
    report["raw_dirs_searched"] = paths.raw_dirs_searched
    report["reference_files_used"] = paths.reference_files

    # --- write outputs ---
    _write_outputs(shots_df, touch_actions_long_all, report, canon_result, output_dir)

    return {
        "shots_df": shots_df,
        "touch_actions_long": touch_actions_long_all,
        "report": report,
        "canon_result": canon_result,
        "paths": paths,
    }


def _flatten_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """CSV can't hold python lists/dicts. Everything list/dict-typed either
    already has a _str companion column (built during joins) or gets
    JSON-stringified here so no information is silently dropped -- the
    canonical, fully-typed version of the table is always the pickle output.
    """
    out = df.copy()
    for col in out.columns:
        if out[col].apply(lambda v: isinstance(v, (list, dict))).any():
            out[col] = out[col].apply(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    return out


def _write_outputs(shots_df: pd.DataFrame, touch_actions_long: pd.DataFrame,
                    report: Dict, canon_result, output_dir: str) -> None:
    # Main table. Parquet is the analysis plan's preferred format, but pyarrow /
    # fastparquet are not installed and this environment has no network
    # access to install them -- documented, not silently worked around.
    # We instead write:
    #   * a fully-typed pickle (.pkl) -- lossless, preserves list/dict columns
    #   * a CSV -- portable, with list/dict columns JSON-stringified
    shots_df.to_pickle(os.path.join(output_dir, "stage1_shots.pkl"))
    _flatten_for_csv(shots_df).to_csv(os.path.join(output_dir, "stage1_shots.csv"), index=False)

    touch_actions_long.to_pickle(os.path.join(output_dir, "stage1_touch_actions_long.pkl"))
    _flatten_for_csv(touch_actions_long).to_csv(
        os.path.join(output_dir, "stage1_touch_actions_long.csv"), index=False
    )

    canon_result.alias_table.to_csv(os.path.join(output_dir, "stage1_canonicalization_table.csv"), index=False)

    with open(os.path.join(output_dir, "stage1_validation_report.json"), "w") as f:
        json.dump(_json_safe(report), f, indent=2, default=str)

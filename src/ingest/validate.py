"""
Validation checks.

Every function here returns a plain dict of numbers/strings/small lists so
the results can be dumped straight to the validation report (markdown) and
also asserted on in tests. Nothing here mutates the input DataFrame.
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd


def check_uniqueness(df: pd.DataFrame) -> Dict:
    dup = df.duplicated(subset=["shot_uid"], keep=False)
    return {
        "n_rows": len(df),
        "n_unique_shot_uid": df["shot_uid"].nunique(),
        "n_duplicate_shot_uid_rows": int(dup.sum()),
        "duplicate_examples": df.loc[dup, "shot_uid"].unique().tolist()[:10],
    }


def check_counts_by_game(df: pd.DataFrame) -> Dict:
    return df.groupby("gameId").size().to_dict()


def check_counts_by_team(df: pd.DataFrame) -> Dict:
    col = "shooter_teamName" if "shooter_teamName" in df.columns else "offTeamId"
    return df.groupby(col).size().to_dict()


def check_counts_by_player(df: pd.DataFrame, player_col: str = "canonical_player_id") -> Dict:
    counts = df.groupby(player_col).size()
    return {"n_distinct_players": int(counts.shape[0]), "min": int(counts.min()),
            "max": int(counts.max()), "median": float(counts.median())}


def check_missing_keys(df: pd.DataFrame) -> Dict:
    return {
        "missing_chanceId": int(df["chanceId"].isna().sum()),
        "missing_touchId": int(df["touchId"].isna().sum()),
        "missing_shooterId": int(df["shooterId"].isna().sum()),
        "missing_touchId_examples": df.loc[df["touchId"].isna(),
                                            ["shot_uid", "shotType", "complexShotType"]].to_dict("records"),
    }


def check_join_coverage(df: pd.DataFrame) -> Dict:
    n = len(df)

    def pct(mask):
        return round(100 * mask.sum() / n, 1) if n else None

    report = {
        "touches": {
            "matched_pct": pct(~df["touch_missing"]),
            "missing_pct": pct(df["touch_missing"]),
        },
        "passes": df["pass_join_status"].value_counts().to_dict(),
        "matchups": df["matchup_join_status"].value_counts().to_dict(),
        "chance_players": df["chance_players_join_status"].value_counts().to_dict(),
    }
    return report


def check_quality_gating(df: pd.DataFrame) -> Dict:
    qi_dist = df["chance_qualityIndex"].value_counts().sort_index().to_dict()
    usable_dist = df["chance_usable"].value_counts().to_dict()
    gates = {}
    for threshold in (2, 3, 4, 5):
        kept = int((df["chance_qualityIndex"] >= threshold).sum())
        gates[f"qualityIndex>={threshold}"] = {"kept": kept, "dropped": len(df) - kept}
    return {
        "qualityIndex_distribution_of_shots_parent_chance": qi_dist,
        "usable_distribution_of_shots_parent_chance": usable_dist,
        "gating_impact": gates,
    }


def check_fga_convention(df: pd.DataFrame) -> Dict:
    return {
        "n_raw_shot_events": int(df["is_raw_fga"].sum()),
        "n_fiba_fga": int(df["is_fiba_fga"].sum()),
        "n_excluded_fouled_and_missed": int((~df["is_fiba_fga"]).sum()),
        "n_fouled_shots": int(df["fouled"].sum()),
        "n_fouled_shots_with_linked_free_throws": int((df["linked_ft_attempts"] > 0).sum()),
    }


def check_ordering(df: pd.DataFrame, chrono_diagnostics: Dict) -> Dict:
    out = dict(chrono_diagnostics)
    # shot_index_game must be a contiguous 1..N per game
    bad_games = []
    for gid, g in df.groupby("gameId"):
        expected = list(range(1, len(g) + 1))
        if g.sort_values("shot_index_game")["shot_index_game"].tolist() != expected:
            bad_games.append(int(gid))
    out["games_with_non_contiguous_shot_index_game"] = bad_games
    return out


def check_canonicalization(df: pd.DataFrame, canon_result) -> Dict:
    n_changed = int((df["shooterId"].astype("Int64") != df["canonical_player_id"].astype("Int64")).sum())
    return {
        "n_alias_rows_in_reference_table": len(canon_result.alias_table),
        "n_source_ids_that_get_rewritten": len(canon_result.affected_source_ids),
        "n_shot_rows_whose_shooterId_was_rewritten_in_this_dataset": n_changed,
        "low_name_similarity_pairs_flagged_for_review": canon_result.low_similarity_pairs[
            ["player_id", "player_name", "canonical_player_id", "canonical_player_name", "name_similarity"]
        ].to_dict("records") if len(canon_result.low_similarity_pairs) else [],
    }


def check_impossible_values(df: pd.DataFrame) -> Dict:
    issues = {}
    issues["negative_startFrame"] = int((df["startFrame"] < 0).sum())
    issues["endFrame_before_startFrame"] = int((df["endFrame"] < df["startFrame"]).sum())
    issues["negative_shotClock"] = int((df["shotClock"] < 0).sum()) if "shotClock" in df else None
    issues["negative_distance"] = int((df["distance"] < 0).sum()) if "distance" in df else None
    # gameClock counts DOWN within a period, so endGameClock must never exceed
    # startGameClock for the same event.
    if "startGameClock" in df and "endGameClock" in df:
        issues["endGameClock_after_startGameClock"] = int(
            (df["endGameClock"] > df["startGameClock"]).sum()
        )
    return issues


def check_score_reconciliation(df: pd.DataFrame, matches_df: pd.DataFrame,
                                ft_points_by_game: Dict[int, Dict[int, int]] = None) -> Dict:
    """Reconcile team points computed from `shots` + ALL `free_throws`
    (not just free throws linked to a specific fouled shot -- technical and
    non-shooting bonus free throws belong to no shot row at all, since
    The ingest stage's grain is one-row-per-field-goal-attempt) against the official
    final score in matches.json, per game.

    KNOWN_ISSUES.md flags this exact reconciliation as a meaningful ingest stage
    sanity check: team points from `chances.ptsScored` do NOT reconcile in
    ~half of all games (mislabelled offTeamId on chances involving
    technical/unsportsmanlike free throws), but points computed from
    `shots` + the full `free_throws` table should match exactly for all 10
    published games. This is therefore a strong per-game correctness signal
    for the shots table itself.
    """
    out = {}
    if matches_df.empty:
        out["status"] = "matches.json not found -- reconciliation skipped"
        return out
    ft_points_by_game = ft_points_by_game or {}

    for game_id, g in df.groupby("gameId"):
        fg_points = (g["outcome"].astype(bool) * g["three"].map({True: 3, False: 2})).groupby(g["offTeamId"]).sum()
        ft_points = pd.Series(ft_points_by_game.get(int(game_id), {}), dtype="float64")
        team_points = fg_points.add(ft_points, fill_value=0)

        match_row = matches_df[matches_df["id"] == game_id]
        if match_row.empty:
            out[str(game_id)] = {"status": "game not found in matches.json"}
            continue
        match_row = match_row.iloc[0]
        home_id, away_id = match_row["home_team.id"], match_row["away_team.id"]
        computed_home = int(team_points.get(home_id, 0))
        computed_away = int(team_points.get(away_id, 0))
        official_home, official_away = int(match_row["home_score"]), int(match_row["away_score"])
        out[str(game_id)] = {
            "computed_from_shots_and_all_free_throws": {"home": computed_home, "away": computed_away},
            "official_final_score": {"home": official_home, "away": official_away},
            "matches_exactly": (computed_home == official_home and computed_away == official_away),
        }
    return out


def build_full_report(df: pd.DataFrame, chrono_diagnostics: Dict, canon_result, actions_diag: Dict,
                       matches_df: pd.DataFrame = None, ft_points_by_game: Dict = None) -> Dict:
    report = {
        "uniqueness": check_uniqueness(df),
        "counts_by_game": check_counts_by_game(df),
        "counts_by_team": check_counts_by_team(df),
        "counts_by_player": check_counts_by_player(df),
        "missing_keys": check_missing_keys(df),
        "join_coverage": check_join_coverage(df),
        "quality_gating": check_quality_gating(df),
        "fga_convention": check_fga_convention(df),
        "ordering": check_ordering(df, chrono_diagnostics),
        "canonicalization": check_canonicalization(df, canon_result),
        "impossible_values": check_impossible_values(df),
        "action_table_diagnostics": actions_diag,
    }
    if matches_df is not None:
        report["score_reconciliation"] = check_score_reconciliation(df, matches_df, ft_points_by_game)
    return report

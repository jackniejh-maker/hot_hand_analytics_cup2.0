"""
Hotness stage, Part 1 -- player baseline ability.

Builds a leave-this-game-out FG% prior for every (gameId, canonical_player_id)
appearing in the ingest and expected-make shot data, from the season aggregate CSV
(`acb_shotsaggregates_20252026.csv`), which covers 293 games -- far more
than the 10 detailed games this project has event-level data for.

Two things make this harder than a single lookup, both handled explicitly
here rather than glossed over:

1. **Traded players get 2-3 rows** (one per team, plus a `team_name ==
   "total"` row) in the aggregate. Summing all rows double-counts them --
   `_season_totals_per_raw_id` picks the `total` row when present, the
   single row otherwise, and only sums >1 rows in the (undocumented,
   should-not-happen) case of multiple rows with no `total` row.
2. **9 players in ACB 2025-2026 appear under two different `player_id`
   values across games** (KNOWN_ISSUES.md), so the aggregate can hold
   *two separate rows for the same real person* under two different raw
   ids. `_season_totals_per_canonical_id` maps each raw id through
   `player_id_aliases.csv` and SUMS across every raw id that maps to the
   same canonical id -- otherwise a player's "season total" would silently
   exclude every game where they were recorded under their other id. This
   is empirically live in this dataset: 5 of the players who took a shot
   in the 10 detailed games (Alex Reyes, Nihad Dedovic/Djedovic, Derek
   Needham, Jose Ignacio "Pepe" Vildoza, Kameron Taylor) have an aliased
   partner id with additional season shots recorded under it.

The current-game contribution subtracted out is computed using the SAME
attempt convention the aggregate uses (FIBA/box-score `attempts`, i.e.
`is_fiba_fga == True`, per KNOWN_ISSUES.md's "Shot attempts convention" --
matching units on both sides of the subtraction, not raw shot-event counts).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Season-aggregate zone-family columns that line up EXACTLY with a ingest stage
# per-shot field, used for the context-specific ability hierarchy
#. Chosen because the match is exact and
# documented, not inferred:
#   - `contested`      matches shots.md's `contested` boolean exactly
#     (contested = contestLevel in {average, plus, blocked}).
#   - `catchAndShoot`   matches shots.md's `catchAndShoot` boolean exactly.
#   - zone family       matches aggregates_columns.md's rim / short_midrange_paint
#     / long_midrange / three families, built from `region` using the SAME
#     region->family grouping the aggregates document (not our expected-make stage
#     `_coarse_zone`, which is coarser and NOT used here).
ZONE_FAMILY_MAP = {
    "ra": "rim",
    "key": "short_midrange_paint",
    "left corner two": "long_midrange", "right corner two": "long_midrange",
    "left wing two": "long_midrange", "right wing two": "long_midrange", "middle two": "long_midrange",
    "left corner three": "three", "right corner three": "three",
    "left wing three": "three", "right wing three": "three", "middle three": "three",
    # backcourt / far: no family, per aggregates_columns.md -- left unmapped (NaN)
}
ZONE_FAMILIES = ["rim", "short_midrange_paint", "long_midrange", "three"]
ZONE_FAMILY_AGG_COLS = {
    "rim": ("rim_attempts", "rim_mades"),
    "short_midrange_paint": ("short_midrange_paint_attempts", "short_midrange_paint_mades"),
    "long_midrange": ("long_midrange_attempts", "long_midrange_mades"),
    "three": ("zone_three_attempts", "zone_three_mades"),
}

MIN_PRIOR_ATTEMPTS_FOR_ZONE_ABILITY = 15  # explicit minimum-sample rule.4


def _season_totals_per_raw_id(agg: pd.DataFrame, value_cols: List[str]) -> pd.DataFrame:
    """One row per raw player_id, summing the right rows: the `total` row
    when a player has one (traded mid-season), else their single row.
    Flags (and, defensively, sums) the undocumented case of >1 rows with
    no `total` row rather than silently picking one.
    """
    out_rows = []
    anomalies = []
    for pid, g in agg.groupby("player_id"):
        total_rows = g[g["team_name"] == "total"]
        if len(total_rows) == 1:
            row = total_rows.iloc[0]
        elif len(g) == 1:
            row = g.iloc[0]
        else:
            anomalies.append(int(pid))
            row = g[value_cols].sum(numeric_only=True)
            row["player_id"] = pid
            row["player_name"] = g["player_name"].iloc[0]
        out_rows.append({"player_id": int(pid), "player_name": row.get("player_name"),
                          **{c: row.get(c, np.nan) for c in value_cols}})
    result = pd.DataFrame(out_rows)
    result.attrs["anomalous_player_ids_multiple_rows_no_total"] = anomalies
    return result


def _season_totals_per_canonical_id(per_raw_id: pd.DataFrame, canon_result, value_cols: List[str]) -> pd.DataFrame:
    """Map every raw id to its canonical id and SUM across raw ids sharing
    one canonical id -- see module docstring, point 2.
    """
    df = per_raw_id.copy()
    df["canonical_player_id"] = df["player_id"].apply(canon_result.canonicalize)
    grouped = df.groupby("canonical_player_id")[value_cols].sum(min_count=1).reset_index()
    # keep a readable name + which raw ids contributed, for the validation report
    raw_ids_by_canonical = df.groupby("canonical_player_id")["player_id"].apply(list).reset_index(name="source_player_ids")
    grouped = grouped.merge(raw_ids_by_canonical, on="canonical_player_id")
    return grouped


def build_season_totals(agg: pd.DataFrame, canon_result) -> Dict[str, pd.DataFrame]:
    """Returns {"overall": df, "rim": df, "short_midrange_paint": df,
    "long_midrange": df, "three": df}, each indexed by canonical_player_id
    with season-total attempts/mades (overall, or for that zone family),
    fully alias-aware and traded-player-aware.
    """
    overall_cols = ["attempts", "mades"]
    overall_raw = _season_totals_per_raw_id(agg, overall_cols)
    overall = _season_totals_per_canonical_id(overall_raw, canon_result, overall_cols)
    overall = overall.rename(columns={"attempts": "season_attempts", "mades": "season_makes"})

    out = {"overall": overall}
    out["_anomalies"] = overall_raw.attrs.get("anomalous_player_ids_multiple_rows_no_total", [])

    for fam, (a_col, m_col) in ZONE_FAMILY_AGG_COLS.items():
        raw = _season_totals_per_raw_id(agg, [a_col, m_col])
        can = _season_totals_per_canonical_id(raw, canon_result, [a_col, m_col])
        can = can.rename(columns={a_col: "season_attempts", m_col: "season_makes"})
        out[fam] = can
    return out


def current_game_totals(shots_df: pd.DataFrame, by_zone_family: bool = False) -> pd.DataFrame:
    """Per (gameId, canonical_player_id) FIBA-convention makes/attempts
    from the ingest stage shot data -- the quantity to SUBTRACT from the season
    total. `by_zone_family=True` additionally groups by the same zone
    family used in `build_season_totals`, for the context-specific prior.
    """
    d = shots_df[shots_df["is_fiba_fga"]].copy()
    group_cols = ["gameId", "canonical_player_id"]
    if by_zone_family:
        d["zone_family"] = d["region"].map(ZONE_FAMILY_MAP)
        d = d.dropna(subset=["zone_family"])
        group_cols = group_cols + ["zone_family"]
    out = d.groupby(group_cols).agg(
        current_game_attempts=("outcome", "size"),
        current_game_makes=("outcome", "sum"),
    ).reset_index()
    return out


def leave_this_game_out_overall_ability(shots_df: pd.DataFrame, season_totals: Dict[str, pd.DataFrame]
                                         ) -> pd.DataFrame:
    """The primary ability measure: one row per
    (gameId, canonical_player_id) with the full leave-this-game-out
    arithmetic and every intermediate count preserved.
    """
    cg = current_game_totals(shots_df, by_zone_family=False)
    player_games = shots_df[["gameId", "canonical_player_id"]].drop_duplicates()
    out = player_games.merge(cg, on=["gameId", "canonical_player_id"], how="left")
    out["current_game_attempts"] = out["current_game_attempts"].fillna(0).astype(int)
    out["current_game_makes"] = out["current_game_makes"].fillna(0).astype(int)

    overall = season_totals["overall"][["canonical_player_id", "season_attempts", "season_makes"]]
    out = out.merge(overall, on="canonical_player_id", how="left")

    out["player_season_attempts"] = out["season_attempts"]
    out["player_season_makes"] = out["season_makes"]
    out["player_current_game_attempts"] = out["current_game_attempts"]
    out["player_current_game_makes"] = out["current_game_makes"]
    out["player_prior_attempts"] = out["season_attempts"] - out["current_game_attempts"]
    out["player_prior_makes"] = out["season_makes"] - out["current_game_makes"]

    out["ability_has_season_row"] = out["season_attempts"].notna()
    out["player_prior_fg_pct"] = np.where(
        out["player_prior_attempts"] > 0, out["player_prior_makes"] / out["player_prior_attempts"], np.nan
    )
    out["player_ability_source"] = np.where(
        ~out["ability_has_season_row"], "no_season_aggregate_row",
        np.where(out["player_prior_attempts"] <= 0, "season_equals_current_game", "leave_this_game_out")
    )
    return out[[
        "gameId", "canonical_player_id", "player_season_attempts", "player_season_makes",
        "player_current_game_attempts", "player_current_game_makes",
        "player_prior_attempts", "player_prior_makes", "player_prior_fg_pct",
        "player_ability_source", "ability_has_season_row",
    ]]


def leave_this_game_out_zone_ability(shots_df: pd.DataFrame, season_totals: Dict[str, pd.DataFrame],
                                      overall_ability: pd.DataFrame,
                                      min_attempts: int = MIN_PRIOR_ATTEMPTS_FOR_ZONE_ABILITY) -> pd.DataFrame:
    """Context-specific ability: player x zone-family prior
    FG%, with the documented fallback hierarchy:
      1. player x zone family, if player_prior_attempts_zone >= min_attempts
      2. player overall (leave-this-game-out), otherwise
      3. league-wide pooled rate for that zone family, if the player has no
         season aggregate row at all.
    One row per (gameId, canonical_player_id, zone_family) that actually
    occurs in the shot data (a shot's own zone family only -- this is not
    precomputed for zones a player never shot from in this game).
    """
    cg = current_game_totals(shots_df, by_zone_family=True)
    d = shots_df.copy()
    d["zone_family"] = d["region"].map(ZONE_FAMILY_MAP)
    player_game_zone = d.dropna(subset=["zone_family"])[["gameId", "canonical_player_id", "zone_family"]].drop_duplicates()

    out = player_game_zone.merge(cg, on=["gameId", "canonical_player_id", "zone_family"], how="left")
    out["current_game_attempts"] = out["current_game_attempts"].fillna(0).astype(int)
    out["current_game_makes"] = out["current_game_makes"].fillna(0).astype(int)

    # league-wide pooled rate per zone family (season-wide, all players; a
    # single game's contribution to a league-wide pool is negligible, so no
    # leave-this-game-out subtraction is applied here -- documented
    # simplification, not an oversight).
    league_pool = {}
    for fam in ZONE_FAMILIES:
        tbl = season_totals[fam]
        league_pool[fam] = tbl["season_makes"].sum() / tbl["season_attempts"].sum()

    rows = []
    for _, r in out.iterrows():
        fam = r["zone_family"]
        fam_tbl = season_totals[fam].set_index("canonical_player_id")
        if r["canonical_player_id"] in fam_tbl.index:
            season_a = fam_tbl.loc[r["canonical_player_id"], "season_attempts"]
            season_m = fam_tbl.loc[r["canonical_player_id"], "season_makes"]
        else:
            season_a, season_m = np.nan, np.nan
        prior_a = season_a - r["current_game_attempts"] if pd.notna(season_a) else np.nan
        prior_m = season_m - r["current_game_makes"] if pd.notna(season_m) else np.nan

        if pd.notna(prior_a) and prior_a >= min_attempts:
            fg = prior_m / prior_a
            source = "player_zone"
        else:
            ov = overall_ability[(overall_ability["gameId"] == r["gameId"]) &
                                  (overall_ability["canonical_player_id"] == r["canonical_player_id"])]
            if len(ov) and pd.notna(ov.iloc[0]["player_prior_fg_pct"]):
                fg = ov.iloc[0]["player_prior_fg_pct"]
                source = "player_overall_fallback"
            else:
                fg = league_pool[fam]
                source = "league_zone_pooled_fallback"

        rows.append({
            "gameId": r["gameId"], "canonical_player_id": r["canonical_player_id"], "zone_family": fam,
            "zone_prior_attempts": prior_a, "zone_prior_makes": prior_m,
            "zone_ability_fg_pct": fg, "zone_ability_source": source,
        })
    return pd.DataFrame(rows)


def validate_ability(overall_ability: pd.DataFrame, shots_df: pd.DataFrame, season_totals: Dict) -> Dict:
    """Validation checks."""
    n_players_game = len(overall_ability)
    report = {
        "n_player_games": n_players_game,
        "n_with_season_row": int(overall_ability["ability_has_season_row"].sum()),
        "n_without_season_row": int((~overall_ability["ability_has_season_row"]).sum()),
        "pct_with_valid_prior": round(100 * overall_ability["player_prior_fg_pct"].notna().mean(), 1),
        "n_negative_prior_attempts": int((overall_ability["player_prior_attempts"] < 0).sum()),
        "n_prior_makes_exceeds_attempts": int(
            (overall_ability["player_prior_makes"] > overall_ability["player_prior_attempts"]).sum()
        ),
        "n_season_equals_current_game": int((overall_ability["player_ability_source"] == "season_equals_current_game").sum()),
        "ability_source_counts": overall_ability["player_ability_source"].value_counts().to_dict(),
        "prior_attempts_distribution": overall_ability["player_prior_attempts"].describe().to_dict(),
        "prior_fg_pct_distribution": overall_ability["player_prior_fg_pct"].describe().to_dict(),
        "n_very_low_volume_priors_lt_20_attempts": int(
            (overall_ability["player_prior_attempts"].between(0, 19, inclusive="both")).sum()
        ),
        "anomalous_traded_players_no_total_row": season_totals.get("_anomalies", []),
    }
    # reconciliation invariant: season_attempts must be >= current_game_attempts
    # for every player with a season row (the 10 games are a strict subset of
    # the season the aggregate covers -- PRIMER.md)
    has_row = overall_ability["ability_has_season_row"]
    violation = has_row & (overall_ability["player_season_attempts"] < overall_ability["player_current_game_attempts"])
    report["n_season_less_than_current_game_VIOLATION"] = int(violation.sum())
    report["violation_examples"] = overall_ability.loc[violation].head(10).to_dict("records")

    # shots coverage (not just player-games)
    shots_with_prior = shots_df.merge(
        overall_ability[["gameId", "canonical_player_id", "player_prior_fg_pct"]],
        on=["gameId", "canonical_player_id"], how="left"
    )
    report["pct_shots_with_valid_ability_prior"] = round(
        100 * shots_with_prior["player_prior_fg_pct"].notna().mean(), 1
    )
    return report

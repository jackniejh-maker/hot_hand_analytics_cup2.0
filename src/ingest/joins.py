"""
Ingest stage join map.

Builds one row per shot (grain preserved throughout -- every join in this
module is validated to not change len(shots)) with:
  * direct shot fields (raw-namespaced copy preserved separately)
  * touches (via touchId)
  * passes (via the *actual* mechanism verified against the data --
    see the docstring on `_join_passes` for why this differs from a
    literal `shots.touchId == passes.touchId` join)
  * preceding-action summary (via ingest.actions, keyed on touchId)
  * matchups (via chanceId + temporal containment on offPlayerId==shooterId)
  * chances / possessions / chance_players (via chanceId / possessionId /
    chanceId+playerId)
  * fouls / free_throws (via foulId, to build the dual FGA-convention flags)
  * game_data (roster/team lookups)

Every join step returns a DataFrame with the SAME NUMBER OF ROWS as the
input shots table. If a join step would produce more or fewer rows, that
is a bug and is asserted against explicitly rather than silently accepted.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import actions as actions_mod

# ---------------------------------------------------------------------------
# Direct shot fields
# ---------------------------------------------------------------------------

SHOT_FIELDS = [
    "id", "gameId", "season", "period", "chanceId", "possessionId", "touchId",
    "startFrame", "startWallClock", "startGameClock",
    "endFrame", "endWallClock", "endGameClock",
    "location", "region", "shotClock", "shooterId", "offTeamId", "defTeamId",
    "three", "outcome", "fouled", "foulId", "assisted", "assistOpp", "passerId",
    "blocked", "blockerId", "distance", "dribblesBefore", "shotType",
    "complexShotType", "catchAndShoot", "createdFromPaint", "contested",
    "contestLevel", "releaseTime", "shotQuality", "closestDefDist", "closestDefId",
]


def build_shots_base(shots_raw: List[dict], game_id: int) -> pd.DataFrame:
    """Direct shot fields, plus a preserved raw copy of the full source
    record (namespaced with raw_ prefix) so nothing is lost even for
    fields not in SHOT_FIELDS.
    """
    rows = []
    for s in shots_raw:
        row = {f: s.get(f) for f in SHOT_FIELDS}
        row["gameId"] = game_id  # trust the loop's game_id, not the record, as the authoritative key
        for k, v in s.items():
            row[f"raw_{k}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    df = df.rename(columns={"id": "shotId"})
    df["shot_uid"] = df["gameId"].astype(str) + "__" + df["shotId"].astype(str)
    return df


# ---------------------------------------------------------------------------
# touches
# ---------------------------------------------------------------------------

TOUCH_FIELDS = ["defenderId", "closestDefLoc", "endClosestDefLoc", "numDribbles",
                "touchTime", "regionsIn", "direct", "startFrame", "endFrame",
                "location", "endLoc", "ledToShot", "outcomes"]


def join_touches(shots_df: pd.DataFrame, touches_raw: List[dict]) -> pd.DataFrame:
    touches_by_id = {t["id"]: t for t in touches_raw}
    n_before = len(shots_df)

    touch_missing = shots_df["touchId"].isna()
    for f in TOUCH_FIELDS:
        colname = f"touch_{f}"
        shots_df[colname] = shots_df["touchId"].map(
            lambda tid: touches_by_id.get(tid, {}).get(f) if pd.notna(tid) else None
        )
    shots_df["touch_missing"] = touch_missing

    assert len(shots_df) == n_before, "join_touches changed row count -- touches join must be 1:1 on touchId"
    return shots_df


# ---------------------------------------------------------------------------
# passes
# ---------------------------------------------------------------------------
#
# IMPORTANT DEVIATION FROM THE PLAN'S LITERAL WORDING, discovered during
# inspection (see VALIDATION_REPORT.md, "passes join" section) and
# documented here rather than silently applied:
#
# `passes.touchId` is the touch of the PASSER (the touch whose `outcomes`
# includes "PASS"), NOT the touch of the receiver. Empirically, 428/433
# passes in game 191313 have touches[pass.touchId].playerId == pass.passerId.
# A literal `shots.touchId == passes.touchId` join therefore matches ZERO
# shots (verified: 0/135 shots with a touchId matched a passes row this way),
# because a shot's touchId belongs to the SHOOTER, not the passer.
#
# The join that actually recovers "was this shot's touch created by
# receiving a pass, and from whom" is:
#   passes.receiverId   == shots.shooterId
#   passes.chanceId     == shots.chanceId
#   passes.passerId     == shots.passerId          (shots already carries this)
#   passes.endFrame     == touches[shots.touchId].startFrame   (exact, verified: gap is always 0)
#
# On game 191313 this exact-frame version resolves 120/123 shots with a
# non-null passerId to exactly one pass row, with zero ambiguous
# (multiply-matched) cases. The 3 residual misses are documented in the
# validation report (one shot has no touchId at all -- a tip-in; two others
# have a non-null shots.passerId but no candidate pass row could be located
# even outside the shot's own chanceId/possessionId boundary -- reported,
# not resolved).

PASS_FIELDS_TO_ATTACH = ["id", "passerLoc", "receiverLoc", "distance", "assistOpp",
                          "complete", "backcourt", "passerRegion", "receiverRegion"]


def join_passes(shots_df: pd.DataFrame, passes_raw: List[dict], touches_raw: List[dict]) -> pd.DataFrame:
    n_before = len(shots_df)
    touches_by_id = {t["id"]: t for t in touches_raw}

    passes_by_key: Dict[Tuple, List[dict]] = {}
    for p in passes_raw:
        if p.get("receiverId") is None:
            continue
        key = (p["chanceId"], p["receiverId"], p["passerId"])
        passes_by_key.setdefault(key, []).append(p)

    join_status = []
    matched_records = []
    for _, row in shots_df.iterrows():
        if pd.isna(row.get("passerId")):
            join_status.append("no_passer")
            matched_records.append(None)
            continue
        if pd.isna(row.get("touchId")):
            join_status.append("no_touch")
            matched_records.append(None)
            continue
        touch = touches_by_id.get(row["touchId"])
        if touch is None:
            join_status.append("no_touch")
            matched_records.append(None)
            continue
        key = (row["chanceId"], row["shooterId"], row["passerId"])
        cands = passes_by_key.get(key, [])
        exact = [p for p in cands if p["endFrame"] == touch["startFrame"]]
        if len(exact) == 1:
            join_status.append("matched")
            matched_records.append(exact[0])
        elif len(exact) == 0:
            join_status.append("unmatched")
            matched_records.append(None)
        else:
            join_status.append("ambiguous")
            matched_records.append(None)  # never silently resolve ambiguous matches

    shots_df = shots_df.reset_index(drop=True)
    shots_df["pass_join_status"] = join_status
    for f in PASS_FIELDS_TO_ATTACH:
        colname = f"pass_{f}"
        shots_df[colname] = [r.get(f) if r else None for r in matched_records]

    assert len(shots_df) == n_before, "join_passes changed row count"
    return shots_df


# ---------------------------------------------------------------------------
# preceding actions (picks/handoffs/off_ball_screens/drives/isolations/posts/closeouts)
# ---------------------------------------------------------------------------

def join_actions(shots_df: pd.DataFrame, touch_action_summary: pd.DataFrame) -> pd.DataFrame:
    n_before = len(shots_df)
    merged = shots_df.merge(touch_action_summary, how="left", on="touchId", validate="many_to_one")
    merged["n_actions_in_touch"] = merged["n_actions_in_touch"].fillna(0).astype(int)
    merged["action_types_in_touch"] = merged["action_types_in_touch"].fillna("")
    assert len(merged) == n_before, "join_actions changed row count -- touch_action_summary must be unique per touchId"
    return merged


# ---------------------------------------------------------------------------
# matchups (temporal containment)
# ---------------------------------------------------------------------------

def join_matchups(shots_df: pd.DataFrame, matchups_raw: List[dict]) -> pd.DataFrame:
    """For each shot, find the matchups row(s) with the same chanceId,
    offPlayerId == shooterId, and startFrame <= shot.startFrame < endFrame.

    Per the plan: report match rate, do NOT silently resolve ambiguity.
    matchupDefId is populated ONLY when exactly one candidate matches;
    matchup_join_status records matched / unmatched / multiple so the rate
    of each is auditable downstream.
    """
    n_before = len(shots_df)
    mu_by_chance: Dict[str, List[dict]] = {}
    for m in matchups_raw:
        mu_by_chance.setdefault(m["chanceId"], []).append(m)

    def_ids, statuses, n_candidates = [], [], []
    for _, row in shots_df.iterrows():
        cands = mu_by_chance.get(row["chanceId"], [])
        matches = [m for m in cands
                   if m["offPlayerId"] == row["shooterId"]
                   and m["startFrame"] <= row["startFrame"] < m["endFrame"]]
        if len(matches) == 1:
            def_ids.append(matches[0]["defPlayerId"])
            statuses.append("matched")
        elif len(matches) == 0:
            def_ids.append(None)
            statuses.append("unmatched")
        else:
            def_ids.append(None)
            statuses.append("multiple")
        n_candidates.append(len(matches))

    shots_df = shots_df.reset_index(drop=True)
    shots_df["matchupDefId"] = def_ids
    shots_df["matchup_join_status"] = statuses
    shots_df["matchup_n_candidates"] = n_candidates

    assert len(shots_df) == n_before, "join_matchups changed row count"
    return shots_df


# ---------------------------------------------------------------------------
# chances / possessions / chance_players
# ---------------------------------------------------------------------------

CHANCE_FIELDS = ["offPlayerIds", "defPlayerIds", "startType", "outcome", "transition",
                  "ballInPaint", "startShotClock", "qualityIndex", "usable",
                  "homeStartScore", "awayStartScore", "startGameClock", "endGameClock"]


def join_chances(shots_df: pd.DataFrame, chances_raw: List[dict]) -> pd.DataFrame:
    n_before = len(shots_df)
    chances_by_id = {c["id"]: c for c in chances_raw}
    for f in CHANCE_FIELDS:
        colname = "chance_outcome" if f == "outcome" else f"chance_{f}"
        shots_df[colname] = shots_df["chanceId"].map(lambda cid: chances_by_id.get(cid, {}).get(f))
    # list-typed columns -> also provide a flat, CSV-safe string form
    for f in ("offPlayerIds", "defPlayerIds"):
        shots_df[f"chance_{f}_str"] = shots_df[f"chance_{f}"].apply(
            lambda v: ";".join(str(x) for x in v) if isinstance(v, list) else None
        )
    assert len(shots_df) == n_before, "join_chances changed row count"
    return shots_df


def join_possessions(shots_df: pd.DataFrame, possessions_raw: List[dict]) -> pd.DataFrame:
    n_before = len(shots_df)
    poss_by_id = {p["id"]: p for p in possessions_raw}
    for f in ("homeStartScore", "awayStartScore"):
        shots_df[f"possession_{f}"] = shots_df["possessionId"].map(
            lambda pid: poss_by_id.get(pid, {}).get(f)
        )
    assert len(shots_df) == n_before, "join_possessions changed row count"
    return shots_df


def join_chance_players(shots_df: pd.DataFrame, chance_players_raw: List[dict]) -> pd.DataFrame:
    """minutesPlayedBefore for the shooter, keyed on (chanceId, playerId).
    Verified 1:1 on game 191313 (141/141 shots matched exactly one row);
    we still assert on it here so a future game that violates this gets
    caught rather than silently producing a many-to-many blowup.
    """
    n_before = len(shots_df)
    cp_by_key: Dict[Tuple, List[dict]] = {}
    for r in chance_players_raw:
        cp_by_key.setdefault((r["chanceId"], r["playerId"]), []).append(r)

    minutes, match_status = [], []
    for _, row in shots_df.iterrows():
        cands = cp_by_key.get((row["chanceId"], row["shooterId"]), [])
        if len(cands) == 1:
            minutes.append(cands[0].get("minutesPlayedBefore"))
            match_status.append("matched")
        elif len(cands) == 0:
            minutes.append(None)
            match_status.append("unmatched")
        else:
            minutes.append(None)
            match_status.append("multiple")

    shots_df = shots_df.reset_index(drop=True)
    shots_df["shooter_minutesPlayedBefore"] = minutes
    shots_df["chance_players_join_status"] = match_status
    assert len(shots_df) == n_before, "join_chance_players changed row count"
    return shots_df


# ---------------------------------------------------------------------------
# fouls / free_throws -> dual FGA-attempt convention
# ---------------------------------------------------------------------------

def join_fouls_and_convention(shots_df: pd.DataFrame, fouls_raw: List[dict],
                               free_throws_raw: List[dict]) -> pd.DataFrame:
    """Attach foul context for fouled shots and build the two explicit,
    documented attempt-counting fields the plan requires (,
    fouls/free_throws; and KNOWN_ISSUES.md "Shot attempts convention"):

      * is_raw_fga            -- True for every row (every shots.md event
                                  is a raw field-goal event by definition;
                                  kept for symmetry/clarity in downstream code)
      * is_fiba_fga           -- False when fouled==True and outcome==False
                                  (a missed-and-fouled attempt is scored as a
                                  free-throw trip, not an FGA, under FIBA /
                                  official ACB box-score convention).
                                  True otherwise.

    Neither field is dropped/filtered here -- ingest stage keeps every raw shot
    row and lets downstream analysis pick a convention explicitly.
    """
    n_before = len(shots_df)
    fouls_by_id = {f["id"]: f for f in fouls_raw}
    ft_by_shot_id: Dict[str, List[dict]] = {}
    for ft in free_throws_raw:
        if ft.get("shotId"):
            ft_by_shot_id.setdefault(ft["shotId"], []).append(ft)

    foul_type, is_bonus = [], []
    ft_attempts, ft_makes = [], []
    for _, row in shots_df.iterrows():
        foul = fouls_by_id.get(row.get("foulId")) if row.get("foulId") else None
        foul_type.append(foul.get("foulType") if foul else None)
        is_bonus.append(foul.get("isBonus") if foul else None)
        fts = ft_by_shot_id.get(row["shotId"], [])
        ft_attempts.append(len(fts))
        ft_makes.append(sum(1 for f in fts if f.get("outcome")))

    shots_df = shots_df.reset_index(drop=True)
    shots_df["foul_foulType"] = foul_type
    shots_df["foul_isBonus"] = is_bonus
    shots_df["linked_ft_attempts"] = ft_attempts
    shots_df["linked_ft_makes"] = ft_makes

    shots_df["is_raw_fga"] = True
    shots_df["is_fiba_fga"] = ~(shots_df["fouled"].astype(bool) & (~shots_df["outcome"].astype(bool)))

    assert len(shots_df) == n_before, "join_fouls_and_convention changed row count"
    return shots_df


# ---------------------------------------------------------------------------
# game_data (roster / team lookups)
# ---------------------------------------------------------------------------

def join_game_data(shots_df: pd.DataFrame, player_table: pd.DataFrame) -> pd.DataFrame:
    """Attach shooter name/team and opponent team, from the flattened
    game_data roster (see loading.game_data_to_player_table).

    Player position is explicitly NOT attached anywhere in this pipeline:
    game_data.md states position is not published, and the plan requires
    we not fabricate it.
    """
    n_before = len(shots_df)
    p = player_table.set_index("playerId")[["firstName", "lastName", "teamId", "teamName"]]
    p = p.rename(columns={"teamId": "shooter_rosterTeamId", "teamName": "shooter_teamName",
                           "firstName": "shooter_firstName", "lastName": "shooter_lastName"})
    shots_df = shots_df.merge(p, how="left", left_on="shooterId", right_index=True, validate="many_to_one")

    # opponent team name, via offTeamId/defTeamId already on the shot and the
    # team ids present in player_table (teamId column repeats per player, so
    # dedupe first)
    team_names = player_table[["teamId", "teamName"]].drop_duplicates().set_index("teamId")["teamName"]
    shots_df["defTeamName"] = shots_df["defTeamId"].map(team_names)
    shots_df["offTeamName"] = shots_df["offTeamId"].map(team_names)

    assert len(shots_df) == n_before, "join_game_data changed row count"
    return shots_df


# ---------------------------------------------------------------------------
# orchestration for a single game
# ---------------------------------------------------------------------------

def build_game_shot_table(dynamic_events: Dict[str, list], game_data: Optional[dict], game_id: int) -> pd.DataFrame:
    """Run the full ingest stage join map for one game and return the one-row-
    per-shot table (still with RAW, not-yet-canonicalized player ids --
    canonicalization is applied once, across all games, in pipeline.py).
    """
    shots_df = build_shots_base(dynamic_events["shots"], game_id)
    n_shots = len(shots_df)

    shots_df = join_touches(shots_df, dynamic_events["touches"])
    shots_df = join_passes(shots_df, dynamic_events["passes"], dynamic_events["touches"])

    touch_actions_long = actions_mod.build_touch_actions_long(dynamic_events, game_id)
    touch_action_summary = actions_mod.summarize_actions_per_touch(touch_actions_long)
    shots_df = join_actions(shots_df, touch_action_summary)

    shots_df = join_matchups(shots_df, dynamic_events["matchups"])
    shots_df = join_chances(shots_df, dynamic_events["chances"])
    shots_df = join_possessions(shots_df, dynamic_events["possessions"])
    shots_df = join_chance_players(shots_df, dynamic_events["chance_players"])
    shots_df = join_fouls_and_convention(shots_df, dynamic_events["fouls"], dynamic_events["free_throws"])

    if game_data is not None:
        from .loading import game_data_to_player_table
        player_table = game_data_to_player_table(game_data)
        shots_df = join_game_data(shots_df, player_table)
    else:
        shots_df["shooter_teamName"] = None
        shots_df["defTeamName"] = None
        shots_df["offTeamName"] = None

    assert len(shots_df) == n_shots, (
        f"Ingest stage join map changed the shot row count for game {game_id}: "
        f"started with {n_shots}, ended with {len(shots_df)}"
    )
    return shots_df, touch_actions_long

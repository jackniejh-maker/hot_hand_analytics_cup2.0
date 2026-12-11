"""
Raw-data loading for the ingest stage.

Loads the per-game {gameId}_dynamic_events.json / {gameId}_game_data.json
files and the reference CSVs, with minimal, well-documented normalization.
No join logic lives here -- this module only gets raw records into memory
as plain dict/list structures (mirroring the source JSON exactly) or as
pandas DataFrames for the flat reference tables.
"""
from __future__ import annotations

import json
import csv
from typing import Dict, List, Any, Optional

import pandas as pd

from . import opendata

# The 20 Dynamic Events keys, per README.md. We assert on this to catch
# a schema change early rather than silently proceeding with a partial file.
EXPECTED_DYNAMIC_EVENTS_KEYS = {
    "possessions", "chances", "chance_players", "matchups", "shots",
    "free_throws", "rebounds", "turnovers", "fouls", "timeouts", "passes",
    "touches", "dribbles", "picks", "handoffs", "off_ball_screens",
    "drives", "isolations", "posts", "closeouts",
}

ACTION_TABLES = [
    "picks", "handoffs", "off_ball_screens", "drives", "isolations", "posts", "closeouts",
]


def load_dynamic_events(path: str) -> Dict[str, List[dict]]:
    """Load one game's {gameId}_dynamic_events.json.

    Raises ValueError if the top-level keys don't match the documented
    20-key schema (README.md) -- this is exactly the kind of silent
    schema drift the research plan asks us to catch rather than paper over.
    """
    data = opendata.read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object at the top level, got {type(data)}")
    found_keys = set(data.keys())
    if found_keys != EXPECTED_DYNAMIC_EVENTS_KEYS:
        missing = EXPECTED_DYNAMIC_EVENTS_KEYS - found_keys
        extra = found_keys - EXPECTED_DYNAMIC_EVENTS_KEYS
        raise ValueError(
            f"{path}: dynamic_events top-level keys do not match the documented schema.\n"
            f"  missing keys: {sorted(missing)}\n"
            f"  unexpected keys: {sorted(extra)}"
        )
    return data


def load_game_data(path: Optional[str]) -> Optional[dict]:
    """Load one game's {gameId}_game_data.json. Returns None if path is None
    (i.e. the file was not found) -- callers must handle this explicitly
    rather than assuming roster/team info is always available.
    """
    if path is None:
        return None
    return opendata.read_json(path)


def game_data_to_player_table(game_data: dict) -> pd.DataFrame:
    """Flatten game_data's home/away player rosters into one small table:
    playerId, firstName, lastName, jersey, teamId, teamName, isHome.
    """
    rows = []
    for side, is_home in (("homeTeam", True), ("awayTeam", False)):
        team = game_data[side]
        for p in team["players"]:
            rows.append({
                "playerId": p["playerId"],
                "firstName": p["firstName"],
                "lastName": p["lastName"],
                "jersey": p["jersey"],
                "teamId": team["teamId"],
                "teamName": team["teamName"],
                "isHome": is_home,
            })
    return pd.DataFrame(rows)


def load_player_id_aliases(path: Optional[str]) -> pd.DataFrame:
    """Load player_id_aliases.csv. Returns an empty (but correctly-columned)
    DataFrame if the file is not available, so downstream canonicalization
    degrades to an identity mapping rather than crashing.
    """
    cols = ["player_id", "player_name", "canonical_player_id", "canonical_player_name", "acb_player_id"]
    if path is None:
        return pd.DataFrame(columns=cols)
    df = opendata.read_csv(path)
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: player_id_aliases.csv is missing expected columns: {missing}")
    for c in ("player_id", "canonical_player_id", "acb_player_id"):
        df[c] = df[c].astype("Int64")
    return df


def load_matches(path: Optional[str]) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    data = opendata.read_json(path)
    return pd.json_normalize(data)

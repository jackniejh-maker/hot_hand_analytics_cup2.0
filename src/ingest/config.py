"""
Path discovery for the ingest stage.

Source data is read through :mod:`ingest.opendata`: straight from
SkillCorner's GitHub repository by default, or from `Data/data/` when the files
are there. Per-game files are in `matches/`; season/reference files are in
`data/` and `data/aggregates/`. Callers can add another local directory with
`--raw-dir`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from . import opendata

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# A local folder, or a remote path served by ingest.opendata (see its docstring).
DATA_DIR = os.path.join(opendata.root(), "data")
MATCHES_DIR = os.path.join(DATA_DIR, "matches")

# Per-game files are in matches/<gameId>/; reference files are in data/.
CANDIDATE_RAW_DIRS = [MATCHES_DIR, DATA_DIR]

DYNAMIC_EVENTS_SUFFIX = "_dynamic_events.json"
GAME_DATA_SUFFIX = "_game_data.json"

REFERENCE_FILENAMES = {
    "player_id_aliases": "player_id_aliases.csv",
    "matches": "matches.json",
    "shots_aggregates": "acb_shotsaggregates_20252026.csv",
    "drives_aggregates": "acb_drivesaggregates_20252026.csv",
    "picks_aggregates": "acb_picksaggregates_20252026.csv",
}


def find_file(dirs: Sequence[str], filename: str, explicit: Optional[str] = None) -> str:
    if explicit:
        if not opendata.isfile(explicit):
            raise FileNotFoundError(explicit)
        return explicit
    for directory in dirs:
        path = os.path.join(directory, filename)
        if opendata.isfile(path):
            return path
    raise FileNotFoundError(f"Could not find {filename} in {list(dirs)}")


@dataclass
class DiscoveredPaths:
    raw_dirs_searched: List[str]
    games: Dict[int, Dict[str, str]] = field(default_factory=dict)  # gameId -> {"dynamic_events": path, "game_data": path or None}
    reference_files: Dict[str, Optional[str]] = field(default_factory=dict)  # logical name -> path or None

    def summary(self) -> str:
        lines = [
            f"Searched raw-data directories (priority order): {self.raw_dirs_searched}",
            f"Games discovered with a dynamic_events file: {sorted(self.games.keys())}",
        ]
        for gid, paths in sorted(self.games.items()):
            has_gd = "yes" if paths.get("game_data") else "NO (missing game_data.json)"
            lines.append(f"  game {gid}: dynamic_events={paths['dynamic_events']} | game_data present: {has_gd}")
        lines.append("Reference files:")
        for name, path in self.reference_files.items():
            lines.append(f"  {name}: {path if path else 'NOT FOUND'}")
        return "\n".join(lines)


def discover_paths(extra_dirs: Optional[List[str]] = None) -> DiscoveredPaths:
    """Scan candidate directories and report what per-game and reference
    files are actually present. Does not raise if something is missing --
    callers decide how to handle gaps, and the validation report surfaces
    them explicitly.
    """
    search_dirs = list(CANDIDATE_RAW_DIRS)
    if extra_dirs:
        search_dirs = list(extra_dirs) + search_dirs

    games: Dict[int, Dict[str, str]] = {}
    # Earlier directories in priority order take precedence if a game appears
    # in more than one local source directory.
    for d in search_dirs:
        if not opendata.isdir(d):
            continue
        candidates = [p for p in opendata.walk_files(d) if p.endswith(DYNAMIC_EVENTS_SUFFIX)]
        for path in candidates:
            fname = os.path.basename(path.replace("\\", "/"))
            game_id_str = fname[: -len(DYNAMIC_EVENTS_SUFFIX)]
            try:
                game_id = int(game_id_str)
            except ValueError:
                continue
            if game_id in games:
                continue
            game_data_path = os.path.join(os.path.dirname(path), f"{game_id}{GAME_DATA_SUFFIX}")
            games[game_id] = {
                "dynamic_events": path,
                "game_data": game_data_path if opendata.isfile(game_data_path) else None,
            }

    reference_files: Dict[str, Optional[str]] = {}
    for logical_name, fname in REFERENCE_FILENAMES.items():
        found = None
        for d in search_dirs:
            if not opendata.isdir(d):
                continue
            matches = [p for p in opendata.walk_files(d) if os.path.basename(p.replace("\\", "/")) == fname]
            if matches:
                found = matches[0]
                break
        reference_files[logical_name] = found

    return DiscoveredPaths(raw_dirs_searched=search_dirs, games=games, reference_files=reference_files)

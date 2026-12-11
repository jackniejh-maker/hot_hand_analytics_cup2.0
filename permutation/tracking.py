"""Tracking-derived permutation stage panels (chance, touch, shot) and their inference.

Hotness is never stored in the panels. Each row records its player, game and
reference frame (``reference_frame``) and possession. At inference time
:func:`attach_shot_context` finds ``k``, the number of that player's shots
strictly before the reference frame, and whether the previous shot was in the
same possession. Exposures are then read from the single shared implementation
in :mod:`permutation.exposures`, for the observed order and for every permuted
order alike.
"""
from __future__ import annotations

import json
import os
import re
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from ingest import opendata
from ingest.config import DATA_DIR, MATCHES_DIR
from ingest.tracking_utils import iter_tracking_frames as _iter_tracking_frames

from .permutation import ModelSpec, Panel, ShotTable, run_permutation_inference

TRACKING_SUFFIX = "_tracking_data.jsonl.gz"
_FRAME_PREFIX = re.compile(r'^\{"frameIdx":\s*(\d+)')

BASE_COVARIATES = ("player_prior_fg_pct", "shooter_minutesPlayedBefore")
STRUCTURE_COVARIATES = BASE_COVARIATES + ("follow_up_same_possession",)
SHOT_FACTORS = ("gameId", "period", "quarter_third")
ROW_FACTORS = ("gameId", "period", "quarter_third", "chance_startType")
TRACKING_SPEC = "tracking_baseline_fixed_effects"
SHOT_CONTEXT_SPEC = "tracking_shot_context_conditional"
SHOT_CONTEXT_CONTROLS = ("distance", "shotClock")

# family per outcome, by panel
CHANCE_OUTCOMES = {
    "offense_touch": "binomial",
    "touch_count": "poisson",
    "complete_passes_received": "poisson",
    "tracking_defender_distance_mean": "gaussian",
    "tight_coverage_frame_rate": "gaussian",
}
# Chance length sets how many frames are averaged, so it is a nuisance control
# for the spatial outcomes. For touch counts and passes it is a consequence of
# the outcome and is deliberately not adjusted for.
CHANCE_SPATIAL_OUTCOMES = {"tracking_defender_distance_mean", "tight_coverage_frame_rate"}
TOUCH_OUTCOMES = {
    "led_to_shot": "binomial",
    "num_dribbles": "poisson",
    "touch_seconds": "gaussian",
    "tracking_defender_distance_start": "gaussian",
}
SHOT_OUTCOMES = {
    "made": "binomial",
    "tracking_defender_distance_start": "gaussian",
}


def discover_tracking_files(explicit_dir: Optional[str] = None) -> Dict[int, str]:
    candidates = []
    if explicit_dir:
        candidates.append(explicit_dir)
    candidates.append(MATCHES_DIR)
    found: Dict[int, str] = {}
    for root in candidates:
        if not root or not opendata.isdir(root):
            continue
        for path in opendata.walk_files(root):
            filename = os.path.basename(path.replace("\\", "/"))
            if filename.endswith(TRACKING_SUFFIX):
                try:
                    game_id = int(filename[:-len(TRACKING_SUFFIX)])
                except ValueError:
                    continue
                if opendata.getsize(path) > 1000000 and game_id not in found:
                    found[game_id] = path
    return found


def _find_dynamic_events_path(game_id: int, tracking_path: str, events_dir: str) -> str:
    filename = f"{game_id}_dynamic_events.json"
    candidates = [
        os.path.join(os.path.dirname(tracking_path), filename),
        os.path.join(events_dir, str(game_id), filename),
        os.path.join(events_dir, filename),
    ]
    for path in candidates:
        if opendata.isfile(path):
            return path
    raise FileNotFoundError(
        f"Dynamic events file for game {game_id} not found beside its tracking "
        f"payload or under events directory {events_dir!r}."
    )


def iter_tracking_frames(path: str) -> Iterator[dict]:
    yield from _iter_tracking_frames(path)


def _frame_player(frame: dict, player_id: int) -> Optional[dict]:
    pid = int(player_id)
    for side in ("homePlayers", "awayPlayers"):
        for player in frame.get(side, []):
            if int(player.get("playerId", -1)) == pid:
                return player
    return None


def _nearest_defender_distance(frame: dict, player_id: int, defender_ids: Iterable[int]) -> Tuple[Optional[float], Optional[dict]]:
    player = _frame_player(frame, int(player_id))
    if not player:
        return None, None
    px, py = player["xyz"][:2]
    best_distance = None
    best_defender = None
    defender_set = {int(v) for v in defender_ids}
    for side in ("homePlayers", "awayPlayers"):
        for defender in frame.get(side, []):
            did = int(defender.get("playerId", -1))
            if did not in defender_set:
                continue
            dx, dy = defender["xyz"][:2]
            distance = float(np.hypot(px - dx, py - dy))
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_defender = defender
    return best_distance, best_defender


def _load_event_frames(path: str, needed_frames: set) -> Dict[int, dict]:
    """Parse only the frames in ``needed_frames`` (the index is read from the line prefix)."""
    frames: Dict[int, dict] = {}
    with opendata.open_gzip_text(path) as f:
        for line in f:
            match = _FRAME_PREFIX.match(line)
            if match is not None:
                if int(match.group(1)) not in needed_frames:
                    continue
                frame = json.loads(line)
            else:  # unexpected layout: fall back to full parsing
                if not line.strip():
                    continue
                frame = json.loads(line)
                if int(frame["frameIdx"]) not in needed_frames:
                    continue
            frames[int(frame["frameIdx"])] = frame
    return frames


def quarter_third(period, game_clock) -> str:
    """The hotness stage's fixed thirds of a regulation quarter; overtime is its own level."""
    if float(period) > 4:
        return "OT"
    clock = float(game_clock)
    return "opening" if clock > 400 else ("middle" if clock > 200 else "closing")

def attach_shot_context(panel: pd.DataFrame, shots: ShotTable) -> pd.DataFrame:
    """Add ``group``, ``k``, ability and the same-possession flag to chance/touch rows.

    ``k`` counts the player's shots with ``startFrame < reference_frame``, so a
    row can never see a shot at or after its own reference frame.
    ``follow_up_same_possession`` is 1 when the player's most recent earlier
    shot was in the row's possession (an offensive-rebound or putback chance).
    Both are properties of the observed timeline and stay fixed under
    permutation.
    """
    frame = shots.frame
    starts = frame["startFrame"].to_numpy(dtype=np.int64)
    possession = frame["possessionId"].astype(str).to_numpy()
    ability = pd.to_numeric(frame["player_prior_fg_pct"], errors="coerce").to_numpy(float)

    group = np.full(len(panel), -1, dtype=int)
    k = np.zeros(len(panel), dtype=int)
    follow_up = np.zeros(len(panel))
    prior_ability = np.full(len(panel), np.nan)
    games = panel["gameId"].to_numpy(int)
    players = panel["canonical_player_id"].to_numpy(int)
    reference = panel["reference_frame"].to_numpy(np.int64)
    rows_possession = panel["possessionId"].astype(str).to_numpy()
    for i in range(len(panel)):
        g = shots.group_index.get((games[i], players[i]))
        if g is None:
            continue
        ix = shots.groups[g]
        group[i] = g
        k[i] = int(np.searchsorted(starts[ix], reference[i], side="left"))
        if k[i] > 0:
            follow_up[i] = float(possession[ix[k[i] - 1]] == rows_possession[i])
        prior_ability[i] = ability[ix[0]]
    out = panel.copy()
    out["group"] = group
    out["k"] = k
    out["prior_shots"] = k
    out["follow_up_same_possession"] = follow_up
    out["player_prior_fg_pct"] = prior_ability
    return out


def build_tracking_panels(
    tracking_dir: Optional[str] = None,
    dynamic_events_dir: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """Build player-chance, touch and shot tracking panels.

    Rows carry a reference frame instead of hotness values, plus pre-outcome
    controls: the chance start type, quarter third and minutes played before.
    """
    tracking_files = discover_tracking_files(tracking_dir)
    if not tracking_files:
        raise FileNotFoundError("No tracking payloads found.")

    from ingest.loading import load_dynamic_events
    from ingest.canonicalize import build_canonicalization
    from ingest.loading import load_player_id_aliases

    events_dir = dynamic_events_dir or MATCHES_DIR
    aliases_path = next(
        (
            path for path in (
                os.path.join(events_dir, "player_id_aliases.csv"),
                os.path.join(os.path.dirname(events_dir), "player_id_aliases.csv"),
                os.path.join(DATA_DIR, "player_id_aliases.csv"),
            )
            if opendata.isfile(path)
        ),
        None,
    )
    canonical = build_canonicalization(load_player_id_aliases(aliases_path))

    chance_rows: List[Dict] = []
    touch_rows: List[Dict] = []
    shot_rows: List[Dict] = []
    coverage = []

    for game_id, tracking_path in sorted(tracking_files.items()):
        event_path = _find_dynamic_events_path(game_id, tracking_path, events_dir)
        events = load_dynamic_events(event_path)
        chance_by_id = {c["id"]: c for c in events["chances"]}
        touch_by_chance: Dict[str, list] = {}
        for touch in events["touches"]:
            touch_by_chance.setdefault(touch["chanceId"], []).append(touch)
        pass_by_chance: Dict[str, list] = {}
        for pas in events["passes"]:
            pass_by_chance.setdefault(pas["chanceId"], []).append(pas)
        chance_player_by_chance: Dict[str, Dict[int, dict]] = {}
        for cp in events["chance_players"]:
            chance_player_by_chance.setdefault(cp["chanceId"], {})[int(cp["playerId"])] = cp

        def minutes_before(chance_id, player_id):
            record = chance_player_by_chance.get(chance_id, {}).get(int(player_id), {})
            return float(record.get("minutesPlayedBefore", np.nan))

        needed = set()
        for chance in events["chances"]:
            lo = int(chance["startFrame"])
            hi = int(chance["endFrame"])
            needed.update(range(lo, hi + 1, 25))
            needed.add(lo)
            needed.add(hi)
        for touch in events["touches"]:
            needed.add(int(touch["startFrame"]))
            needed.add(int(touch["endFrame"]))
        for shot in events["shots"]:
            needed.add(int(shot["startFrame"]))
            needed.add(int(shot["endFrame"]))
        frames = _load_event_frames(tracking_path, needed)

        for chance in events["chances"]:
            cid = chance["id"]
            lo = int(chance["startFrame"])
            hi = int(chance["endFrame"])
            sampled_frames = [frames[f] for f in range(lo, hi + 1, 25) if f in frames]
            touches = touch_by_chance.get(cid, [])
            passes = pass_by_chance.get(cid, [])
            touch_players = np.array([int(t["playerId"]) for t in touches], dtype=int)
            for player_id in chance["offPlayerIds"]:
                count = int((touch_players == int(player_id)).sum())
                touch_seconds = float(sum(
                    t["touchTime"] for t in touches if int(t["playerId"]) == int(player_id)
                ))
                complete_passes = int(sum(
                    1 for p in passes
                    if p.get("complete") and int(p.get("receiverId") or -1) == int(player_id)
                ))
                defender_distances = []
                tight_frames = 0
                for frame in sampled_frames:
                    distance, _ = _nearest_defender_distance(
                        frame, int(player_id), chance["defPlayerIds"]
                    )
                    if distance is not None:
                        defender_distances.append(distance)
                        if distance <= 3.0:
                            tight_frames += 1
                valid_frames = len(defender_distances)
                start_distance = None
                if lo in frames:
                    start_distance, _ = _nearest_defender_distance(
                        frames[lo], int(player_id), chance["defPlayerIds"]
                    )
                canonical_id = int(canonical.canonicalize(int(player_id)))
                duration = (hi - lo) / 25.0
                chance_rows.append({
                    "gameId": game_id,
                    "chanceId": cid,
                    "possessionId": chance["possessionId"],
                    "period": chance["period"],
                    "chance_startFrame": lo,
                    "reference_frame": lo,
                    "chance_endFrame": hi,
                    "chance_duration_seconds": duration,
                    "log_chance_duration": float(np.log1p(duration)),
                    "chance_startShotClock": chance.get("startShotClock"),
                    "chance_transition": bool(chance.get("transition")),
                    "chance_qualityIndex": chance.get("qualityIndex"),
                    "chance_startType": chance.get("startType"),
                    "quarter_third": quarter_third(chance["period"], chance["startGameClock"]),
                    "playerId": int(player_id),
                    "canonical_player_id": canonical_id,
                    "offense_touch": int(count > 0),
                    "touch_count": count,
                    "touch_seconds": touch_seconds,
                    "complete_passes_received": complete_passes,
                    "tracking_defender_distance_start": start_distance,
                    "tracking_defender_distance_mean": (
                        float(np.mean(defender_distances)) if defender_distances else np.nan
                    ),
                    "tracking_defender_distance_min": (
                        float(np.min(defender_distances)) if defender_distances else np.nan
                    ),
                    "tight_coverage_frame_rate": (
                        tight_frames / valid_frames if valid_frames else np.nan
                    ),
                    "tracking_valid_frame_count": valid_frames,
                    "shooter_minutesPlayedBefore": minutes_before(cid, player_id),
                    "startMatchupId": chance_player_by_chance.get(cid, {}).get(
                        int(player_id), {}
                    ).get("startMatchupId"),
                })

        for touch in events["touches"]:
            start_frame = int(touch["startFrame"])
            frame = frames.get(start_frame)
            pid = int(touch["playerId"])
            chance = chance_by_id.get(touch["chanceId"])
            nearest = None
            if frame and chance:
                nearest, _ = _nearest_defender_distance(frame, pid, chance["defPlayerIds"])
            canonical_id = int(canonical.canonicalize(pid))
            touch_rows.append({
                "gameId": game_id,
                "touchId": touch["id"],
                "chanceId": touch["chanceId"],
                "possessionId": touch["possessionId"],
                "period": touch["period"],
                "touch_startFrame": start_frame,
                "reference_frame": start_frame,
                "chance_startType": chance.get("startType") if chance else None,
                "quarter_third": quarter_third(touch["period"], touch["startGameClock"]),
                "playerId": pid,
                "canonical_player_id": canonical_id,
                "touch_seconds": float(touch["touchTime"]),
                "num_dribbles": int(touch["numDribbles"]),
                "led_to_shot": float(bool(touch["ledToShot"])),
                "tracking_defender_distance_start": nearest,
                "tracking_frame_available": bool(frame),
                "shooter_minutesPlayedBefore": minutes_before(touch["chanceId"], pid),
            })

        for shot in events["shots"]:
            pid = int(shot["shooterId"])
            start_frame = int(shot["startFrame"])
            frame = frames.get(start_frame)
            chance = chance_by_id.get(shot["chanceId"])
            nearest = None
            if frame and chance:
                nearest, _ = _nearest_defender_distance(frame, pid, chance["defPlayerIds"])
            canonical_id = int(canonical.canonicalize(pid))
            shot_rows.append({
                "gameId": game_id,
                "shotId": shot["id"],
                "chanceId": shot["chanceId"],
                "period": shot["period"],
                "shot_startFrame": start_frame,
                "playerId": pid,
                "canonical_player_id": canonical_id,
                "outcome_raw": shot.get("outcome"),
                "made": int(bool(shot.get("outcome"))),
                "tracking_defender_distance_start": nearest,
                "tracking_frame_available": bool(frame),
            })

        coverage.append({
            "gameId": game_id,
            "tracking_file": tracking_path,
            "tracking_frames_indexed": len(frames),
            "chances": len(events["chances"]),
            "touches": len(events["touches"]),
            "shots": len(events["shots"]),
        })

    return {
        "chance_panel": pd.DataFrame(chance_rows),
        "touch_panel": pd.DataFrame(touch_rows),
        "shot_panel": pd.DataFrame(shot_rows),
        "coverage": pd.DataFrame(coverage),
    }


def _row_panel(
    name: str,
    frame: pd.DataFrame,
    shots: ShotTable,
    numeric: Iterable[str],
    factors: Iterable[str],
) -> Panel:
    d = frame.reset_index(drop=True)
    fixed = {c: pd.to_numeric(d[c], errors="coerce").to_numpy(float) for c in numeric if c in d}
    codes = {c: pd.factorize(d[c].astype(str))[0] for c in factors}
    return Panel(
        name=name,
        shots=shots,
        group=d["group"].to_numpy(int),
        k=d["k"].to_numpy(int),
        absorb=pd.factorize(d["canonical_player_id"])[0],
        cluster=pd.factorize(d["gameId"].astype(str) + "::" + d["canonical_player_id"].astype(str))[0],
        fixed=fixed,
        factors=codes,
    )


def _shot_panel(panel_frame: pd.DataFrame, shots: ShotTable) -> Panel:
    """Tracking shot panel aligned row-for-row with the hotness stage shot table."""
    aligned = shots.frame[["shotId"]].merge(
        panel_frame[["shotId", "made", "tracking_defender_distance_start"]],
        on="shotId", how="left", validate="one_to_one",
    )
    if aligned["made"].isna().any():
        raise ValueError("Tracking shot panel does not cover every hotness stage shot.")
    if not np.array_equal(aligned["made"].to_numpy(float), shots.y):
        raise ValueError("Tracking made/missed outcomes disagree with the hotness stage Y_raw.")
    frame = shots.frame
    return Panel(
        name="shot",
        shots=shots,
        group=shots.group_of,
        k=shots.slot,
        absorb=pd.factorize(frame["canonical_player_id"])[0],
        cluster=shots.group_of,
        fixed={
            c: pd.to_numeric(frame[c], errors="coerce").to_numpy(float) for c in BASE_COVARIATES
        },
        factors={c: pd.factorize(frame[c].astype(str))[0] for c in SHOT_FACTORS},
        moving={
            "made": aligned["made"].to_numpy(float),
            "tracking_defender_distance_start": aligned["tracking_defender_distance_start"].to_numpy(float),
            "distance": pd.to_numeric(frame["distance"], errors="coerce").to_numpy(float),
            "shotClock": pd.to_numeric(frame["shotClock"], errors="coerce").to_numpy(float),
        },
    )


def tracking_specs(panel_name: str) -> List[ModelSpec]:
    if panel_name == "chance":
        return [
            ModelSpec(
                outcome, family, TRACKING_SPEC,
                STRUCTURE_COVARIATES + (("log_chance_duration",) if outcome in CHANCE_SPATIAL_OUTCOMES else ()),
                ROW_FACTORS,
            )
            for outcome, family in CHANCE_OUTCOMES.items()
        ]
    if panel_name == "touch":
        return [
            ModelSpec(outcome, family, TRACKING_SPEC, STRUCTURE_COVARIATES, ROW_FACTORS)
            for outcome, family in TOUCH_OUTCOMES.items()
        ]
    if panel_name == "shot":
        specs = [
            ModelSpec(outcome, family, TRACKING_SPEC, BASE_COVARIATES, SHOT_FACTORS)
            for outcome, family in SHOT_OUTCOMES.items()
        ]
        # Longer shots come with more distant defenders; this asks whether the
        # tracked distance signal survives holding shot distance and clock fixed.
        specs.append(ModelSpec(
            "tracking_defender_distance_start", "gaussian", SHOT_CONTEXT_SPEC,
            BASE_COVARIATES + SHOT_CONTEXT_CONTROLS, SHOT_FACTORS,
        ))
        return specs
    raise ValueError(f"Unknown tracking panel {panel_name!r}")


def run_tracking_inference(
    panels: Dict[str, pd.DataFrame],
    hotness: pd.DataFrame,
    n_permutations: int = 1000,
    seed: int = 20260919,
    progress: Optional[Callable[[str, int, int], None]] = None,
    return_null: bool = False,
):
    """Fit every panel/outcome/hotness model with its permutation null.

    With ``return_null`` the permutation draws (one column per model) are
    returned as a second element.
    """
    from .analysis import prepare_permutation_data
    from .permutation import add_bh

    shots = ShotTable(prepare_permutation_data(hotness))
    numeric = ("player_prior_fg_pct", "shooter_minutesPlayedBefore",
               "follow_up_same_possession", "log_chance_duration")
    chance = attach_shot_context(panels["chance_panel"], shots)
    touch = attach_shot_context(panels["touch_panel"], shots)
    built = {
        "chance": _row_panel("chance", chance, shots, numeric + tuple(CHANCE_OUTCOMES), ROW_FACTORS),
        "touch": _row_panel("touch", touch, shots, numeric + tuple(TOUCH_OUTCOMES), ROW_FACTORS),
        "shot": _shot_panel(panels["shot_panel"], shots),
    }
    results, draws = [], []
    for name, panel in built.items():
        hook = (lambda done, total, _n=name: progress(_n, done, total)) if progress else None
        table, null = run_permutation_inference(
            panel, tracking_specs(name), n_permutations, seed, progress=hook, return_null=True
        )
        results.append(table)
        draws.append(null)
    estimates = add_bh(pd.concat(results, ignore_index=True), ("panel", "outcome", "specification"))
    if return_null:
        return estimates, pd.concat(draws, axis=1)
    return estimates

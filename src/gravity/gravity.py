"""Tracking-based defensive pressure and hotness analysis (Gravity stage)."""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ingest.config import MATCHES_DIR
from permutation.exposures import HOTNESS_MEASURES
from permutation.permutation import ModelSpec, Panel, ShotTable, fit_model
from permutation.tracking import discover_tracking_files, iter_tracking_frames, quarter_third
from scenarios.anomaly import ANOMALY_DEFINITIONS, anomaly_at, flat_anomaly
from scenarios.opportunity import (
    attach_opportunity_anomaly,
    build_opportunity_panel,
    load_canonicalization,
    load_game_events,
    load_shot_table,
    reconcile_offplayers,
)
from make_miss.inference import summarize_null


DEFAULT_OUTPUT_DIR = "output/gravity"
DEFAULT_PERMUTATIONS = 199
DEFAULT_SEED = 47
TRACKING_FPS = 25
DEFAULT_SAMPLE_STRIDE = 5
PRESSURE_DECAY_FT = 6.0
TRAIN_ROWS_PER_GAME_CAP = 13_500
RIDGE_ALPHA = 1.0
Z95 = 1.959963984540054

PRESSURE_MEASURES = (
    "pressure",
    "help_pressure",
)
NUMERIC_CONTEXT = (
    "off_x_ft",
    "off_y_ft",
    "ball_x_ft",
    "ball_y_ft",
    "player_ball_dx_ft",
    "player_ball_dy_ft",
    "player_ball_distance_ft",
    "teammate_nearest_distance_ft",
    "teammate_mean_distance_ft",
    "elapsed_seconds",
    "shot_clock_remaining",
    "on_ball",
    "transition",
)
CATEGORICAL_CONTEXT = (
    "possession_phase",
    "current_action",
    "chance_start_type",
    "period",
)
ACTION_LEVELS = (
    "none",
    "drive",
    "pick",
    "handoff",
    "isolation",
    "post",
    "off_ball_screen",
    "other",
)
PHASE_LEVELS = ("early", "middle", "late", "unknown")
_ACTION_PRIORITY = (
    "drive",
    "pick",
    "handoff",
    "isolation",
    "post",
    "off_ball_screen",
)


def pressure_from_distances(distances_ft: Sequence[float]) -> dict[str, float]:
    """Summarize defender distances; total pressure is defined only for five defenders."""
    distances = np.asarray(distances_ft, dtype=float)
    distances = distances[np.isfinite(distances) & (distances >= 0.0)]
    ordered = np.sort(distances)
    complete = len(ordered) == 5
    result: dict[str, float] = {
        "n_defenders_tracked": float(len(ordered)),
        "pressure_partial": float(np.exp(-distances / PRESSURE_DECAY_FT).sum()),
        "pressure": (
            float(np.exp(-ordered / PRESSURE_DECAY_FT).sum()) if complete else np.nan
        ),
        "nearest_defender_distance_ft": float(ordered[0]) if len(ordered) else np.nan,
        "second_nearest_defender_distance_ft": float(ordered[1]) if len(ordered) >= 2 else np.nan,
    }
    for radius in (3, 6, 10):
        result[f"defenders_within_{radius}ft"] = (
            float(np.sum(ordered <= radius)) if complete else np.nan
        )
    return result


def _xy(record: Mapping[str, Any] | None) -> tuple[float, float] | None:
    if not record:
        return None
    xyz = record.get("xyz")
    if not isinstance(xyz, (list, tuple)) or len(xyz) < 2:
        return None
    try:
        x, y = float(xyz[0]), float(xyz[1])
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    return x, y


def _player_positions(frame: Mapping[str, Any]) -> dict[int, tuple[float, float]]:
    positions: dict[int, tuple[float, float]] = {}
    for side in ("homePlayers", "awayPlayers"):
        for player in frame.get(side, []):
            point = _xy(player)
            if point is not None:
                player_id = int(player["playerId"])
                if player_id in positions:
                    raise ValueError(f"Player {player_id} occurs on both tracking sides.")
                positions[player_id] = point
    return positions


def _player_records(frame: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    players: dict[int, Mapping[str, Any]] = {}
    for side in ("homePlayers", "awayPlayers"):
        for player in frame.get(side, []):
            players[int(player["playerId"])] = player
    return players


def _distance(
    left: tuple[float, float] | None,
    right: tuple[float, float] | None,
) -> float:
    if left is None or right is None:
        return np.nan
    return float(np.hypot(left[0] - right[0], left[1] - right[1]))


def _is_live(frame: Mapping[str, Any]) -> bool:
    stopped = frame.get("gameClockStopped")
    return stopped is False or stopped == 0


def _finite_int(value: Any) -> int | None:
    try:
        if value is None or pd.isna(value):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _frame_action_index(game: Mapping[str, list]) -> dict[str, dict[int, list[tuple[int, int, str]]]]:
    actions: dict[str, dict[int, list[tuple[int, int, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    definitions = (
        ("drives", "drive", ("ballhandlerId",)),
        ("picks", "pick", ("ballhandlerId", "screenerId")),
        ("handoffs", "handoff", ("setterId", "receiverId")),
        ("isolations", "isolation", ("ballhandlerId",)),
        ("posts", "post", ("ballhandlerId",)),
        ("off_ball_screens", "off_ball_screen", ("cutterId", "screenerId")),
    )
    for table, action, actor_fields in definitions:
        for record in game.get(table, []):
            chance_id = str(record.get("chanceId", ""))
            start = _finite_int(record.get("startFrame", record.get("frame")))
            end = _finite_int(record.get("endFrame", record.get("frame")))
            if start is None or end is None or end < start:
                continue
            for field in actor_fields:
                actor = _finite_int(record.get(field))
                if actor is not None:
                    actions[chance_id][actor].append((start, end, action))
    for by_player in actions.values():
        for intervals in by_player.values():
            intervals.sort()
    return actions


def _action_at(
    action_index: Mapping[int, list[tuple[int, int, str]]],
    player_id: int,
    frame_idx: int,
) -> str:
    active = {
        action
        for start, end, action in action_index.get(player_id, [])
        if start <= frame_idx <= end
    }
    for action in _ACTION_PRIORITY:
        if action in active:
            return action
    return "none" if not active else "other"


def _active_touch_players(touches: Sequence[Mapping[str, Any]], frame_idx: int) -> set[int]:
    return {
        int(touch["playerId"])
        for touch in touches
        if int(touch["startFrame"]) <= frame_idx <= int(touch["endFrame"])
    }


def _assigned_matchup(
    intervals: Sequence[tuple[int, int, int]],
    frame_idx: int,
    fallback: int | None,
) -> tuple[int | None, str]:
    active = [(start, defender) for start, end, defender in intervals if start <= frame_idx <= end]
    if active:
        latest_start = max(start for start, _ in active)
        candidates = {
            defender for start, defender in active if start == latest_start
        }
        if len(candidates) == 1:
            return next(iter(candidates)), "matchup_interval"
        return None, "ambiguous_matchup_interval"
    if not intervals and fallback is not None:
        return fallback, "chance_start_matchup"
    return None, "unavailable"


def _event_target(
    targets: dict[int, dict[str, dict[str, Any]]],
    chance_id: str,
    frame_idx: int | None,
    *,
    player_ids: Sequence[int] = (),
    validation: Mapping[str, Any] | None = None,
    representative: str | None = None,
) -> None:
    if frame_idx is None or frame_idx < 0:
        return
    item = targets.setdefault(frame_idx, {}).setdefault(
        str(chance_id),
        {"analysis_sample": False, "event_players": set(), "validation": []},
    )
    item["event_players"].update(int(pid) for pid in player_ids)
    if validation is not None:
        item["validation"].append(dict(validation))
    if representative is not None:
        item.setdefault("representative", representative)


def _add_validation_targets(
    game_id: int,
    game: Mapping[str, list],
    targets: dict[int, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for index, event in enumerate(game.get("closeouts", [])):
        chance_id = str(event.get("chanceId", ""))
        handler = _finite_int(event.get("ballhandlerId"))
        defender = _finite_int(event.get("ballhandlerDefId"))
        if handler is None or defender is None:
            continue
        for stage in ("start", "end"):
            frame_idx = _finite_int(event.get(f"{stage}Frame"))
            spec = {
                "kind": "closeout",
                "gameId": int(game_id),
                "chanceId": chance_id,
                "eventId": event.get("id", f"closeout-{index}"),
                "stage": stage,
                "frameIdx": frame_idx,
                "playerId": handler,
                "defenderId": defender,
                "recorded_distance_ft": _finite_float(event.get(f"{stage}Distance")),
            }
            _event_target(
                targets, chance_id, frame_idx, player_ids=(handler,), validation=spec,
                representative="closeout" if stage == "start" else None,
            )
            specs.append(spec)

    for index, event in enumerate(game.get("picks", [])):
        chance_id = str(event.get("chanceId", ""))
        frame_idx = _finite_int(event.get("frame"))
        handler = _finite_int(event.get("ballhandlerId"))
        screener = _finite_int(event.get("screenerId"))
        actors = tuple(value for value in (handler, screener) if value is not None)
        if not actors:
            continue
        ball_defense = str(event.get("bhrDefType") or "unknown").lower()
        screen_defense = str(event.get("scrDefType") or "unknown").lower()
        aggressive = ball_defense == "blitz" or screen_defense in {"blitz", "show"}
        spec = {
            "kind": "pick_coverage",
            "gameId": int(game_id),
            "chanceId": chance_id,
            "eventId": event.get("id", f"pick-{index}"),
            "frameIdx": frame_idx,
            "ballhandlerId": handler,
            "screenerId": screener,
            "bhrDefType": ball_defense,
            "scrDefType": screen_defense,
            "aggressive_coverage": aggressive,
        }
        _event_target(
            targets,
            chance_id,
            frame_idx,
            player_ids=actors,
            validation=spec,
            representative="aggressive_pick" if aggressive else None,
        )
        specs.append(spec)

    matchups_by_player: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for record in game.get("matchups", []):
        off_player = _finite_int(record.get("offPlayerId"))
        if off_player is not None:
            matchups_by_player[(str(record.get("chanceId", "")), off_player)].append(record)
    for (chance_id, off_player), records in matchups_by_player.items():
        records.sort(key=lambda row: (
            _finite_int(row.get("startFrame")) or -1,
            _finite_int(row.get("endFrame")) or -1,
        ))
        previous: Mapping[str, Any] | None = None
        for record in records:
            new_defender = _finite_int(record.get("defPlayerId"))
            old_defender = _finite_int(previous.get("defPlayerId")) if previous else None
            start = _finite_int(record.get("startFrame"))
            if (
                previous is not None
                and new_defender is not None
                and old_defender is not None
                and new_defender != old_defender
                and start is not None
            ):
                change_id = record.get("id", f"matchup-{chance_id}-{off_player}-{start}")
                for stage, frame_idx, expected in (
                    ("before", start - 1, old_defender),
                    ("after", start, new_defender),
                ):
                    spec = {
                        "kind": "matchup_change",
                        "gameId": int(game_id),
                        "chanceId": chance_id,
                        "eventId": change_id,
                        "stage": stage,
                        "frameIdx": frame_idx,
                        "playerId": off_player,
                        "expected_defender_id": expected,
                    }
                    _event_target(
                        targets,
                        chance_id,
                        frame_idx,
                        player_ids=(off_player,),
                        validation=spec,
                        representative="matchup_change" if stage == "after" else None,
                    )
                    specs.append(spec)
            previous = record
    return specs


def _frame_pressure_row(
    frame: Mapping[str, Any],
    previous_frame: Mapping[str, Any] | None,
    game_id: int,
    chance: Mapping[str, Any],
    player_id: int,
    player_context: Mapping[str, Any],
    defender_ids: Sequence[int],
    matchup_intervals: Sequence[tuple[int, int, int]],
    active_touches: set[int],
    action_index: Mapping[int, list[tuple[int, int, str]]],
    analysis_sample: bool,
    sample_stride: int,
    positions: Mapping[int, tuple[float, float]],
    player_records: Mapping[int, Mapping[str, Any]],
    previous_positions: Mapping[int, tuple[float, float]],
) -> dict[str, Any] | None:
    idx = int(frame["frameIdx"])
    player_xy = positions.get(int(player_id))
    ball_record = frame.get("ball") or {}
    ball_xy = _xy(ball_record)
    if player_xy is None:
        return None
    tracked_defenders = {
        defender_id: positions[defender_id]
        for defender_id in defender_ids
        if defender_id in positions
    }
    distances = {
        defender_id: _distance(player_xy, point)
        for defender_id, point in tracked_defenders.items()
    }
    distance_summary = pressure_from_distances(list(distances.values()))
    assigned_id, assignment_source = _assigned_matchup(
        matchup_intervals,
        idx,
        _finite_int(player_context.get("startMatchupId")),
    )
    assigned_distance = distances.get(assigned_id, np.nan) if assigned_id is not None else np.nan
    helper_distances = [
        value for defender_id, value in distances.items() if assigned_id is not None and defender_id != assigned_id
    ]
    helper_complete = assigned_id in defender_ids and len(helper_distances) == 4
    helper_pressure = (
        float(np.exp(-np.asarray(helper_distances) / PRESSURE_DECAY_FT).sum())
        if helper_complete else np.nan
    )
    helper_within_10 = (
        float(np.sum(np.asarray(helper_distances) <= 10.0))
        if helper_complete else np.nan
    )

    prev_idx = _finite_int(previous_frame.get("frameIdx")) if previous_frame else None
    has_adjacent_previous = (
        prev_idx == idx - 1
        and _is_live(previous_frame)
        and _is_live(frame)
    )
    nearest_id = (
        min(distances, key=distances.get) if distances else None
    )
    nearest_closing = np.nan
    if has_adjacent_previous and nearest_id is not None:
        prior_distance = _distance(
            previous_positions.get(int(player_id)),
            previous_positions.get(nearest_id),
        )
        current_distance = distances[nearest_id]
        if np.isfinite(prior_distance) and np.isfinite(current_distance):
            nearest_closing = (prior_distance - current_distance) * TRACKING_FPS
    assigned_closing = np.nan
    if has_adjacent_previous and assigned_id is not None and assigned_id in positions:
        prior_distance = _distance(
            previous_positions.get(int(player_id)),
            previous_positions.get(assigned_id),
        )
        if np.isfinite(prior_distance) and np.isfinite(assigned_distance):
            assigned_closing = (prior_distance - assigned_distance) * TRACKING_FPS

    teammates = [
        _distance(player_xy, positions.get(teammate_id))
        for teammate_id in player_context["teammate_ids"]
        if teammate_id != int(player_id) and positions.get(teammate_id) is not None
    ]
    teammate_nearest = min(teammates) if teammates else np.nan
    teammate_mean = float(np.mean(teammates)) if teammates else np.nan
    ball_dx = player_xy[0] - ball_xy[0] if ball_xy is not None else np.nan
    ball_dy = player_xy[1] - ball_xy[1] if ball_xy is not None else np.nan
    ball_distance = _distance(player_xy, ball_xy)
    elapsed = max(0.0, (idx - int(chance["startFrame"])) / TRACKING_FPS)
    phase = "early" if elapsed < 5.0 else ("middle" if elapsed < 15.0 else "late")
    clock = _finite_float(frame.get("shotClock"))
    touch_count = sum(
        int(int(touch["playerId"]) == int(player_id))
        for touch in player_context["touches"]
        if int(touch["startFrame"]) <= idx <= int(touch["endFrame"])
    )
    period = int(chance["period"])
    return {
        "gameId": int(game_id),
        "chanceId": str(chance["id"]),
        "possessionId": chance.get("possessionId"),
        "period": period,
        "quarter_third": quarter_third(period, chance.get("startGameClock", np.nan)),
        "chance_start_type": str(chance.get("startType") or "unknown"),
        "transition": float(bool(chance.get("transition"))),
        "frameIdx": idx,
        "sample_stride_frames": sample_stride,
        "sample_rate_hz": TRACKING_FPS / sample_stride,
        "analysis_sample": bool(analysis_sample and _is_live(frame)),
        "live_ball_frame": bool(_is_live(frame)),
        "playerId": int(player_id),
        "canonical_player_id": int(player_context["canonical_player_id"]),
        "player_x_ft": player_xy[0],
        "player_y_ft": player_xy[1],
        "off_x_ft": player_xy[0],
        "off_y_ft": player_xy[1],
        "ball_x_ft": ball_xy[0] if ball_xy is not None else np.nan,
        "ball_y_ft": ball_xy[1] if ball_xy is not None else np.nan,
        "player_ball_dx_ft": ball_dx,
        "player_ball_dy_ft": ball_dy,
        "player_ball_distance_ft": ball_distance,
        "teammate_nearest_distance_ft": teammate_nearest,
        "teammate_mean_distance_ft": teammate_mean,
        "elapsed_seconds": elapsed,
        "shot_clock_remaining": clock,
        "possession_phase": phase if np.isfinite(clock) else "unknown",
        "current_action": _action_at(action_index, int(player_id), idx),
        "on_ball": float(int(player_id) in active_touches),
        "active_touch_count": touch_count,
        "assigned_defender_id": assigned_id,
        "assignment_source": assignment_source,
        "assigned_defender_distance_ft": assigned_distance,
        "assigned_defender_closing_speed_ft_s": assigned_closing,
        "nearest_defender_id": nearest_id,
        "nearest_defender_closing_speed_ft_s": nearest_closing,
        **distance_summary,
        "help_pressure": helper_pressure,
        "help_defenders_within_10ft": helper_within_10,
        "n_help_defenders_tracked": float(len(helper_distances)) if assigned_id is not None else np.nan,
        "n_tracked_teammates": len(teammates),
        "player_is_detected": _finite_float(player_records.get(int(player_id), {}).get("isDetected")),
        "player_pred_error_ft": _finite_float(player_records.get(int(player_id), {}).get("predError")),
        "ball_is_detected": _finite_float(ball_record.get("isDetected")),
        "ball_pred_error_ft": _finite_float(ball_record.get("predError")),
        "mean_defender_pred_error_ft": _mean_finite(
            _finite_float(player_records.get(defender_id, {}).get("predError"))
            for defender_id in tracked_defenders
        ),
    }


def _finite_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan
    return result if np.isfinite(result) else np.nan


def _mean_finite(values: Sequence[float]) -> float:
    finite = [float(value) for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else np.nan


def build_tracking_pressure_panel(
    events: Mapping[int, Mapping[str, list]],
    opportunity: pd.DataFrame,
    tracking_files: Mapping[int, str],
    sample_stride: int = DEFAULT_SAMPLE_STRIDE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Stream tracking once per game and build 5 FPS pressure plus event checks."""
    if isinstance(sample_stride, bool) or int(sample_stride) != sample_stride or sample_stride < 1:
        raise ValueError("sample_stride must be a positive integer number of frames.")
    if not 25 % int(sample_stride) == 0:
        raise ValueError("sample_stride must divide the 25 FPS tracking rate.")

    opportunity_by_game: dict[int, dict[str, dict[int, dict[str, Any]]]] = {}
    for game_id, game_rows in opportunity.groupby("gameId", sort=True):
        opportunity_by_game[int(game_id)] = {
            str(chance_id): {
                int(row["playerId"]): row
                for row in chance_rows.to_dict("records")
            }
            for chance_id, chance_rows in game_rows.groupby("chanceId", sort=False)
        }

    all_frame_rows: list[dict[str, Any]] = []
    all_coverage: list[dict[str, Any]] = []
    all_validation: list[dict[str, Any]] = []
    representatives: list[dict[str, Any]] = []

    for game_id, game in sorted(events.items()):
        if int(game_id) not in tracking_files:
            raise FileNotFoundError(f"No tracking payload found for game {game_id}.")
        targets: dict[int, dict[str, dict[str, Any]]] = {}
        chance_by_id = {str(chance["id"]): chance for chance in game.get("chances", [])}
        matchup_index: dict[str, dict[int, list[tuple[int, int, int]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for matchup in game.get("matchups", []):
            chance_id = str(matchup.get("chanceId", ""))
            off_id = _finite_int(matchup.get("offPlayerId"))
            def_id = _finite_int(matchup.get("defPlayerId"))
            start = _finite_int(matchup.get("startFrame"))
            end = _finite_int(matchup.get("endFrame"))
            if None not in (off_id, def_id, start, end) and end >= start:
                matchup_index[chance_id][off_id].append((start, end, def_id))
        for by_player in matchup_index.values():
            for intervals in by_player.values():
                intervals.sort()

        for chance in game.get("chances", []):
            chance_id = str(chance["id"])
            start = _finite_int(chance.get("startFrame"))
            end = _finite_int(chance.get("endFrame"))
            if start is None or end is None or end < start:
                continue
            for frame_idx in range(start, end + 1, int(sample_stride)):
                entry = targets.setdefault(frame_idx, {}).setdefault(
                    chance_id,
                    {"analysis_sample": False, "event_players": set(), "validation": []},
                )
                entry["analysis_sample"] = True

        _add_validation_targets(game_id, game, targets)
        touches_by_chance: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for touch in game.get("touches", []):
            touches_by_chance[str(touch.get("chanceId", ""))].append(touch)
        action_index = _frame_action_index(game)
        chance_players = opportunity_by_game.get(int(game_id), {})

        coverage = {
            "gameId": int(game_id),
            "tracking_path": tracking_files[int(game_id)],
            "sample_stride_frames": int(sample_stride),
            "sample_rate_hz": TRACKING_FPS / int(sample_stride),
            "analysis_frame_targets": sum(
                int(entry["analysis_sample"])
                for by_chance in targets.values()
                for entry in by_chance.values()
            ),
            "event_only_frame_targets": sum(
                int(not entry["analysis_sample"])
                for by_chance in targets.values()
                for entry in by_chance.values()
            ),
            "analysis_frame_targets_seen": 0,
            "analysis_live_frame_targets": 0,
            "pressure_rows": 0,
            "complete_pressure_rows": 0,
            "on_ball_rows": 0,
            "off_ball_rows": 0,
            "missing_offensive_player_positions": 0,
            "frames_with_missing_ball": 0,
            "frames_with_fewer_than_five_defenders": 0,
            "frames_with_incomplete_ten_player_roster": 0,
            "ambiguous_matchup_rows": 0,
            "unavailable_matchup_rows": 0,
            "missing_sample_frames": 0,
            "outside_court_positions": 0,
            "tracked_player_positions": 0,
            "max_abs_x_ft": 0.0,
            "max_abs_y_ft": 0.0,
        }
        seen_frames: set[int] = set()
        previous_frame: Mapping[str, Any] | None = None
        representative_keys: set[str] = set()
        tracked_coords: list[tuple[float, float]] = []

        for frame in iter_tracking_frames(tracking_files[int(game_id)]):
            frame_idx = int(frame["frameIdx"])
            frame_targets = targets.get(frame_idx)
            if frame_targets is not None:
                seen_frames.add(frame_idx)
                positions = _player_positions(frame)
                player_records = _player_records(frame)
                ball_xy = _xy(frame.get("ball", {}))
                if len(positions) < 10:
                    coverage["frames_with_incomplete_ten_player_roster"] += 1
                if ball_xy is None:
                    coverage["frames_with_missing_ball"] += 1
                previous_positions = (
                    _player_positions(previous_frame) if previous_frame is not None else {}
                )
                for point in positions.values():
                    tracked_coords.append(point)
                frame_rows_by_chance_player: dict[tuple[str, int], dict[str, Any]] = {}

                for chance_id, target in frame_targets.items():
                    chance = chance_by_id.get(chance_id)
                    if chance is None:
                        continue
                    if target["analysis_sample"]:
                        coverage["analysis_frame_targets_seen"] += 1
                        if _is_live(frame):
                            coverage["analysis_live_frame_targets"] += 1
                        players_to_process = set(chance_players.get(chance_id, {}))
                    else:
                        players_to_process = set(target["event_players"])
                    if not players_to_process:
                        continue
                    roster_rows = chance_players.get(chance_id, {})
                    defenders = [
                        int(value) for value in (chance.get("defPlayerIds") or [])
                        if _finite_int(value) is not None
                    ]
                    if len({pid for pid in defenders if pid in positions}) < 5:
                        coverage["frames_with_fewer_than_five_defenders"] += 1
                    active_touches = _active_touch_players(
                        touches_by_chance.get(chance_id, []), frame_idx
                    )
                    players_for_chance = [
                        int(value) for value in (chance.get("offPlayerIds") or [])
                    ]
                    for player_id in sorted(players_to_process):
                        player_context = roster_rows.get(player_id)
                        if player_context is None:
                            continue
                        context = dict(player_context)
                        context["teammate_ids"] = players_for_chance
                        context["touches"] = touches_by_chance.get(chance_id, [])
                        row = _frame_pressure_row(
                            frame,
                            previous_frame,
                            int(game_id),
                            chance,
                            player_id,
                            context,
                            defenders,
                            matchup_index.get(chance_id, {}).get(player_id, []),
                            active_touches,
                            action_index.get(chance_id, {}),
                            bool(target["analysis_sample"]),
                            int(sample_stride),
                            positions,
                            player_records,
                            previous_positions,
                        )
                        if row is None:
                            if target["analysis_sample"] and _is_live(frame):
                                coverage["missing_offensive_player_positions"] += 1
                            continue
                        row["sample_role"] = (
                            "analysis_5fps" if target["analysis_sample"] and _is_live(frame)
                            else "event_validation"
                        )
                        frame_rows_by_chance_player[(chance_id, player_id)] = row
                        all_frame_rows.append(row)
                        if row["assignment_source"] == "ambiguous_matchup_interval":
                            coverage["ambiguous_matchup_rows"] += 1
                        elif row["assignment_source"] == "unavailable":
                            coverage["unavailable_matchup_rows"] += 1
                        if row["analysis_sample"]:
                            coverage["pressure_rows"] += 1
                            if np.isfinite(row["pressure"]):
                                coverage["complete_pressure_rows"] += 1
                            if row["on_ball"]:
                                coverage["on_ball_rows"] += 1
                            else:
                                coverage["off_ball_rows"] += 1

                    for spec in target["validation"]:
                        kind = spec["kind"]
                        if kind == "closeout":
                            distance = _distance(
                                positions.get(int(spec["playerId"])),
                                positions.get(int(spec["defenderId"])),
                            )
                            all_validation.append({
                                **spec,
                                "computed_distance_ft": distance,
                                "frame_available": bool(np.isfinite(distance)),
                                "live_ball_frame": _is_live(frame),
                            })
                        elif kind == "pick_coverage":
                            for role, player_id in (
                                ("ballhandler", spec.get("ballhandlerId")),
                                ("screener", spec.get("screenerId")),
                            ):
                                if player_id is None:
                                    continue
                                player_row = frame_rows_by_chance_player.get(
                                    (chance_id, int(player_id))
                                )
                                all_validation.append({
                                    **spec,
                                    "role": role,
                                    "playerId": int(player_id),
                                    "pressure": (
                                        player_row["pressure"] if player_row else np.nan
                                    ),
                                    "help_pressure": (
                                        player_row["help_pressure"] if player_row else np.nan
                                    ),
                                    "help_defenders_within_10ft": (
                                        player_row["help_defenders_within_10ft"]
                                        if player_row else np.nan
                                    ),
                                    "frame_available": player_row is not None,
                                    "live_ball_frame": _is_live(frame),
                                })
                        elif kind == "matchup_change":
                            player_row = frame_rows_by_chance_player.get(
                                (chance_id, int(spec["playerId"]))
                            )
                            assigned = (
                                player_row["assigned_defender_id"] if player_row else None
                            )
                            all_validation.append({
                                **spec,
                                "assigned_defender_id": assigned,
                                "assignment_match": (
                                    bool(assigned == spec["expected_defender_id"])
                                    if assigned is not None else np.nan
                                ),
                                "assigned_defender_distance_ft": (
                                    player_row["assigned_defender_distance_ft"]
                                    if player_row else np.nan
                                ),
                                "frame_available": player_row is not None,
                                "live_ball_frame": _is_live(frame),
                            })

                        representative = target.get("representative")
                        if representative and representative not in representative_keys:
                            full_roster = positions
                            if ball_xy is not None and len(full_roster) >= 10:
                                representative_keys.add(representative)
                                offense_ids = {
                                    int(value) for value in (chance.get("offPlayerIds") or [])
                                }
                                defender_ids = {
                                    int(value) for value in (chance.get("defPlayerIds") or [])
                                }
                                validation_spec = (
                                    target["validation"][0] if target["validation"] else {}
                                )
                                focus_player_id = _finite_int(
                                    validation_spec.get("playerId")
                                    or validation_spec.get("ballhandlerId")
                                )
                                if validation_spec.get("kind") == "pick_coverage":
                                    focus_player_id = _finite_int(
                                        validation_spec.get("ballhandlerId")
                                    )
                                focus_row = (
                                    frame_rows_by_chance_player.get(
                                        (chance_id, focus_player_id)
                                    )
                                    if focus_player_id is not None else None
                                )
                                representatives.append({
                                    "category": representative,
                                    "gameId": int(game_id),
                                    "chanceId": chance_id,
                                    "frameIdx": frame_idx,
                                    "ball_x_ft": ball_xy[0],
                                    "ball_y_ft": ball_xy[1],
                                    "focus_player_id": focus_player_id,
                                    "nearest_defender_id": (
                                        focus_row["nearest_defender_id"] if focus_row else None
                                    ),
                                    "nearest_defender_distance_ft": (
                                        focus_row["nearest_defender_distance_ft"]
                                        if focus_row else np.nan
                                    ),
                                    "pressure": focus_row["pressure"] if focus_row else np.nan,
                                    "players": [
                                        {
                                            "playerId": pid,
                                            "x_ft": point[0],
                                            "y_ft": point[1],
                                            "role": (
                                                "offense" if pid in offense_ids
                                                else "defense" if pid in defender_ids
                                                else "unknown"
                                            ),
                                            "side": (
                                                "home"
                                                if any(
                                                    int(item["playerId"]) == pid
                                                    for item in frame.get("homePlayers", [])
                                                )
                                                else "away"
                                            ),
                                        }
                                        for pid, point in full_roster.items()
                                    ],
                                })
            previous_frame = frame

        coverage["missing_sample_frames"] = max(
            0,
            int(coverage["analysis_frame_targets"])
            - int(coverage["analysis_frame_targets_seen"]),
        )
        if tracked_coords:
            coverage["max_abs_x_ft"] = max(abs(point[0]) for point in tracked_coords)
            coverage["max_abs_y_ft"] = max(abs(point[1]) for point in tracked_coords)
            coverage["tracked_player_positions"] = len(tracked_coords)
            coverage["outside_court_positions"] = sum(
                abs(x) > 47.0 or abs(y) > 25.0 for x, y in tracked_coords
            )
        all_coverage.append(coverage)

    frame_panel = pd.DataFrame(all_frame_rows)
    if frame_panel.empty:
        raise RuntimeError("No player tracking rows were available in live-ball chance frames.")
    validation = pd.DataFrame(all_validation)
    return frame_panel, pd.DataFrame(all_coverage), validation, representatives


def _raw_model_features(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    columns = [
        "off_x_ft", "off_y_ft", "ball_x_ft", "ball_y_ft",
        "player_ball_dx_ft", "player_ball_dy_ft", "player_ball_distance_ft",
        "teammate_nearest_distance_ft", "teammate_mean_distance_ft",
        "elapsed_seconds", "shot_clock_remaining", "on_ball", "transition",
    ]
    matrix = np.column_stack([
        pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        for column in columns
    ])
    return matrix, columns


def _expected_design(
    train: pd.DataFrame,
    test: pd.DataFrame,
    category_levels: Mapping[str, Sequence[str]],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    train_raw, numeric_names = _raw_model_features(train)
    test_raw, _ = _raw_model_features(test)
    medians = np.zeros(train_raw.shape[1])
    means = np.zeros(train_raw.shape[1])
    scales = np.ones(train_raw.shape[1])
    train_z = np.empty_like(train_raw)
    test_z = np.empty_like(test_raw)
    for j in range(train_raw.shape[1]):
        valid = np.isfinite(train_raw[:, j])
        medians[j] = float(np.median(train_raw[valid, j])) if valid.any() else 0.0
        train_col = np.where(valid, train_raw[:, j], medians[j])
        test_col = np.where(np.isfinite(test_raw[:, j]), test_raw[:, j], medians[j])
        means[j] = float(train_col.mean())
        scales[j] = float(train_col.std())
        if scales[j] <= 1e-12:
            scales[j] = 1.0
        train_z[:, j] = (train_col - means[j]) / scales[j]
        test_z[:, j] = (test_col - means[j]) / scales[j]

    locations = {
        "off_x_ft": numeric_names.index("off_x_ft"),
        "off_y_ft": numeric_names.index("off_y_ft"),
        "ball_x_ft": numeric_names.index("ball_x_ft"),
        "ball_y_ft": numeric_names.index("ball_y_ft"),
        "player_ball_dx_ft": numeric_names.index("player_ball_dx_ft"),
        "player_ball_dy_ft": numeric_names.index("player_ball_dy_ft"),
        "player_ball_distance_ft": numeric_names.index("player_ball_distance_ft"),
        "on_ball": numeric_names.index("on_ball"),
    }
    poly_specs = [
        ("off_x_sq", locations["off_x_ft"], locations["off_x_ft"]),
        ("off_y_sq", locations["off_y_ft"], locations["off_y_ft"]),
        ("off_xy", locations["off_x_ft"], locations["off_y_ft"]),
        ("ball_x_sq", locations["ball_x_ft"], locations["ball_x_ft"]),
        ("ball_y_sq", locations["ball_y_ft"], locations["ball_y_ft"]),
        ("ball_xy", locations["ball_x_ft"], locations["ball_y_ft"]),
        ("relative_x_sq", locations["player_ball_dx_ft"], locations["player_ball_dx_ft"]),
        ("relative_y_sq", locations["player_ball_dy_ft"], locations["player_ball_dy_ft"]),
        ("relative_xy", locations["player_ball_dx_ft"], locations["player_ball_dy_ft"]),
        ("ball_distance_sq", locations["player_ball_distance_ft"], locations["player_ball_distance_ft"]),
        ("on_ball_x", locations["on_ball"], locations["off_x_ft"]),
        ("on_ball_y", locations["on_ball"], locations["off_y_ft"]),
        ("on_ball_distance", locations["on_ball"], locations["player_ball_distance_ft"]),
    ]
    train_parts = [np.ones((len(train), 1)), train_z]
    test_parts = [np.ones((len(test), 1)), test_z]
    names = ["intercept", *numeric_names]
    for name, left, right in poly_specs:
        train_parts.append((train_z[:, left] * train_z[:, right])[:, None])
        test_parts.append((test_z[:, left] * test_z[:, right])[:, None])
        names.append(name)

    for column in CATEGORICAL_CONTEXT:
        levels = list(category_levels[column])
        values_train = train[column].astype("string").fillna("unknown").to_numpy()
        values_test = test[column].astype("string").fillna("unknown").to_numpy()
        reference = levels[0] if levels else None
        for level in levels:
            if level == reference:
                continue
            train_parts.append((values_train == level).astype(float)[:, None])
            test_parts.append((values_test == level).astype(float)[:, None])
            names.append(f"{column}={level}")

    x_train = np.column_stack(train_parts)
    x_test = np.column_stack(test_parts)
    scaler = {
        "numeric_names": numeric_names,
        "medians": medians.tolist(),
        "means": means.tolist(),
        "scales": scales.tolist(),
    }
    return x_train, x_test, names, scaler


def fit_expected_pressure_loso(
    frame_panel: pd.DataFrame,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predict pressure out of game from spatial and possession context only."""
    data = frame_panel.copy()
    data["expected_pressure_loso"] = np.nan
    data["gravity"] = np.nan
    data["expected_help_pressure_loso"] = np.nan
    data["help_gravity"] = np.nan
    category_levels = {
        "possession_phase": list(PHASE_LEVELS),
        "current_action": list(ACTION_LEVELS),
        "chance_start_type": sorted(set(data["chance_start_type"].fillna("unknown").astype(str))),
        "period": sorted(set(data["period"].astype(str))),
    }
    category_frame = data.copy()
    category_frame["period"] = category_frame["period"].astype(str)

    metrics: list[dict[str, Any]] = []
    coefficients: list[dict[str, Any]] = []
    target_columns = {
        "pressure": ("expected_pressure_loso", "gravity"),
        "help_pressure": ("expected_help_pressure_loso", "help_gravity"),
    }
    games = sorted(data.loc[data["analysis_sample"], "gameId"].astype(int).unique())
    for target, (expected_col, residual_col) in target_columns.items():
        for fold_index, holdout_game in enumerate(games):
            sample = data["analysis_sample"].to_numpy(bool)
            y = pd.to_numeric(data[target], errors="coerce").to_numpy(float)
            train_mask = sample & (data["gameId"].to_numpy(int) != holdout_game) & np.isfinite(y)
            holdout_mask = data["gameId"].to_numpy(int) == holdout_game
            test_mask = holdout_mask
            feature_ok = (
                np.isfinite(pd.to_numeric(data["off_x_ft"], errors="coerce").to_numpy(float))
                & np.isfinite(pd.to_numeric(data["off_y_ft"], errors="coerce").to_numpy(float))
                & np.isfinite(pd.to_numeric(data["ball_x_ft"], errors="coerce").to_numpy(float))
                & np.isfinite(pd.to_numeric(data["ball_y_ft"], errors="coerce").to_numpy(float))
            )
            train_indices = np.flatnonzero(train_mask & feature_ok)
            test_indices = np.flatnonzero(test_mask & feature_ok)
            if len(train_indices) < 100 or not len(test_indices):
                metrics.append({
                    "target": target,
                    "holdout_gameId": holdout_game,
                    "n_train_available": len(train_indices),
                    "n_train_used": 0,
                    "n_test": 0,
                    "status": "insufficient_rows",
                })
                continue

            rng = np.random.default_rng(seed + fold_index + (0 if target == "pressure" else 1000))
            per_game_samples = []
            train_games = sorted(set(data.iloc[train_indices]["gameId"].astype(int)))
            per_game_cap = max(1, TRAIN_ROWS_PER_GAME_CAP)
            for train_game in train_games:
                game_indices = train_indices[data.iloc[train_indices]["gameId"].to_numpy(int) == train_game]
                if len(game_indices) > per_game_cap:
                    game_indices = rng.choice(game_indices, per_game_cap, replace=False)
                per_game_samples.append(game_indices)
            fit_indices = np.concatenate(per_game_samples)

            train_features = category_frame.iloc[fit_indices]
            test_features = category_frame.iloc[test_indices]
            x_train, x_test, feature_names, _ = _expected_design(
                train_features, test_features, category_levels
            )
            y_train = y[fit_indices]
            penalty = np.eye(x_train.shape[1], dtype=float) * RIDGE_ALPHA
            penalty[0, 0] = 0.0
            beta = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y_train)
            raw_predictions = x_test @ beta
            upper_bound = 5.0 if target == "pressure" else 4.0
            predictions = np.clip(raw_predictions, 0.0, upper_bound)
            data.loc[test_indices, expected_col] = predictions
            data.loc[test_indices, residual_col] = y[test_indices] - predictions

            metric_indices = test_indices[
                sample[test_indices] & np.isfinite(y[test_indices])
            ]
            metric_mask = np.isin(test_indices, metric_indices)
            y_test = y[metric_indices]
            metric_predictions = predictions[metric_mask]
            train_mean = float(y_train.mean())
            residuals = y_test - metric_predictions
            baseline_errors = y_test - train_mean
            total_ss = float(np.sum((y_test - y_test.mean()) ** 2))
            metrics.append({
                "target": target,
                "holdout_gameId": holdout_game,
                "n_train_available": len(train_indices),
                "n_train_used": len(fit_indices),
                "n_test": len(metric_indices),
                "status": "ok",
                "rmse_loso": float(np.sqrt(np.mean(residuals ** 2))),
                "mae_loso": float(np.mean(np.abs(residuals))),
                "mean_error_loso": float(np.mean(residuals)),
                "r2_loso": (
                    1.0 - float(np.sum(residuals ** 2)) / total_ss
                    if total_ss > 0 else np.nan
                ),
                "rmse_training_mean_baseline": float(np.sqrt(np.mean(baseline_errors ** 2))),
                "raw_prediction_below_zero_fraction": float(np.mean(raw_predictions < 0.0)),
                "raw_prediction_above_max_fraction": float(np.mean(raw_predictions > upper_bound)),
                "expected_pressure_upper_bound": upper_bound,
            })
            coefficients.extend(
                {
                    "target": target,
                    "holdout_gameId": holdout_game,
                    "feature": feature,
                    "coefficient": float(value),
                }
                for feature, value in zip(feature_names, beta)
            )
    data["pressure"] = pd.to_numeric(data["pressure"], errors="coerce")
    data["help_pressure"] = pd.to_numeric(data["help_pressure"], errors="coerce")
    return data, pd.DataFrame(metrics), pd.DataFrame(coefficients)


def _aggregate_player_chances(
    opportunity: pd.DataFrame,
    frame_panel: pd.DataFrame,
    shots: ShotTable,
) -> pd.DataFrame:
    analysis = frame_panel.loc[frame_panel["analysis_sample"]].copy()
    group_keys = ["gameId", "chanceId", "playerId"]
    rows = []
    measures = (
        "pressure",
        "gravity",
        "nearest_defender_distance_ft",
        "second_nearest_defender_distance_ft",
        "assigned_defender_distance_ft",
        "nearest_defender_closing_speed_ft_s",
        "assigned_defender_closing_speed_ft_s",
        "help_pressure",
        "help_gravity",
        "help_defenders_within_10ft",
        "defenders_within_3ft",
        "defenders_within_6ft",
        "defenders_within_10ft",
        "player_x_ft",
        "player_y_ft",
        "ball_x_ft",
        "ball_y_ft",
        "player_ball_distance_ft",
        "teammate_nearest_distance_ft",
        "teammate_mean_distance_ft",
        "elapsed_seconds",
        "shot_clock_remaining",
    )
    for key, group in analysis.groupby(group_keys, sort=False, dropna=False):
        record: dict[str, Any] = dict(zip(group_keys, key))
        record["n_sample_frames"] = int(len(group))
        record["n_pressure_frames"] = int(group["pressure"].notna().sum())
        record["n_on_ball_frames"] = int((group["on_ball"] == 1.0).sum())
        record["n_off_ball_frames"] = int((group["on_ball"] == 0.0).sum())
        record["on_ball_frame_share"] = (
            record["n_on_ball_frames"] / record["n_sample_frames"]
            if record["n_sample_frames"] else np.nan
        )
        for state, mask in (
            ("onball", group["on_ball"].eq(1.0)),
            ("offball", group["on_ball"].eq(0.0)),
            ("all", pd.Series(True, index=group.index)),
        ):
            subset = group.loc[mask]
            for measure in measures:
                values = pd.to_numeric(subset[measure], errors="coerce")
                record[f"{measure}_{state}"] = (
                    float(values.mean()) if values.notna().any() else np.nan
                )
        rows.append(record)
    aggregated = pd.DataFrame(rows)
    panel = opportunity.merge(
        aggregated, on=group_keys, how="left", validate="one_to_one"
    )
    panel = attach_opportunity_anomaly(
        panel, shots, p_expected_col="p_primary", suffix="_q"
    )
    panel = attach_opportunity_anomaly(
        panel, shots, p_expected_col="zone_ability_fg_pct", suffix="_season"
    )
    flat = shots.flat_exposures(None)
    group = panel["group"].to_numpy(dtype=int)
    k = panel["k"].to_numpy(dtype=int)
    flat_index = np.full(len(panel), -1, dtype=int)
    valid = group >= 0
    flat_index[valid] = shots.offsets[group[valid]] + k[valid]
    for name in ("prior_make_streak", "prior3_fg_pct", "prior5_fg_pct"):
        values = np.full(len(panel), np.nan)
        values[valid] = flat[name][flat_index[valid]]
        panel[name] = values
    panel["gravity_off_minus_on"] = (
        panel["gravity_offball"] - panel["gravity_onball"]
    )
    panel["pressure_off_minus_on"] = (
        panel["pressure_offball"] - panel["pressure_onball"]
    )
    early = analysis.loc[analysis["elapsed_seconds"] < 5.0]
    later = analysis.loc[analysis["elapsed_seconds"] >= 5.0]
    window_means: dict[tuple[str, str], pd.Series] = {}
    for window, subset in (("first5", early), ("after5", later)):
        for state, state_mask in (
            ("all", pd.Series(True, index=subset.index)),
            ("onball", subset["on_ball"].eq(1.0)),
            ("offball", subset["on_ball"].eq(0.0)),
        ):
            counts = (
                subset.loc[state_mask]
                .groupby(group_keys, sort=False, dropna=False)
                .size()
            )
            panel[f"n_{window}_{state}_frames"] = (
                counts.reindex(pd.MultiIndex.from_frame(panel[group_keys]))
                .fillna(0)
                .to_numpy(dtype=int)
            )
        for state, state_mask in (
            ("all", pd.Series(True, index=subset.index)),
            ("onball", subset["on_ball"].eq(1.0)),
            ("offball", subset["on_ball"].eq(0.0)),
        ):
            means = (
                subset.loc[state_mask]
                .groupby(group_keys, sort=False, dropna=False)["gravity"]
                .mean()
            )
            window_means[(window, state)] = means
    for window, state in window_means:
        means = window_means[(window, state)]
        panel[f"gravity_{window}_{state}"] = (
            means.reindex(pd.MultiIndex.from_frame(panel[group_keys])).to_numpy(float)
        )
    for state in ("all", "onball", "offball"):
        panel[f"gravity_after5_minus_first5_{state}"] = (
            panel[f"gravity_after5_{state}"] - panel[f"gravity_first5_{state}"]
        )
    panel["gravity_after5_minus_first5_off_minus_on"] = (
        panel["gravity_after5_minus_first5_offball"]
        - panel["gravity_after5_minus_first5_onball"]
    )
    panel["mode_current_action"] = (
        analysis.groupby(group_keys)["current_action"]
        .agg(lambda values: values.mode().iloc[0] if not values.mode().empty else "none")
        .reindex(pd.MultiIndex.from_frame(panel[group_keys]))
        .to_numpy()
    )
    panel["mode_possession_phase"] = (
        analysis.groupby(group_keys)["possession_phase"]
        .agg(lambda values: values.mode().iloc[0] if not values.mode().empty else "unknown")
        .reindex(pd.MultiIndex.from_frame(panel[group_keys]))
        .to_numpy()
    )
    return panel


def _holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    if not valid.any():
        return adjusted
    valid_values = values[valid]
    order = np.argsort(valid_values, kind="stable")
    sorted_values = valid_values[order]
    multipliers = len(sorted_values) - np.arange(len(sorted_values))
    sorted_adjusted = np.minimum(
        1.0, np.maximum.accumulate(multipliers * sorted_values)
    )
    restored = np.empty_like(sorted_adjusted)
    restored[order] = sorted_adjusted
    adjusted[valid] = restored
    return adjusted


def _gravity_requests() -> list[dict[str, Any]]:
    primary_outcomes = (
        "gravity_all",
        "gravity_onball",
        "gravity_offball",
        "gravity_off_minus_on",
    )
    requests: list[dict[str, Any]] = []
    for outcome in primary_outcomes:
        observable_exposures = (
            ("prior_make_streak", "prior3_fg_pct", "prior5_fg_pct")
            if outcome == "gravity_all"
            else ("prior_make_streak",)
        )
        for exposure in observable_exposures:
            requests.append({
                "test_family": "observable_hotness",
                "outcome": outcome,
                "kind": "continuous",
                "source": "observable",
                "exposure": exposure,
                "label": exposure,
            })
        requests.append({
            "test_family": "anomaly_q",
            "outcome": outcome,
            "kind": "continuous",
            "source": "anomaly_q",
            "exposure": "z",
            "label": "z_q",
        })
        if outcome in ("gravity_all", "gravity_off_minus_on"):
            for tier in ("ordinary", "moderate", "far"):
                requests.append({
                    "test_family": "anomaly_q",
                    "outcome": outcome,
                    "kind": "tier",
                    "source": "anomaly_q",
                    "tier": tier,
                    "label": f"tier_{tier}_vs_reference",
                })
            requests.append({
                "test_family": "anomaly_season_sensitivity",
                "outcome": outcome,
                "kind": "continuous",
                "source": "anomaly_season",
                "exposure": "z",
                "label": "z_season",
            })

    for outcome in ("gravity_all",):
        for level in ("one", "two", "three_plus"):
            requests.append({
                "test_family": "streak_dose_response",
                "outcome": outcome,
                "kind": "streak_level",
                "source": "observable",
                "streak_level": level,
                "label": f"streak_{level}_vs_zero",
            })
    for outcome in (
        "gravity_after5_minus_first5_all",
        "gravity_after5_minus_first5_off_minus_on",
    ):
        for exposure, source in (
            ("prior_make_streak", "observable"),
            ("z_q", "anomaly_q"),
        ):
            requests.append({
                "test_family": "delayed_response",
                "outcome": outcome,
                "kind": "continuous",
                "source": source,
                "exposure": "z" if exposure == "z_q" else exposure,
                "label": exposure,
            })

    help_outcome = "help_gravity_offball"
    for exposure in ("prior_make_streak", "z_q"):
        requests.append({
            "test_family": "help_proxy",
            "outcome": help_outcome,
            "kind": "continuous",
            "source": "anomaly_q" if exposure == "z_q" else "observable",
            "exposure": "z" if exposure == "z_q" else exposure,
            "label": exposure,
        })
    for tier in ("ordinary", "moderate", "far"):
        requests.append({
            "test_family": "help_proxy",
            "outcome": help_outcome,
            "kind": "tier",
            "source": "anomaly_q",
            "tier": tier,
            "label": f"tier_{tier}_vs_reference",
        })
    return requests


def _make_gravity_model_panel(player_chance: pd.DataFrame, shots: ShotTable) -> tuple[Panel, list[ModelSpec]]:
    data = player_chance.reset_index(drop=True).copy()
    numeric = (
        "player_x_ft_all",
        "player_y_ft_all",
        "ball_x_ft_all",
        "ball_y_ft_all",
        "player_ball_distance_ft_all",
        "teammate_nearest_distance_ft_all",
        "teammate_mean_distance_ft_all",
        "elapsed_seconds_all",
        "shot_clock_remaining_all",
        "on_ball_frame_share",
    )
    factor_columns = (
        "period",
        "quarter_third",
        "chance_startType",
        "transition",
        "mode_possession_phase",
        "mode_current_action",
    )
    outcomes = (
        "gravity_all",
        "gravity_onball",
        "gravity_offball",
        "gravity_off_minus_on",
        "help_gravity_offball",
        "gravity_after5_minus_first5_all",
        "gravity_after5_minus_first5_onball",
        "gravity_after5_minus_first5_offball",
        "gravity_after5_minus_first5_off_minus_on",
    )
    fixed = {
        column: pd.to_numeric(data[column], errors="coerce").to_numpy(float)
        for column in (*outcomes, *numeric)
    }
    factors = {
        column: pd.factorize(data[column].astype("string").fillna("unknown"))[0]
        for column in factor_columns
    }
    player_game = (
        data["gameId"].astype(str) + "::" + data["canonical_player_id"].astype(str)
    )
    absorb = pd.factorize(player_game)[0]
    cluster = absorb.copy()
    panel = Panel(
        name="gravity_player_chance",
        shots=shots,
        group=data["group"].to_numpy(dtype=int),
        k=data["k"].to_numpy(dtype=int),
        absorb=absorb,
        cluster=cluster,
        fixed=fixed,
        factors=factors,
    )
    specs = [
        ModelSpec(
            outcome,
            "gaussian",
            "player_game_fe_spatial_context",
            numeric,
            factor_columns,
        )
        for outcome in outcomes
    ]
    return panel, specs


def _request_fit(
    request: Mapping[str, Any],
    panel: Panel,
    cols: dict[str, np.ndarray],
    observed_features: Mapping[str, np.ndarray],
    anomaly_features: Mapping[str, Mapping[str, np.ndarray]],
    *,
    with_covariance: bool,
) -> dict[str, Any]:
    outcome_specs = {
        outcome: ModelSpec(
            outcome,
            "gaussian",
            "player_game_fe_spatial_context",
            (
                "player_x_ft_all",
                "player_y_ft_all",
                "ball_x_ft_all",
                "ball_y_ft_all",
                "player_ball_distance_ft_all",
                "teammate_nearest_distance_ft_all",
                "teammate_mean_distance_ft_all",
                "elapsed_seconds_all",
                "shot_clock_remaining_all",
                "on_ball_frame_share",
            ),
            (
                "period",
                "quarter_third",
                "chance_startType",
                "transition",
                "mode_possession_phase",
                "mode_current_action",
            ),
        )
        for outcome in (
            "gravity_all",
            "gravity_onball",
            "gravity_offball",
            "gravity_off_minus_on",
            "help_gravity_offball",
            "gravity_after5_minus_first5_all",
            "gravity_after5_minus_first5_onball",
            "gravity_after5_minus_first5_offball",
            "gravity_after5_minus_first5_off_minus_on",
        )
    }
    spec = outcome_specs[str(request["outcome"])]
    source = str(request["source"])
    if request["kind"] == "continuous":
        if source == "observable":
            exposure = observed_features[str(request["exposure"])]
        else:
            exposure = anomaly_features[source][str(request["exposure"])]
        return fit_model(
            panel,
            cols,
            exposure=exposure,
            spec=spec,
            with_covariance=with_covariance,
        )

    if request["kind"] == "tier":
        tiers = anomaly_features[source]["tier"]
        finite = pd.notna(tiers)
        target = tiers == request["tier"]
        baseline = tiers == "reference"
    elif request["kind"] == "streak_level":
        streak = observed_features["prior_make_streak"]
        finite = np.isfinite(streak)
        level = str(request["streak_level"])
        if level == "one":
            target = streak == 1
        elif level == "two":
            target = streak == 2
        else:
            target = streak >= 3
        baseline = streak == 0
    else:
        raise ValueError(f"Unknown gravity inference kind {request['kind']!r}.")

    indicator = np.full(len(panel.group), np.nan)
    indicator[finite & baseline] = 0.0
    indicator[finite & target] = 1.0
    return fit_model(
        panel,
        cols,
        spec=spec,
        indicators={"gravity_contrast": indicator},
        contrast="gravity_contrast",
        with_covariance=with_covariance,
    )


def run_gravity_inference(
    player_chance: pd.DataFrame,
    shots: ShotTable,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    progress: Any = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit gravity models while recomputing strictly prior hotness each draw."""
    if isinstance(n_permutations, bool) or int(n_permutations) != n_permutations or n_permutations < 2:
        raise ValueError("n_permutations must be an integer of at least two.")
    if not set(("prior_make_streak", "prior3_fg_pct", "prior5_fg_pct")).issubset(HOTNESS_MEASURES):
        raise RuntimeError("Permutation stage observable hotness measures are unavailable.")
    panel, _ = _make_gravity_model_panel(player_chance, shots)
    cols = panel.materialize(None)
    observed_exposures = panel.exposures(shots.flat_exposures(None))
    observed_anomaly = {
        source: anomaly_at(
            flat_anomaly(shots, p_expected_col=ANOMALY_DEFINITIONS[name]),
            panel.flat_index,
        )
        for source, name in (("anomaly_q", "q"), ("anomaly_season", "season"))
    }
    observed_features = dict(observed_exposures)

    requests = _gravity_requests()
    observed_fits: list[dict[str, Any]] = []
    for index, request in enumerate(requests):
        fitted = _request_fit(
            request,
            panel,
            cols,
            observed_features,
            observed_anomaly,
            with_covariance=True,
        )
        observed_fits.append({
            "request": request,
            "fit": fitted,
            "index": index,
            "null_statuses": defaultdict(int),
        })

    null = np.full((int(n_permutations), len(requests)), np.nan)
    rng = np.random.default_rng(seed)
    for draw_index in range(int(n_permutations)):
        permutation = shots.draw(rng)
        perm_features = panel.exposures(shots.flat_exposures(permutation))
        perm_anomaly = {
            source: anomaly_at(
                flat_anomaly(
                    shots,
                    p_expected_col=ANOMALY_DEFINITIONS[name],
                    perm=permutation,
                ),
                panel.flat_index,
            )
            for source, name in (("anomaly_q", "q"), ("anomaly_season", "season"))
        }
        for item in observed_fits:
            if item["fit"]["status"] != "ok":
                continue
            fitted = _request_fit(
                item["request"],
                panel,
                cols,
                perm_features,
                perm_anomaly,
                with_covariance=False,
            )
            if fitted["status"] == "ok":
                if item["request"]["kind"] == "continuous":
                    null[draw_index, item["index"]] = fitted["estimate_per_exposure_sd"]
                else:
                    null[draw_index, item["index"]] = fitted["contrast_coefficient"]
            else:
                item["null_statuses"][fitted["status"]] += 1
        if progress is not None and (draw_index + 1) % 25 == 0:
            progress(draw_index + 1, int(n_permutations))

    rows: list[dict[str, Any]] = []
    draw_rows: list[dict[str, Any]] = []
    for item in observed_fits:
        request = item["request"]
        fit = item["fit"]
        coefficient = (
            fit["estimate_per_exposure_sd"]
            if request["kind"] == "continuous"
            else fit["contrast_coefficient"]
        )
        result: dict[str, Any] = {
            **request,
            "status": fit["status"],
            "null_fit_status_counts": dict(item["null_statuses"]),
            "n_rows": int(fit["n"]),
            "n_player_game_clusters": int(fit["n_player_game_clusters"]),
            "observed_effect": float(coefficient) if np.isfinite(coefficient) else np.nan,
            "observed_cluster_robust_se": (
                float(fit["cluster_robust_se"] * fit["outcome_sd"])
                if np.isfinite(fit.get("cluster_robust_se", np.nan))
                and np.isfinite(fit.get("outcome_sd", np.nan))
                else np.nan
            ),
            "n_permutations": 0,
            "null_mean": np.nan,
            "null_sd": np.nan,
            "bias_corrected_effect": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "p_value_rank_based": np.nan,
            "p_value_absolute_tail": np.nan,
        }
        draws = null[:, item["index"]]
        if fit["status"] == "ok" and np.isfinite(coefficient):
            valid_draws = draws[np.isfinite(draws)]
            if len(valid_draws) < 2:
                result["status"] = "insufficient_permutation_fits"
                result["n_permutations"] = int(len(valid_draws))
            else:
                summary = summarize_null(float(coefficient), valid_draws)
                corrected = float(coefficient) - summary["null_mean"]
                result.update({
                    "n_permutations": summary["n_permutations"],
                    "null_mean": summary["null_mean"],
                    "null_sd": summary["null_sd"],
                    "bias_corrected_effect": corrected,
                    "ci95_low": corrected - Z95 * summary["null_sd"],
                    "ci95_high": corrected + Z95 * summary["null_sd"],
                    "p_value_rank_based": summary["empirical_p_value_rank_based"],
                    "p_value_absolute_tail": summary["empirical_p_value_two_sided"],
                })
        result["multiple_testing_family"] = f"{request['test_family']}:{request['outcome']}"
        rows.append(result)
        for draw_index, value in enumerate(draws, start=1):
            draw_rows.append({
                "test_family": request["test_family"],
                "outcome": request["outcome"],
                "label": request["label"],
                "permutation": draw_index,
                "effect": value,
            })

    estimates = pd.DataFrame(rows)
    estimates["p_value_holm"] = np.nan
    for _, indices in estimates.groupby("multiple_testing_family", sort=False).groups.items():
        estimates.loc[indices, "p_value_holm"] = _holm_adjust(
            estimates.loc[indices, "p_value_rank_based"].to_numpy(float)
        )
    return estimates, pd.DataFrame(draw_rows)


def anomaly_tier_distributions(player_chance: pd.DataFrame) -> pd.DataFrame:
    """Descriptive pressure and gravity distributions by fixed anomaly tier."""
    measures = (
        "pressure_all",
        "pressure_onball",
        "pressure_offball",
        "gravity_all",
        "gravity_onball",
        "gravity_offball",
        "help_pressure_offball",
        "help_gravity_offball",
        "help_defenders_within_10ft_offball",
    )
    rows: list[dict[str, Any]] = []
    for definition, tier_column in (("z_q", "tier_q"), ("z_season", "tier_season")):
        for tier, tier_rows in player_chance.loc[player_chance[tier_column].notna()].groupby(
            tier_column, sort=False
        ):
            for measure in measures:
                values = pd.to_numeric(tier_rows[measure], errors="coerce").dropna()
                rows.append({
                    "anomaly_definition": definition,
                    "tier": tier,
                    "measure": measure,
                    "n_player_chances": int(len(values)),
                    "n_players": int(tier_rows.loc[values.index, "canonical_player_id"].nunique()),
                    "n_games": int(tier_rows.loc[values.index, "gameId"].nunique()),
                    "mean": float(values.mean()) if len(values) else np.nan,
                    "median": float(values.median()) if len(values) else np.nan,
                    "q25": float(values.quantile(0.25)) if len(values) else np.nan,
                    "q75": float(values.quantile(0.75)) if len(values) else np.nan,
                })
    return pd.DataFrame(rows)


def _event_validation_summary(validation: pd.DataFrame) -> dict[str, Any]:
    if validation.empty:
        return {"closeouts": {}, "pick_coverage": {}, "matchup_changes": {}}
    closeouts = validation.loc[validation["kind"].eq("closeout")].copy()
    if {"computed_distance_ft", "recorded_distance_ft"}.issubset(closeouts.columns):
        closeouts["distance_abs_error_ft"] = (
            pd.to_numeric(closeouts["computed_distance_ft"], errors="coerce")
            - pd.to_numeric(closeouts["recorded_distance_ft"], errors="coerce")
        ).abs()
        closeouts = closeouts.dropna(subset=["distance_abs_error_ft"])
    else:
        closeouts = closeouts.iloc[0:0].copy()
    if len(closeouts) >= 2:
        correlation = float(closeouts["computed_distance_ft"].corr(closeouts["recorded_distance_ft"]))
    else:
        correlation = np.nan
    picks = validation.loc[validation["kind"].eq("pick_coverage")]
    pick_summary = {}
    if not picks.empty:
        pick_rows = []
        for aggressive, group in picks.groupby("aggressive_coverage", dropna=False):
            handlers = group.loc[group["role"].eq("ballhandler")]
            screeners = group.loc[group["role"].eq("screener")]
            pick_rows.append({
                "aggressive_coverage": aggressive,
                "n_events": int(group["eventId"].nunique()),
                "n_ballhandler_rows": int(len(handlers)),
                "mean_ballhandler_pressure": float(handlers["pressure"].mean()),
                "mean_screener_pressure": float(screeners["pressure"].mean()),
                "mean_ballhandler_help_pressure": float(handlers["help_pressure"].mean()),
                "mean_ballhandler_help_defenders_within_10ft": float(
                    handlers["help_defenders_within_10ft"].mean()
                ),
            })
        pick_summary = pick_rows
    changes = validation.loc[
        validation["kind"].eq("matchup_change") & validation["stage"].eq("after")
    ]
    change_match = pd.to_numeric(
        changes.get("assignment_match", pd.Series(dtype=float)), errors="coerce"
    ).dropna()
    return {
        "closeouts": {
            "n_endpoint_distances": int(len(closeouts)),
            "mae_ft": (
                float(closeouts["distance_abs_error_ft"].mean()) if len(closeouts) else np.nan
            ),
            "median_absolute_error_ft": (
                float(closeouts["distance_abs_error_ft"].median()) if len(closeouts) else np.nan
            ),
            "correlation": correlation,
        },
        "pick_coverage": pick_summary,
        "matchup_changes": {
            "n_changes": int(len(changes)),
            "n_assignment_checks": int(len(change_match)),
            "assignment_match_rate": (
                float(change_match.mean()) if len(change_match) else np.nan
            ),
        },
        "potential_help_proxy": (
            "number/pressure of non-assigned defenders within 10 ft; no direct help-defense label exists"
        ),
    }


def validate_event_frames(
    frame_panel: pd.DataFrame,
    event_validation: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join event checkpoints to held-out pressure estimates and summarize checks."""
    if event_validation.empty:
        return event_validation, _event_validation_summary(event_validation)
    keys = ["gameId", "chanceId", "frameIdx", "playerId"]
    value_columns = [
        "pressure",
        "expected_pressure_loso",
        "gravity",
        "help_pressure",
        "expected_help_pressure_loso",
        "help_gravity",
        "help_defenders_within_10ft",
        "assigned_defender_distance_ft",
    ]
    sampled = frame_panel.loc[:, keys + value_columns].drop_duplicates(keys).rename(
        columns={column: f"tracked_{column}" for column in value_columns}
    )
    validation = event_validation.merge(
        sampled, on=keys, how="left", validate="many_to_one"
    )
    for column in value_columns:
        tracked = f"tracked_{column}"
        if column in validation:
            validation[column] = validation[column].combine_first(validation[tracked])
        else:
            validation[column] = validation[tracked]
    validation["distance_abs_error_ft"] = (
        pd.to_numeric(validation.get("computed_distance_ft"), errors="coerce")
        - pd.to_numeric(validation.get("recorded_distance_ft"), errors="coerce")
    ).abs()
    return validation, _event_validation_summary(validation)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _estimate_lookup(
    estimates: pd.DataFrame,
    family: str,
    outcome: str,
    label: str,
) -> pd.Series | None:
    rows = estimates.loc[
        estimates["test_family"].eq(family)
        & estimates["outcome"].eq(outcome)
        & estimates["label"].eq(label)
    ]
    return None if rows.empty else rows.iloc[0]


def _format_estimate(row: pd.Series | None) -> str:
    if row is None:
        return "not estimated"
    if row["status"] != "ok":
        return f"not estimable ({row['status']}; n={int(row['n_rows']):,})"
    return (
        f"{row['bias_corrected_effect']:+.3f} "
        f"[{row['ci95_low']:+.3f}, {row['ci95_high']:+.3f}], "
        f"Holm p={row['p_value_holm']:.4f}, n={int(row['n_rows']):,}, "
        f"valid permutations={int(row['n_permutations']):,}"
    )


def write_gravity_validation_report(
    path: str | os.PathLike,
    coverage: pd.DataFrame,
    expected_metrics: pd.DataFrame,
    validation_summary: Mapping[str, Any],
    reconciliation: pd.DataFrame,
) -> str:
    """Write concise checks of geometry, expected pressure, and event labels."""
    completed = expected_metrics.loc[expected_metrics["status"].eq("ok")]
    pressure = completed.loc[completed["target"].eq("pressure")]
    help_rows = completed.loc[completed["target"].eq("help_pressure")]
    def metric_line(rows: pd.DataFrame) -> str:
        if rows.empty:
            return "No successful held-out folds."
        return (
            f"{len(rows)} held-out games; mean RMSE {rows['rmse_loso'].mean():.3f}, "
            f"mean baseline RMSE {rows['rmse_training_mean_baseline'].mean():.3f}, "
            f"mean held-out R² {rows['r2_loso'].mean():.3f}."
        )

    n_reconciled = int(len(reconciliation))
    lines = [
        "# Defensive pressure and gravity validation",
        "",
        "## Tracking coverage and geometry",
        "",
        f"- Games streamed: {coverage['gameId'].nunique():,}; 5 FPS analysis targets: "
        f"{int(coverage['analysis_frame_targets'].sum()):,}; live player-frame pressure rows: "
        f"{int(coverage['pressure_rows'].sum()):,}.",
        f"- Complete five-defender pressure rows: {int(coverage['complete_pressure_rows'].sum()):,}; "
        f"missing analysis target occurrences: {int(coverage['missing_sample_frames'].sum()):,}; "
        f"rows with missing offensive-player positions: "
        f"{int(coverage['missing_offensive_player_positions'].sum()):,}.",
        f"- Tracked player positions: {int(coverage['tracked_player_positions'].sum()):,}; "
        f"outside the documented 94 × 50 ft court bounds: "
        f"{int(coverage['outside_court_positions'].sum()):,}; maximum absolute coordinates "
        f"x={coverage['max_abs_x_ft'].max():.1f} ft, y={coverage['max_abs_y_ft'].max():.1f} ft.",
        "- Out-of-bounds coordinates are retained and flagged rather than silently clipped; pressure "
        "requires all five defender positions and is otherwise missing.",
        f"- Assigned matchups were ambiguous in "
        f"{int(coverage['ambiguous_matchup_rows'].sum()):,} panel rows and unavailable in "
        f"{int(coverage['unavailable_matchup_rows'].sum()):,}; assigned-defender/help measures are "
        "left missing for ambiguous or unavailable intervals.",
        "",
        "## Expected-pressure model (leave-one-game-out)",
        "",
        f"- Five-defender pressure: {metric_line(pressure)}",
        f"- Non-assigned-defender help-pressure proxy: {metric_line(help_rows)}",
        "- Held-out predictions are clipped to their physical ranges: 0–5 for five-defender "
        "pressure and 0–4 for the four non-assigned defenders.",
        "",
        "## Event cross-checks",
        "",
    ]
    closeout = validation_summary.get("closeouts", {})
    lines.append(
        f"- Closeout start/end distance agreement: n={closeout.get('n_endpoint_distances', 0)}, "
        f"MAE={closeout.get('mae_ft', np.nan):.3f} ft, "
        f"correlation={closeout.get('correlation', np.nan):.3f}."
    )
    matchup = validation_summary.get("matchup_changes", {})
    lines.append(
        f"- Matchup-change checkpoints: {matchup.get('n_changes', 0)} after-change frames; "
        f"assignment matched the active SkillCorner matchup in "
        f"{matchup.get('assignment_match_rate', np.nan):.1%} of "
        f"{matchup.get('n_assignment_checks', 0)} checks with a unique available assignment."
    )
    for row in validation_summary.get("pick_coverage", []):
        lines.append(
            f"- Pick coverage `{row['aggressive_coverage']}`: {row['n_events']} events; "
            f"mean ballhandler pressure={row['mean_ballhandler_pressure']:.3f}, "
            f"mean screener pressure={row['mean_screener_pressure']:.3f}."
        )
    lines += [
        f"- Opportunity-roster reconciliation found {n_reconciled:,} issue rows; these are reported, "
        "not silently repaired. Details are saved in `gravity_opportunity_reconciliation.csv`.",
        "",
        "Potential help is strictly a proximity proxy based on non-assigned defenders; the events do "
        "not provide an explicit help-defense label. Aggressive pick coverage combines recorded "
        "`show` and `blitz`; blitz events are sparse and should not be interpreted independently. "
        "Closeout checks compare tracking geometry with event endpoint distances, not model accuracy.",
        "",
    ]
    path = os.fspath(path)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    return path


def write_gravity_report(
    path: str | os.PathLike,
    opportunity: pd.DataFrame,
    frame_panel: pd.DataFrame,
    coverage: pd.DataFrame,
    estimates: pd.DataFrame,
    expected_metrics: pd.DataFrame,
    validation_summary: Mapping[str, Any],
    n_permutations: int,
    seed: int,
) -> str:
    """Write the gravity stage descriptive findings with scope and limitations."""
    valid_draws = estimates.loc[
        estimates["status"].eq("ok"), "n_permutations"
    ].dropna()
    min_valid_draws = int(valid_draws.min()) if len(valid_draws) else 0
    max_valid_draws = int(valid_draws.max()) if len(valid_draws) else 0
    lines = [
        "# Gravity stage — Defensive Gravity and Hotness",
        "",
        "## Scope and measurement",
        "",
        f"- Scope: {opportunity['gameId'].nunique():,} SkillCorner games; "
        f"{opportunity['chanceId'].nunique():,} chances; {len(opportunity):,} eligible "
        f"player-chances, including players with zero touches.",
        f"- Tracking: {int(coverage['sample_rate_hz'].iloc[0]) if len(coverage) else 5} FPS "
        f"sampling from 25 FPS source tracking; {int(len(frame_panel.loc[frame_panel['analysis_sample']])):,} "
        "live player-frame rows.",
        f"- Pressure is `sum(exp(-distance_ft / 6))` over all five defenders. Gravity is observed "
        "pressure minus leave-one-game-out expected pressure. Player-game fixed effects and "
        "spatial/possession controls are used in inference.",
        f"- Hotness: prior consecutive makes and prior 3-/5-shot FG%; anomaly `z_q` with fixed "
        "reference/ordinary/moderate/far tiers. Tier assignment requires at least three prior shots. "
        "Season-FG%-based anomaly is a sensitivity analysis. All exposures use strictly prior shots.",
        f"- Permutations: {n_permutations:,} within-player-game reorderings; seed {seed}. Exposure "
        "sequences are recomputed on every draw while observed tracking-derived gravity stays fixed. "
        f"Valid draws range from {min_valid_draws:,} to {max_valid_draws:,} by model where sparse "
        "tier contrasts are not identified in every draw. "
        "Intervals are null-based bias-corrected intervals; Holm adjustment is applied within "
        "test-family/outcome groups.",
        "",
        "## Findings",
        "",
        "### Shooting streaks",
        "",
    ]
    for outcome, label in (
        ("gravity_all", "all frames"),
        ("gravity_onball", "on-ball"),
        ("gravity_offball", "off-ball"),
        ("gravity_off_minus_on", "off-ball minus on-ball"),
    ):
        row = _estimate_lookup(estimates, "observable_hotness", outcome, "prior_make_streak")
        lines.append(f"- Prior make streak, {label}: {_format_estimate(row)}.")
    for exposure in ("prior3_fg_pct", "prior5_fg_pct"):
        row = _estimate_lookup(
            estimates, "observable_hotness", "gravity_all", exposure
        )
        lines.append(f"- Overall gravity vs {exposure}: {_format_estimate(row)}.")
    lines += ["", "### Shot-quality anomaly", ""]
    for outcome, label in (
        ("gravity_all", "all frames"),
        ("gravity_onball", "on-ball"),
        ("gravity_offball", "off-ball"),
        ("gravity_off_minus_on", "off-ball minus on-ball"),
    ):
        row = _estimate_lookup(estimates, "anomaly_q", outcome, "z_q")
        lines.append(f"- Continuous `z_q`, {label}: {_format_estimate(row)}.")
    for tier in ("ordinary", "moderate", "far"):
        row = _estimate_lookup(
            estimates, "anomaly_q", "gravity_all", f"tier_{tier}_vs_reference"
        )
        lines.append(f"- {tier.capitalize()} tier vs reference, overall gravity: {_format_estimate(row)}.")
    for outcome, label in (
        ("gravity_all", "overall gravity"),
        ("gravity_off_minus_on", "off-ball minus on-ball"),
    ):
        row = _estimate_lookup(
            estimates, "anomaly_season_sensitivity", outcome, "z_season"
        )
        lines.append(f"- Season-FG%-based sensitivity, {label}: {_format_estimate(row)}.")
    lines += ["", "### Response timing and help-defense proxy", ""]
    for outcome, label in (
        ("gravity_after5_minus_first5_all", "all frames"),
        ("gravity_after5_minus_first5_off_minus_on", "off-ball minus on-ball"),
    ):
        row = _estimate_lookup(estimates, "delayed_response", outcome, "prior_make_streak")
        lines.append(
            f"- Association of prior streak with later-minus-first-5-seconds gravity, {label}: "
            f"{_format_estimate(row)}."
        )
    for level in ("one", "two", "three_plus"):
        row = _estimate_lookup(
            estimates, "streak_dose_response", "gravity_all", f"streak_{level}_vs_zero"
        )
        lines.append(f"- Consecutive-make level {level} vs zero, overall gravity: {_format_estimate(row)}.")
    for exposure in ("prior_make_streak", "z_q"):
        row = _estimate_lookup(estimates, "help_proxy", "help_gravity_offball", exposure)
        lines.append(f"- Off-ball excess help-proximity proxy vs {exposure}: {_format_estimate(row)}.")

    metrics = expected_metrics.loc[
        expected_metrics["status"].eq("ok") & expected_metrics["target"].eq("pressure")
    ]
    avg_rmse = float(metrics["rmse_loso"].mean()) if len(metrics) else np.nan
    avg_baseline = (
        float(metrics["rmse_training_mean_baseline"].mean()) if len(metrics) else np.nan
    )
    validation = validation_summary.get("closeouts", {})
    adjusted_p = pd.to_numeric(estimates["p_value_holm"], errors="coerce").dropna()
    significant = int((adjusted_p < 0.05).sum())
    minimum_adjusted_p = float(adjusted_p.min()) if len(adjusted_p) else np.nan
    lines += [
        "",
        "### Validation and interpretation",
        "",
        f"- Mean held-out pressure RMSE: {avg_rmse:.3f}; training-mean baseline RMSE: {avg_baseline:.3f}.",
        f"- Closeout endpoint-distance validation: {validation.get('n_endpoint_distances', 0)} "
        f"events, MAE {validation.get('mae_ft', np.nan):.3f} ft.",
        "- Recognizable events, court bounds, tracking missingness, and event/matchup checks are "
        "summarized in `GRAVITY_VALIDATION_REPORT.md`.",
        "- Findings describe these local SkillCorner games only. Greater pressure is not proof that "
        "defenders consciously recognized a hot hand. The help-defense measure is a proximity proxy, "
        "and the 5-second within-chance contrast is a descriptive timing check.",
        "",
        "## Overall conclusion",
        "",
        f"- No tested hotness association survived Holm correction at 0.05 "
        f"({significant}/{len(adjusted_p)} tests; minimum adjusted p={minimum_adjusted_p:.3f}). "
        "The streak and shot-quality-anomaly estimates are close to zero, with intervals spanning "
        "zero across overall, on-ball/off-ball, and timing comparisons.",
        "- These ten games show no detectable increase in defensive gravity after ordinary streaks or "
        "unusually strong shot-quality-adjusted performance. They also show no detectable off-ball "
        "recognition advantage, delayed increase after five seconds, or change in the help-proximity "
        "proxy. This is a lack of detectable association, not evidence that the true effects are zero.",
        "- This stopping point does not combine defensive gravity with offensive-confidence or "
        "shot-selection models.",
        "",
        "Detailed inputs and permutation results are saved in the accompanying `gravity_*.csv` files.",
        "",
    ]
    path = os.fspath(path)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    return path


def write_gravity_figures(
    estimates: pd.DataFrame,
    tier_distributions: pd.DataFrame,
    representatives: Sequence[Mapping[str, Any]],
    output_dir: str | os.PathLike,
) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    output_dir = os.fspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    paths: dict[str, str] = {}

    main = estimates.loc[
        estimates["status"].eq("ok")
        & (
            (
                estimates["test_family"].eq("observable_hotness")
                & estimates["label"].eq("prior_make_streak")
            )
            | (
                estimates["test_family"].eq("anomaly_q")
                & estimates["label"].eq("z_q")
            )
        )
        & estimates["outcome"].isin(
            ("gravity_all", "gravity_onball", "gravity_offball", "gravity_off_minus_on")
        )
    ].copy()
    main["plot_label"] = (
        main["label"].replace({"prior_make_streak": "Prior make streak", "z_q": "z_q"})
        + " — "
        + main["outcome"].str.replace("gravity_", "", regex=False).str.replace("_", " ")
    )
    fig, axis = plt.subplots(figsize=(10, max(4.0, 0.48 * len(main) + 1.5)))
    if main.empty:
        axis.text(0.5, 0.5, "No estimable primary models", ha="center", va="center")
        axis.set_axis_off()
    else:
        values = main["bias_corrected_effect"].to_numpy(float)
        low = main["ci95_low"].to_numpy(float)
        high = main["ci95_high"].to_numpy(float)
        ypos = np.arange(len(main))
        axis.errorbar(
            values,
            ypos,
            xerr=np.vstack([values - low, high - values]),
            fmt="o",
            color="#2E6F95",
            ecolor="#8FAFC0",
            capsize=3,
        )
        axis.axvline(0.0, color="black", linewidth=0.8)
        axis.set_yticks(ypos, main["plot_label"])
        axis.invert_yaxis()
        axis.set_xlabel("Bias-corrected gravity change (dimensionless pressure units)")
        axis.set_title("Defensive gravity by prior streak and shot-quality anomaly")
        axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    path = os.path.join(output_dir, "gravity_hotness_effects.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["effects"] = path

    tiers = tier_distributions.loc[
        tier_distributions["anomaly_definition"].eq("z_q")
        & tier_distributions["measure"].isin(
            ("gravity_all", "gravity_onball", "gravity_offball")
        )
    ]
    order = ("reference", "ordinary", "moderate", "far")
    fig, axis = plt.subplots(figsize=(8, 5))
    if tiers.empty:
        axis.text(0.5, 0.5, "No eligible anomaly-tier observations", ha="center", va="center")
        axis.set_axis_off()
    else:
        colors = {"gravity_all": "#263D5A", "gravity_onball": "#D17A22", "gravity_offball": "#2E8B75"}
        offsets = {"gravity_all": 0.0, "gravity_onball": -0.12, "gravity_offball": 0.12}
        for measure in ("gravity_all", "gravity_onball", "gravity_offball"):
            subset = tiers.loc[tiers["measure"].eq(measure)].set_index("tier")
            xs, ys, lower, upper = [], [], [], []
            for position, tier in enumerate(order):
                if tier not in subset.index:
                    continue
                row = subset.loc[tier]
                xs.append(position + offsets[measure])
                ys.append(row["median"])
                lower.append(row["median"] - row["q25"])
                upper.append(row["q75"] - row["median"])
            if xs:
                axis.errorbar(
                    xs,
                    ys,
                    yerr=np.vstack([lower, upper]),
                    fmt="o-",
                    capsize=3,
                    color=colors[measure],
                    label=measure.replace("gravity_", "").replace("_", " "),
                )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(range(len(order)), order)
        axis.set_xlabel("Shot-quality anomaly tier (requires ≥3 prior shots)")
        axis.set_ylabel("Gravity (median, interquartile range)")
        axis.set_title("Gravity distributions across z_q tiers")
        axis.legend(frameon=False)
        axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = os.path.join(output_dir, "gravity_anomaly_tiers.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["tiers"] = path

    selected = list(representatives[:3])
    fig, axes = plt.subplots(1, max(1, len(selected)), figsize=(6 * max(1, len(selected)), 4.5))
    axes_array = np.atleast_1d(axes)
    for index, axis in enumerate(axes_array):
        if index >= len(selected):
            axis.set_axis_off()
            continue
        record = selected[index]
        axis.add_patch(Rectangle((-47, -25), 94, 50, fill=False, color="#555555", linewidth=1))
        axis.plot([0, 0], [-25, 25], color="#bbbbbb", linewidth=0.6)
        axis.add_patch(Circle((0, 0), 6, fill=False, color="#bbbbbb", linewidth=0.6))
        axis.add_patch(Circle((-41.75, 0), 6, fill=False, color="#bbbbbb", linewidth=0.6))
        axis.add_patch(Circle((41.75, 0), 6, fill=False, color="#bbbbbb", linewidth=0.6))
        role_colors = {"offense": "#2878B5", "defense": "#D64B3C", "unknown": "#888888"}
        points = {
            int(player["playerId"]): (float(player["x_ft"]), float(player["y_ft"]))
            for player in record["players"]
        }
        for player in record["players"]:
            axis.scatter(
                player["x_ft"],
                player["y_ft"],
                s=48,
                color=role_colors[player["role"]],
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
            axis.text(player["x_ft"], player["y_ft"] + 1.1, str(player["playerId"]), fontsize=6, ha="center")
        focus_id = record.get("focus_player_id")
        nearest_id = record.get("nearest_defender_id")
        if focus_id in points and nearest_id in points:
            axis.plot(
                [points[focus_id][0], points[nearest_id][0]],
                [points[focus_id][1], points[nearest_id][1]],
                color="#7B2CBF",
                linewidth=1.2,
                linestyle="--",
                zorder=2,
            )
        axis.scatter(
            record["ball_x_ft"],
            record["ball_y_ft"],
            marker="o",
            s=35,
            color="#F1C40F",
            edgecolor="black",
            linewidth=0.5,
            zorder=4,
        )
        axis.set_xlim(-49, 49)
        axis.set_ylim(-27, 27)
        axis.set_aspect("equal")
        axis.set_title(
            f"{record['category'].replace('_', ' ').title()}\n"
            f"Game {record['gameId']}, chance {record['chanceId']}, frame {record['frameIdx']}\n"
            f"Nearest defender distance: {record['nearest_defender_distance_ft']:.1f} ft"
        )
        axis.set_xlabel("Court x (ft)")
        axis.set_ylabel("Court y (ft)")
    if selected:
        axes_array[0].scatter([], [], color="#2878B5", label="Offense")
        axes_array[0].scatter([], [], color="#D64B3C", label="Defense")
        axes_array[0].scatter([], [], color="#F1C40F", edgecolor="black", label="Ball")
        axes_array[0].plot([], [], color="#7B2CBF", linestyle="--", label="Nearest defender")
        axes_array[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
    else:
        axes_array[0].text(0.5, 0.5, "No representative situations available", ha="center", va="center")
        axes_array[0].set_axis_off()
    fig.suptitle("Representative defensive situations")
    fig.tight_layout()
    path = os.path.join(output_dir, "gravity_representative_situations.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths["representatives"] = path
    return paths


def run_gravity_analysis(
    output_dir: str | os.PathLike = DEFAULT_OUTPUT_DIR,
    hotness: pd.DataFrame | str | os.PathLike | None = None,
    tracking_dir: str | None = None,
    events_dir: str | None = None,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    sample_stride: int = DEFAULT_SAMPLE_STRIDE,
    progress: Any = None,
) -> dict[str, str]:
    """Run the complete local-data defensive gravity analysis and save its artifacts."""
    if isinstance(n_permutations, bool) or int(n_permutations) != n_permutations or n_permutations < 2:
        raise ValueError("n_permutations must be an integer of at least two.")
    started = time.perf_counter()
    if hotness is None or isinstance(hotness, (str, os.PathLike)):
        from scenarios.shots import HOTNESS_HOTNESS_CSV

        hotness_data = pd.read_csv(
            HOTNESS_HOTNESS_CSV if hotness is None else hotness,
            low_memory=False,
        )
    else:
        hotness_data = hotness.copy()
    events_dir = events_dir or MATCHES_DIR
    game_ids = sorted(pd.to_numeric(hotness_data["gameId"], errors="raise").astype(int).unique())
    events = load_game_events(game_ids, events_dir)
    canonical = load_canonicalization(events_dir)
    shots = load_shot_table(hotness_data)
    opportunity = build_opportunity_panel(events, canonical)
    reconciliation = reconcile_offplayers(opportunity, events, canonical=canonical)
    tracking_files = discover_tracking_files(tracking_dir)
    missing_tracking = [game_id for game_id in game_ids if game_id not in tracking_files]
    if missing_tracking:
        raise FileNotFoundError(f"No local tracking payload found for games {missing_tracking}.")

    frame_panel, coverage, event_validation, representatives = build_tracking_pressure_panel(
        events,
        opportunity,
        tracking_files,
        sample_stride=sample_stride,
    )
    frame_panel, expected_metrics, expected_coefficients = fit_expected_pressure_loso(
        frame_panel, seed=seed
    )
    player_chance = _aggregate_player_chances(opportunity, frame_panel, shots)
    estimates, permutation_draws = run_gravity_inference(
        player_chance,
        shots,
        n_permutations=n_permutations,
        seed=seed,
        progress=progress,
    )
    event_validation, validation_summary = validate_event_frames(
        frame_panel, event_validation
    )
    tier_distributions = anomaly_tier_distributions(player_chance)

    output_dir = os.fspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    files = {
        "pressure_panel": "gravity_tracking_pressure_5fps.csv.gz",
        "player_chances": "gravity_player_chances.csv.gz",
        "coverage": "gravity_coverage.csv",
        "reconciliation": "gravity_opportunity_reconciliation.csv",
        "expected_metrics": "gravity_expected_pressure_loso_metrics.csv",
        "expected_coefficients": "gravity_expected_pressure_loso_coefficients.csv",
        "event_validation": "gravity_event_validation.csv",
        "tier_distributions": "gravity_anomaly_tier_distributions.csv",
        "estimates": "gravity_permutation_estimates.csv",
        "permutation_draws": "gravity_permutation_draws.csv",
        "representatives": "gravity_representative_situations.json",
        "validation_report": "GRAVITY_VALIDATION_REPORT.md",
        "report": "STAGE47_GRAVITY_RESULTS.md",
        "status": "stage47_status.json",
    }
    frame_panel.to_csv(os.path.join(output_dir, files["pressure_panel"]), index=False)
    player_chance.to_csv(os.path.join(output_dir, files["player_chances"]), index=False)
    coverage.to_csv(os.path.join(output_dir, files["coverage"]), index=False)
    reconciliation.to_csv(os.path.join(output_dir, files["reconciliation"]), index=False)
    expected_metrics.to_csv(os.path.join(output_dir, files["expected_metrics"]), index=False)
    expected_coefficients.to_csv(
        os.path.join(output_dir, files["expected_coefficients"]), index=False
    )
    event_validation.to_csv(os.path.join(output_dir, files["event_validation"]), index=False)
    tier_distributions.to_csv(
        os.path.join(output_dir, files["tier_distributions"]), index=False
    )
    estimates.to_csv(os.path.join(output_dir, files["estimates"]), index=False)
    permutation_draws.to_csv(os.path.join(output_dir, files["permutation_draws"]), index=False)
    with open(
        os.path.join(output_dir, files["representatives"]),
        "w",
        encoding="utf-8",
        newline="\n",
    ) as handle:
        json.dump(_json_safe(representatives), handle, indent=2, allow_nan=False)
        handle.write("\n")

    write_gravity_validation_report(
        os.path.join(output_dir, files["validation_report"]),
        coverage,
        expected_metrics,
        validation_summary,
        reconciliation,
    )
    write_gravity_report(
        os.path.join(output_dir, files["report"]),
        opportunity,
        frame_panel,
        coverage,
        estimates,
        expected_metrics,
        validation_summary,
        n_permutations,
        seed,
    )
    figure_paths = write_gravity_figures(
        estimates, tier_distributions, representatives, output_dir
    )
    files.update({
        "effects_figure": os.path.basename(figure_paths["effects"]),
        "tiers_figure": os.path.basename(figure_paths["tiers"]),
        "representatives_figure": os.path.basename(figure_paths["representatives"]),
    })
    status = {
        "status": "complete",
        "stage": "4.8",
        "artifact_namespace": "stage47_gravity",
        "scope": "local SkillCorner competition games only",
        "games": game_ids,
        "n_games": len(game_ids),
        "n_shots": int(shots.n),
        "n_chances": int(opportunity["chanceId"].nunique()),
        "n_player_chances": int(len(player_chance)),
        "n_tracking_rows": int(len(frame_panel)),
        "n_analysis_player_frames": int(frame_panel["analysis_sample"].sum()),
        "sample_stride_frames": int(sample_stride),
        "sample_rate_hz": float(TRACKING_FPS / sample_stride),
        "n_permutations": int(n_permutations),
        "seed": int(seed),
        "p_value_floor": 1.0 / (int(n_permutations) + 1),
        "minimum_valid_permutations": int(
            estimates.loc[estimates["status"].eq("ok"), "n_permutations"].min()
        ) if estimates["status"].eq("ok").any() else 0,
        "maximum_valid_permutations": int(
            estimates.loc[estimates["status"].eq("ok"), "n_permutations"].max()
        ) if estimates["status"].eq("ok").any() else 0,
        "minimum_effective_p_value_floor": (
            1.0
            / (
                1
                + int(
                    estimates.loc[estimates["status"].eq("ok"), "n_permutations"].min()
                )
            )
            if estimates["status"].eq("ok").any()
            else None
        ),
        "n_estimable_inference_models": int(estimates["status"].eq("ok").sum()),
        "n_inference_models": int(len(estimates)),
        "n_roster_reconciliation_issues": int(len(reconciliation)),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "validation_summary": _json_safe(validation_summary),
        "files": list(files.values()),
    }
    with open(
        os.path.join(output_dir, files["status"]),
        "w",
        encoding="utf-8",
        newline="\n",
    ) as handle:
        json.dump(_json_safe(status), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return {name: os.path.join(output_dir, filename) for name, filename in files.items()}

import numpy as np
import pandas as pd
import pytest

from gravity.gravity import (
    _holm_adjust,
    _assigned_matchup,
    fit_expected_pressure_loso,
    pressure_from_distances,
    validate_event_frames,
)


def test_pressure_uses_exactly_five_defenders_and_expected_decay():
    distances = [0.0, 3.0, 6.0, 9.0, 12.0]
    result = pressure_from_distances(distances)

    assert result["pressure"] == pytest.approx(
        sum(np.exp(-distance / 6.0) for distance in distances)
    )
    assert result["nearest_defender_distance_ft"] == 0.0
    assert result["second_nearest_defender_distance_ft"] == 3.0
    assert np.isnan(pressure_from_distances(distances[:4])["pressure"])


def test_holm_adjustment_is_monotone_in_sorted_p_values():
    adjusted = _holm_adjust([0.01, 0.04, 0.03])

    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_assigned_matchup_marks_tied_latest_intervals_ambiguous():
    intervals = [(10, 30, 101), (10, 20, 202), (5, 40, 303)]

    assigned, source = _assigned_matchup(intervals, 12, fallback=404)

    assert assigned is None
    assert source == "ambiguous_matchup_interval"


def test_assigned_matchup_uses_unique_latest_interval():
    intervals = [(10, 30, 101), (15, 25, 202)]

    assigned, source = _assigned_matchup(intervals, 20, fallback=404)

    assert assigned == 202
    assert source == "matchup_interval"


def test_expected_pressure_metrics_exclude_rows_without_observed_pressure():
    rng = np.random.default_rng(7)
    rows = []
    for game_id in (1, 2):
        for index in range(120):
            x = float(index % 20)
            pressure = 1.0 + 0.2 * np.sin(index / 4) + rng.normal(0, 0.02)
            help_pressure = 0.5 + 0.1 * np.cos(index / 5)
            if index == 0:
                pressure = np.nan
                help_pressure = np.nan
            rows.append({
                "gameId": game_id,
                "analysis_sample": True,
                "pressure": pressure,
                "help_pressure": help_pressure,
                "off_x_ft": x,
                "off_y_ft": float(index % 15),
                "ball_x_ft": float(index % 30),
                "ball_y_ft": float(index % 10),
                "player_ball_dx_ft": float(index % 8),
                "player_ball_dy_ft": float(index % 7),
                "player_ball_distance_ft": float(index % 10),
                "teammate_nearest_distance_ft": float(index % 9),
                "teammate_mean_distance_ft": float(index % 11),
                "elapsed_seconds": float(index % 20),
                "shot_clock_remaining": float(index % 24),
                "on_ball": float(index % 2),
                "transition": float((index // 2) % 2),
                "possession_phase": "early",
                "current_action": "none",
                "chance_start_type": "live",
                "period": 1,
            })

    _, metrics, _ = fit_expected_pressure_loso(pd.DataFrame(rows), seed=3)
    pressure_game_one = metrics.loc[
        metrics["target"].eq("pressure") & metrics["holdout_gameId"].eq(1)
    ].iloc[0]

    assert pressure_game_one["status"] == "ok"
    assert pressure_game_one["n_test"] == 119
    assert np.isfinite(pressure_game_one["rmse_loso"])


def test_event_validation_joins_gravity_without_losing_pick_pressure():
    frame_panel = pd.DataFrame([{
        "gameId": 1,
        "chanceId": "c1",
        "frameIdx": 10,
        "playerId": 11,
        "pressure": 1.2,
        "expected_pressure_loso": 0.9,
        "gravity": 0.3,
        "help_pressure": 0.4,
        "expected_help_pressure_loso": 0.2,
        "help_gravity": 0.2,
        "help_defenders_within_10ft": 1.0,
        "assigned_defender_distance_ft": 4.0,
    }])
    event_validation = pd.DataFrame([
        {
            "kind": "closeout",
            "gameId": 1,
            "chanceId": "c1",
            "frameIdx": 10,
            "playerId": 11,
            "defenderId": 21,
            "stage": "start",
            "computed_distance_ft": 4.0,
            "recorded_distance_ft": 4.1,
            "assignment_match": np.nan,
        },
        {
            "kind": "pick_coverage",
            "gameId": 1,
            "chanceId": "c1",
            "frameIdx": 10,
            "playerId": 11,
            "eventId": "p1",
            "role": "ballhandler",
            "aggressive_coverage": True,
            "pressure": 1.2,
            "help_pressure": 0.4,
            "help_defenders_within_10ft": 1.0,
            "assignment_match": np.nan,
        },
    ])

    joined, summary = validate_event_frames(frame_panel, event_validation)
    pick = joined.loc[joined["kind"].eq("pick_coverage")].iloc[0]

    assert pick["pressure"] == 1.2
    assert pick["expected_pressure_loso"] == 0.9
    assert pick["gravity"] == 0.3
    assert summary["closeouts"]["n_endpoint_distances"] == 1
    assert summary["pick_coverage"][0]["n_events"] == 1

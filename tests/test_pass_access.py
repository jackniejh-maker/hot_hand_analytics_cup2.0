from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from permutation.permutation import ShotTable
from gravity.pass_access import (
    _fit_choice_model,
    build_pass_access_panels,
    build_pass_choice_panel,
)


def _events():
    chance = {
        "id": "c1", "possessionId": "p1", "period": 1, "startFrame": 100,
        "endFrame": 200, "startGameClock": 600.0, "startType": "set",
        "transition": False, "qualityIndex": 4, "offTeamId": 10, "defTeamId": 20,
        "offPlayerIds": [1, 2, 3], "defPlayerIds": [7, 8],
    }
    roster = [
        {"chanceId": "c1", "playerId": player, "offense": True, "minutesPlayedBefore": 5.0 + player}
        for player in (1, 2, 3)
    ]
    roster.extend(
        {"chanceId": "c1", "playerId": player, "offense": False}
        for player in (7, 8)
    )
    passes = [
        {"id": "complete", "chanceId": "c1", "startFrame": 150, "passerId": 1,
         "receiverId": 2, "complete": True},
        {"id": "incomplete", "chanceId": "c1", "startFrame": 155, "passerId": 1,
         "receiverId": None, "complete": False},
        {"id": "self", "chanceId": "c1", "startFrame": 160, "passerId": 1,
         "receiverId": 1, "complete": True},
        {"id": "out-of-roster", "chanceId": "c1", "startFrame": 165, "passerId": 1,
         "receiverId": 7, "complete": True},
    ]
    return {1: {"chances": [chance], "chance_players": roster, "touches": [], "passes": passes}}


def _shots():
    rows = []
    for player in (1, 2, 3):
        for shot_number, frame in enumerate((10, 20, 30, 40, 100), start=1):
            made = int(shot_number % 2 == 0)
            rows.append({
                "gameId": 1, "canonical_player_id": player, "startFrame": frame,
                "possessionId": f"shot-{frame}", "Y_raw": made,
                "residual_primary": made - 0.5, "p_primary": 0.5,
                "player_prior_fg_pct": 0.4,
            })
    return ShotTable(pd.DataFrame(rows))


class PassChoicePanelTests(unittest.TestCase):
    def test_choice_sets_exclude_incomplete_self_and_out_of_roster_passes(self):
        events = _events()
        frame = {
            "frameIdx": 150,
            "homePlayers": [
                {"playerId": 1, "xyz": [0.0, 0.0, 0.0]},
                {"playerId": 2, "xyz": [3.0, 4.0, 0.0]},
                {"playerId": 3, "xyz": [6.0, 8.0, 0.0]},
            ],
            "awayPlayers": [
                {"playerId": 7, "xyz": [3.0, 5.0, 0.0]},
                {"playerId": 8, "xyz": [9.0, 8.0, 0.0]},
            ],
        }
        panel, coverage = build_pass_choice_panel(events, frames_by_game={1: {150: frame}})
        self.assertEqual(panel["passId"].unique().tolist(), ["complete"])
        self.assertEqual(panel["candidate_playerId"].tolist(), [2, 3])
        self.assertEqual(panel["chosen"].tolist(), [1, 0])
        self.assertAlmostEqual(panel.loc[0, "candidate_distance_to_passer"], 5.0)
        self.assertEqual(int(coverage.loc[0, "completed_nonself_passes"]), 2)
        self.assertEqual(int(coverage.loc[0, "receiver_not_in_roster"]), 1)

    def test_chance_panel_keeps_zero_receipt_rows_and_excludes_same_frame_shots(self):
        events = _events()
        events[1]["chances"].append({
            **events[1]["chances"][0],
            "id": "c2", "possessionId": "p2", "startFrame": 200, "endFrame": 300,
        })
        events[1]["chance_players"].extend(
            {**record, "chanceId": "c2"} for record in list(events[1]["chance_players"])
        )
        events[1]["passes"] = [{**events[1]["passes"][0], "startFrame": 100}]
        opportunity, choices, _ = build_pass_access_panels(
            events, _shots(), frames_by_game={1: {}}
        )
        first_chance = opportunity[opportunity["chanceId"] == "c1"]
        second_chance = opportunity[opportunity["chanceId"] == "c2"]
        self.assertTrue((first_chance["k"] == 4).all())
        self.assertEqual(len(second_chance), 3)
        self.assertTrue((second_chance["passes_received"] == 0).all())
        self.assertTrue((second_chance["k"] == 5).all())
        self.assertEqual(choices["reference_frame"].unique().tolist(), [100])
        self.assertTrue((choices["k"] == 4).all())

    def test_conditional_choice_fit_detects_planted_hotness_preference(self):
        rng = np.random.default_rng(42)
        rows = []
        z_values = []
        for set_index in range(250):
            z = rng.normal(size=4)
            chosen = rng.choice(4, p=np.exp(1.0 * z) / np.exp(1.0 * z).sum())
            for candidate in range(4):
                rows.append({
                    "choice_set_id": str(set_index),
                    "player_game_id": f"player-{candidate}",
                    "chosen": int(candidate == chosen),
                    "minutesPlayedBefore": float(candidate + 1),
                })
                z_values.append(z[candidate])
        fitted = _fit_choice_model(pd.DataFrame(rows), np.asarray(z_values))
        self.assertGreater(fitted["statistic"], 0.25)
        self.assertEqual(fitted["n_choice_sets"], 250)

    def test_choice_fit_drops_whole_sets_when_a_null_exposure_is_undefined(self):
        rows = []
        z_values = []
        for set_index in range(3):
            for candidate in range(3):
                rows.append({
                    "choice_set_id": str(set_index),
                    "player_game_id": f"player-{candidate}",
                    "chosen": int(candidate == 0),
                    "minutesPlayedBefore": float(candidate + 1),
                })
                z_values.append(float(candidate))
        z_values[1] = np.nan
        fitted = _fit_choice_model(pd.DataFrame(rows), np.asarray(z_values))
        self.assertEqual(fitted["n_choice_sets"], 2)
        self.assertEqual(fitted["n"], 6)


if __name__ == "__main__":
    unittest.main()

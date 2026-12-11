from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from permutation.permutation import ShotTable
from selection.shot_selection import (
    build_player_appetite_split,
    build_shot_selection_panel,
)


def _shots(rows: list[dict]) -> ShotTable:
    frame = pd.DataFrame(rows)
    frame["residual_primary"] = frame["Y_raw"] - frame["p_primary"]
    return ShotTable(frame)


def _shot(
    shot_id: str,
    frame: int,
    *,
    period: int = 1,
    chance: str = "c1",
    possession: str = "p1",
    touch: str | None = "t1",
    shooter: int = 10,
    make: int = 0,
    shot_type: str = "layup",
    catch: bool = False,
    quarter_third: str = "early",
) -> dict:
    return {
        "shotId": shot_id,
        "gameId": 1,
        "period": period,
        "chanceId": chance,
        "possessionId": possession,
        "touchId": touch,
        "startFrame": frame,
        "shooterId": shooter,
        "canonical_player_id": shooter,
        "Y_raw": make,
        "p_primary": 0.5,
        "zone_ability_fg_pct": 0.5,
        "catchAndShoot": catch,
        "complexShotType": shot_type,
        "shooter_minutesPlayedBefore": 2.0 + frame / 1000,
        "quarter_third": quarter_third,
    }


class ShotSelectionPanelTests(unittest.TestCase):
    def test_drive_shot_requires_same_player_period_chance_possession_and_direct_shot(self):
        rows = [
            _shot("s1", 10, shot_type="dribblePullUp"),
            _shot("s2", 20, touch="t2"),
            _shot("s3", 30, touch="t3"),
            _shot("s4", 40, touch=None),
            _shot("s5", 50, touch="t5"),
        ]
        drives = [
            {"touchId": "t1", "ballhandlerId": 10, "period": 1, "chanceId": "c1",
             "possessionId": "p1", "endType": "pullup", "direct": True},
            {"touchId": "t1", "ballhandlerId": 10, "period": 4, "chanceId": "c4",
             "possessionId": "p4", "endType": "shotNearBasket", "direct": True},
            {"touchId": "t2", "ballhandlerId": 99, "period": 1, "chanceId": "c1",
             "possessionId": "p1", "endType": "shotNearBasket", "direct": True},
            {"touchId": "t3", "ballhandlerId": 10, "period": 1, "chanceId": "c1",
             "possessionId": "p1", "endType": "kickout", "direct": True},
            {"touchId": "t5", "ballhandlerId": 10, "period": 4, "chanceId": "c4",
             "possessionId": "p4", "endType": "shotNearBasket", "direct": True},
        ]
        table, coverage = build_shot_selection_panel(
            _shots(rows), {1: {"drives": drives}}
        )
        table = table.set_index("shotId")
        self.assertEqual(table.loc["s1", "drive_to_shot"], 1.0)
        self.assertEqual(table.loc["s1", "drive_context_match_count"], 1)
        self.assertEqual(table.loc["s1", "dribble_pull_up"], 1.0)
        self.assertEqual(table.loc["s2", "drive_to_shot"], 0.0)
        self.assertEqual(table.loc["s3", "drive_to_shot"], 0.0)
        self.assertTrue(np.isnan(table.loc["s4", "drive_to_shot"]))
        self.assertEqual(int(coverage.loc[0, "shots_with_context_mismatch"]), 1)

    def test_hotness_for_a_shot_uses_only_strictly_prior_shots(self):
        shots = _shots([
            _shot("s1", 10, make=1),
            _shot("s2", 20, make=0),
        ])
        panel, _ = build_shot_selection_panel(shots, {1: {"drives": []}})
        self.assertTrue(np.isnan(panel.loc[0, "z"]))
        self.assertAlmostEqual(panel.loc[1, "z"], 1.0)
        self.assertEqual(panel["n_prior"].tolist(), [0, 1])

    def test_split_appetite_keeps_per_player_denominators(self):
        rows = [
            _shot("s1", 10, make=1, catch=True),
            {**_shot("s2", 20, make=0), "gameId": 2},
            {**_shot("s3", 30, make=0, catch=True), "gameId": 3},
            {**_shot("s4", 40, make=0), "gameId": 4},
        ]
        shots = _shots(rows)
        panel, _ = build_shot_selection_panel(
            shots, {1: {"drives": []}, 2: {"drives": []}, 3: {"drives": []}, 4: {"drives": []}}
        )
        split, support = build_player_appetite_split(panel, [1, 2, 3, 4])
        player = split.iloc[0]
        self.assertEqual(player["first_n_shots"], 2)
        self.assertEqual(player["second_n_shots"], 2)
        self.assertAlmostEqual(player["first_catch_and_shoot_rate"], 0.5)
        self.assertAlmostEqual(player["second_catch_and_shoot_rate"], 0.5)
        self.assertEqual(support["n_players_in_both_splits"], 1)


if __name__ == "__main__":
    unittest.main()

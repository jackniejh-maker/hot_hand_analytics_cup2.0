"""Unit tests on synthetic data; they need no SkillCorner files."""
import unittest

import numpy as np
import pandas as pd

from coach_tool.defense_response import (METRICS, ShotTable, _holm, defensive_response,
                                         within_player_game_difference)


def _toy_shots(n_games=40, shots_per=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        for player in (1, 2):
            for t in range(shots_per):
                y = float(rng.random() < 0.45)
                rows.append({"gameId": g, "canonical_player_id": player, "startFrame": 100 * t + player,
                             "Y_raw": y, "residual_primary": y - 0.45,
                             "defTeamName": f"D{g % 4}", "offTeamName": "O"})
    return ShotTable(pd.DataFrame(rows))


def _rows_from_shots(shots, value_fn):
    f = shots.frame
    d = pd.DataFrame({"gameId": f["gameId"], "canonical_player_id": f["canonical_player_id"],
                      "group": shots.group_of, "k": shots.slot, "shot_pos": np.arange(shots.n),
                      "defTeamName": f["defTeamName"], "player_name": f["canonical_player_id"].astype(str)})
    d["value"] = value_fn(d)
    return d


class WithinDifference(unittest.TestCase):
    def test_hand_computed(self):
        value = np.array([1.0, 3.0, 5.0, 2.0, 2.0])
        hot = np.array([True, False, False, True, False])
        pg = np.array([0, 0, 0, 1, 1])
        unit = np.array([0, 0, 0, 0, 0])
        # pg0: 1 - 4 = -3, weight 1*2/3; pg1: 0, weight 1/2
        expected = (-3 * 2 / 3) / (2 / 3 + 1 / 2)
        self.assertAlmostEqual(within_player_game_difference(value, hot, pg, unit, 1)[0], expected)

    def test_player_game_without_contrast_is_skipped(self):
        out = within_player_game_difference(np.array([1.0, 2.0]), np.array([True, True]),
                                            np.array([0, 0]), np.array([0, 0]), 1)
        self.assertTrue(np.isnan(out[0]))

    def test_holm(self):
        np.testing.assert_allclose(_holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


class PermutationTest(unittest.TestCase):
    def test_planted_response_is_detected(self):
        shots = _toy_shots()
        flat = shots.flat_exposures(None)
        idx = shots.offsets[shots.group_of] + shots.slot
        streak = np.nan_to_num(flat["prior_make_streak"][idx])
        rng = np.random.default_rng(1)
        rows = _rows_from_shots(shots, lambda d: 6 + rng.normal(0, 1, len(d)) - 2.0 * (streak >= 2))
        res = defensive_response(rows, shots, METRICS["shot_defender_ft"], by="league",
                                 n_permutations=199, seed=3).iloc[0]
        self.assertLess(res["p_value"], 0.01)
        self.assertLess(res["estimate"], -1.0)
        self.assertEqual(res["verdict"], "Responds: guards tighter")

    def test_no_response_is_not_flagged(self):
        shots = _toy_shots(seed=4)
        rng = np.random.default_rng(5)
        rows = _rows_from_shots(shots, lambda d: 6 + rng.normal(0, 1, len(d)))
        res = defensive_response(rows, shots, METRICS["shot_defender_ft"], by="defense",
                                 n_permutations=199, seed=6)
        self.assertTrue((res["p_holm"] > 0.05).all())
        self.assertTrue(res["verdict"].str.startswith(("No change", "Too little")).all())

    def test_hotness_uses_only_earlier_shots(self):
        # The value equals the current shot's own outcome. With no serial dependence,
        # a leak of the current shot into the hot flag would show up as a large effect.
        shots = _toy_shots(seed=8)
        rows = _rows_from_shots(shots, lambda d: shots.y[shots.frame.index])
        res = defensive_response(rows, shots, METRICS["shot_defender_ft"], by="league",
                                 n_permutations=199, seed=9).iloc[0]
        self.assertGreater(res["p_value"], 0.01)


class Inversion(unittest.TestCase):
    def test_interval_covers_planted_shift(self):
        shots = _toy_shots(n_games=60, seed=21)
        flat = shots.flat_exposures(None)
        idx = shots.offsets[shots.group_of] + shots.slot
        streak = np.nan_to_num(flat["prior_make_streak"][idx])
        rng = np.random.default_rng(22)
        rows = _rows_from_shots(shots, lambda d: 6 + rng.normal(0, 1, len(d)) - 1.5 * (streak >= 2))
        res = defensive_response(rows, shots, METRICS["shot_defender_ft"], by="league",
                                 n_permutations=299, seed=23).iloc[0]
        self.assertLess(res["ci95_low"], -1.5)
        self.assertGreater(res["ci95_high"], -1.5)
        self.assertLess(res["ci95_high"], 0.0)
        self.assertLessEqual(res["ci95_low"], res["one_sided95_low"])

    def test_inverted_interval_contains_zero_under_null(self):
        shots = _toy_shots(seed=31)
        rng = np.random.default_rng(32)
        rows = _rows_from_shots(shots, lambda d: 6 + rng.normal(0, 1, len(d)))
        res = defensive_response(rows, shots, METRICS["shot_defender_ft"], by="league",
                                 n_permutations=299, seed=33).iloc[0]
        self.assertLess(res["ci95_low"], 0.0)
        self.assertGreater(res["ci95_high"], 0.0)

    def test_shot_values_travel_with_their_shot(self):
        # A shot attribute fixed to the shot (here: its own make) carries no order
        # information once it travels with the shot, so the test must not flag it,
        # even though each shot's own make sits in the slot that ends a streak.
        shots = _toy_shots(seed=41)
        rows = _rows_from_shots(shots, lambda d: 5.0 + shots.y[shots.frame.index])
        res = defensive_response(rows, shots, METRICS["shot_defender_ft"], by="league",
                                 n_permutations=299, seed=42).iloc[0]
        self.assertGreater(res["p_value"], 0.01)


if __name__ == "__main__":
    unittest.main()

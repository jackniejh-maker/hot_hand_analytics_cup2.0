"""
Hotness stage test suite. Run with:
    cd hot_hand_pipeline && python -m unittest tests.test_hotness -v

Covers leakage tests A-G, plus targeted checks
on the ability-prior construction and a few descriptive-stat
sanity checks.
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from hotness import ability as ability_mod
from hotness import data as data_mod
from hotness import descriptive as desc_mod
from hotness import defender_distance_side_analysis as defender_side_mod
from hotness import hotness as hotness_mod


def _toy_shots(rows):
    """rows: list of dicts with gameId, canonical_player_id, startFrame,
    Y_raw, residual_primary (and optional startWallClock/period/
    startGameClock, defaulted below). Returns a DataFrame with everything
    hotness.build_hotness_dataset needs.
    """
    df = pd.DataFrame(rows)
    df["shotId"] = [f"s{i}" for i in range(len(df))]
    df.setdefault = None
    if "startWallClock" not in df:
        df["startWallClock"] = df["startFrame"] * 40  # ~25fps -> 40ms/frame
    if "period" not in df:
        df["period"] = 1
    if "startGameClock" not in df:
        df["startGameClock"] = 600 - (df["startFrame"] % 600)
    if "p_primary" not in df:
        df["p_primary"] = 0.5
    return df


class TestLeakageA_PriorStrictlyBefore(unittest.TestCase):
    """Test A: every observation contributing to a hotness window satisfies
    prior.startFrame < current.startFrame."""

    def test_prior3_window_only_uses_strictly_prior_frames(self):
        rows = [{"gameId": 1, "canonical_player_id": 1, "startFrame": f, "Y_raw": y, "residual_primary": y - 0.5}
                for f, y in zip([100, 200, 300, 400, 500, 600], [1, 0, 1, 1, 0, 1])]
        df = _toy_shots(rows)
        d = hotness_mod.build_hotness_dataset(df)
        # manually verify shot at startFrame=400 (index 3, 0-based) uses exactly
        # frames [100,200,300] -> makes=2 of 3
        row = d[d["startFrame"] == 400].iloc[0]
        self.assertEqual(row["prior3_attempts"], 3)
        self.assertEqual(row["prior3_makes"], 2)
        # the row's OWN outcome (Y_raw=1 at frame 400) must not be in that count


class TestLeakageB_CurrentShotExcluded(unittest.TestCase):
    """Test B: the current shot never contributes to its own hotness."""

    def test_ewma_and_cumulative_exclude_current_shot(self):
        rows = [{"gameId": 1, "canonical_player_id": 1, "startFrame": f, "Y_raw": 1, "residual_primary": 10.0}
                for f in [100]]
        # a single made shot with an absurd residual (10.0) -- if it leaked
        # into its own EWMA/cumulative, those would be nonzero for THIS row
        df = _toy_shots(rows)
        d = hotness_mod.build_hotness_dataset(df)
        self.assertTrue(pd.isna(d.loc[0, "hot_ewma_resid"]))
        self.assertTrue(pd.isna(d.loc[0, "cum_resid_within_game"]))
        self.assertEqual(d.loc[0, "cum_resid_n_prior_shots"], 0)


class TestLeakageC_SamePlayerSameGame(unittest.TestCase):
    """Test C: previous-shot fields only ever point to a row with the same
    canonical player and same game."""

    def test_prev_shot_matches_same_player_and_game(self):
        rows = [
            {"gameId": 1, "canonical_player_id": 1, "startFrame": 100, "Y_raw": 1, "residual_primary": 0.1},
            {"gameId": 1, "canonical_player_id": 2, "startFrame": 150, "Y_raw": 0, "residual_primary": -0.1},
            {"gameId": 1, "canonical_player_id": 1, "startFrame": 200, "Y_raw": 0, "residual_primary": -0.2},
        ]
        df = _toy_shots(rows)
        d = hotness_mod.build_hotness_dataset(df).set_index("shotId")
        # player 1's second shot (frame 200) must see player 1's frame-100
        # shot as "prev", NOT player 2's frame-150 shot, despite 150 being
        # chronologically the most recent shot overall.
        row = d.loc["s2"]  # player1 shot at frame 200
        self.assertEqual(row["prev_shot_startFrame"], 100)
        self.assertEqual(row["prev_shot_make"], 1)


class TestLeakageD_NoGameBoundaryCrossing(unittest.TestCase):
    """Test D: no hotness window crosses a game boundary, even for the
    SAME canonical player appearing in two different games."""

    def test_first_shot_of_second_game_has_no_prior_from_first_game(self):
        rows = [
            {"gameId": 1, "canonical_player_id": 1, "startFrame": 100, "Y_raw": 1, "residual_primary": 0.3},
            {"gameId": 1, "canonical_player_id": 1, "startFrame": 200, "Y_raw": 1, "residual_primary": 0.3},
            {"gameId": 1, "canonical_player_id": 1, "startFrame": 300, "Y_raw": 1, "residual_primary": 0.3},
            {"gameId": 2, "canonical_player_id": 1, "startFrame": 50, "Y_raw": 0, "residual_primary": -0.4},
        ]
        df = _toy_shots(rows)
        d = hotness_mod.build_hotness_dataset(df)
        first_of_game2 = d[(d["gameId"] == 2)].iloc[0]
        self.assertTrue(pd.isna(first_of_game2["prev_shot_make"]))
        self.assertTrue(pd.isna(first_of_game2["prior_make_streak"]))
        self.assertEqual(first_of_game2["prior3_attempts"], 0)
        self.assertTrue(pd.isna(first_of_game2["hot_ewma_resid"]))
        self.assertEqual(first_of_game2["cum_resid_n_prior_shots"], 0)


class TestLeakageE_FirstShotNotFabricatedZero(unittest.TestCase):
    """Test E: the first shot of a player-game gets NaN, not 0, on every
    hotness field."""

    def test_first_shot_fields_are_nan_not_zero(self):
        rows = [{"gameId": 1, "canonical_player_id": 1, "startFrame": 100, "Y_raw": 1, "residual_primary": 0.1},
                {"gameId": 1, "canonical_player_id": 1, "startFrame": 200, "Y_raw": 0, "residual_primary": -0.1}]
        df = _toy_shots(rows)
        d = hotness_mod.build_hotness_dataset(df)
        first = d.iloc[0]
        for col in ["prev_shot_make", "prev_shot_miss", "prior_make_streak", "prior_miss_streak", "hot_ewma_resid"]:
            self.assertTrue(pd.isna(first[col]), f"{col} should be NaN for the first shot, got {first[col]}")
        self.assertEqual(first["prior3_attempts"], 0)  # 0 attempts is correct (a count); makes/fg_pct must be NaN
        self.assertTrue(pd.isna(first["prior3_makes"]))
        self.assertTrue(pd.isna(first["prior3_fg_pct"]))


class TestLeakageF_AbilityUsesSeasonMinusCurrentGame(unittest.TestCase):
    """Test F: player ability = season total - current game, never derived
    from the current game's own performance alone."""

    def test_ability_subtracts_current_game_exactly(self):
        agg = pd.DataFrame([
            {"player_id": 1, "player_name": "A", "team_id": 10, "team_name": "Team", "attempts": 100, "mades": 50},
        ])
        shots_rows = [
            {"gameId": 1, "shotId": "s0", "canonical_player_id": 1, "startFrame": 100, "outcome": True,
             "is_fiba_fga": True, "region": "key"},
            {"gameId": 1, "shotId": "s1", "canonical_player_id": 1, "startFrame": 200, "outcome": False,
             "is_fiba_fga": True, "region": "key"},
            {"gameId": 1, "shotId": "s2", "canonical_player_id": 1, "startFrame": 300, "outcome": True,
             "is_fiba_fga": True, "region": "key"},
        ]
        shots = pd.DataFrame(shots_rows)

        class _IdentityCanon:
            def canonicalize(self, x):
                return x if pd.notna(x) else pd.NA

        season_totals = ability_mod.build_season_totals(agg, _IdentityCanon())
        overall = ability_mod.leave_this_game_out_overall_ability(shots, season_totals)
        row = overall.iloc[0]
        # current game: 3 FIBA attempts, 2 makes. Season: 100 attempts, 50 makes.
        self.assertEqual(row["player_current_game_attempts"], 3)
        self.assertEqual(row["player_current_game_makes"], 2)
        self.assertEqual(row["player_prior_attempts"], 97)
        self.assertEqual(row["player_prior_makes"], 48)
        self.assertAlmostEqual(row["player_prior_fg_pct"], 48 / 97)
        # and NOT the current-game FG% (2/3 = 0.667) or season FG% (0.5) alone
        self.assertNotAlmostEqual(row["player_prior_fg_pct"], 2 / 3, places=2)
        self.assertNotAlmostEqual(row["player_prior_fg_pct"], 0.5, places=2)

    def test_alias_partners_are_summed_into_one_season_total(self):
        """The KNOWN_ISSUES.md scenario: the same real person appears under
        two different raw player_ids in the season aggregate."""
        agg = pd.DataFrame([
            {"player_id": 100, "player_name": "Name A", "team_id": 10, "team_name": "Team", "attempts": 60, "mades": 30},
            {"player_id": 200, "player_name": "Name B (alias)", "team_id": 10, "team_name": "Team", "attempts": 40, "mades": 20},
        ])

        class _AliasCanon:
            def canonicalize(self, x):
                return 100 if x in (100, 200) else x

        season_totals = ability_mod.build_season_totals(agg, _AliasCanon())
        overall = season_totals["overall"]
        row = overall[overall["canonical_player_id"] == 100].iloc[0]
        self.assertEqual(row["season_attempts"], 100)  # 60 + 40, not just one of the two rows
        self.assertEqual(row["season_makes"], 50)


class TestLeakageG_RowOrderIndependence(unittest.TestCase):
    """Test G: shuffling the input row order cannot change the chronological
    hotness calculations."""

    def test_shuffled_input_gives_identical_hotness(self):
        rng = np.random.default_rng(0)
        rows = []
        for g in range(3):
            for p in range(3):
                n = 8
                frames = np.sort(rng.choice(np.arange(10000), size=n, replace=False))
                for f in frames:
                    y = int(rng.random() < 0.45)
                    rows.append({"gameId": g, "canonical_player_id": p, "startFrame": int(f),
                                 "Y_raw": y, "residual_primary": y - 0.45})
        df = _toy_shots(rows)
        d1 = hotness_mod.build_hotness_dataset(df).sort_values(["gameId", "canonical_player_id", "startFrame"]).reset_index(drop=True)

        shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        d2 = hotness_mod.build_hotness_dataset(shuffled).sort_values(["gameId", "canonical_player_id", "startFrame"]).reset_index(drop=True)

        for col in ["prior_make_streak", "prior3_fg_pct", "hot_ewma_resid", "cum_resid_within_game"]:
            pd.testing.assert_series_equal(d1[col], d2[col], check_names=False)


class TestDescriptiveStatsSanity(unittest.TestCase):

    def test_wilson_ci_contains_point_estimate(self):
        lo, hi = desc_mod.wilson_ci(45, 100)
        self.assertLess(lo, 0.45)
        self.assertGreater(hi, 0.45)

    def test_streak_bucket_table_buckets_are_disjoint_and_exhaustive_of_non_null(self):
        rows = [{"gameId": 1, "canonical_player_id": 1, "startFrame": f, "Y_raw": y, "residual_primary": y - 0.5}
                for f, y in zip(range(100, 1100, 100), [1, 1, 0, 1, 1, 1, 0, 0, 0, 1])]
        df = _toy_shots(rows)
        d = hotness_mod.build_hotness_dataset(df)
        tbl = desc_mod.streak_bucket_table(d, "prior_make_streak_bucket")
        non_null = d["prior_make_streak_bucket"].notna().sum()
        self.assertEqual(tbl["n"].sum(), non_null)

    def test_catch_shoot_directional_analysis_separates_both_directions(self):
        d = pd.DataFrame([
            {"shotId": "s0", "gameId": 1, "canonical_player_id": 1, "startFrame": 100,
             "Y_raw": 1, "catchAndShoot": True, "prev_shot_id": None,
             "prev_shot_make": np.nan, "prior_make_streak": np.nan},
            {"shotId": "s1", "gameId": 1, "canonical_player_id": 1, "startFrame": 200,
             "Y_raw": 0, "catchAndShoot": True, "prev_shot_id": "s0",
             "prev_shot_make": 1, "prior_make_streak": 1},
            {"shotId": "s2", "gameId": 1, "canonical_player_id": 1, "startFrame": 300,
             "Y_raw": 1, "catchAndShoot": False, "prev_shot_id": "s1",
             "prev_shot_make": 0, "prior_make_streak": 0},
            {"shotId": "s3", "gameId": 1, "canonical_player_id": 1, "startFrame": 400,
             "Y_raw": 1, "catchAndShoot": True, "prev_shot_id": "s2",
             "prev_shot_make": 1, "prior_make_streak": 1},
        ])

        out = desc_mod.catch_shoot_directional_analysis(d)
        analyses = set(out["analysis"])
        self.assertIn("make_streak_to_current_catch_shoot", analyses)
        self.assertIn("previous_catch_shoot_to_current_catch_shoot", analyses)
        self.assertIn("previous_make_to_current_outcome", analyses)
        self.assertIn("incoming_catch_shoot_streak_to_outcome", analyses)
        self.assertIn("previous_catch_shoot_to_current_outcome", analyses)

        transition = out[
            (out["analysis"] == "previous_catch_shoot_to_current_catch_shoot")
        ].set_index("group")
        self.assertEqual(transition.loc["previous_catch_shoot", "count"], 2)
        self.assertEqual(transition.loc["previous_not_catch_shoot", "count"], 1)

    def test_defender_distance_analysis_uses_strictly_prior_player_game_fg_pct(self):
        d = pd.DataFrame([
            {"gameId": 1, "canonical_player_id": 1, "startFrame": 100, "shotId": "a",
             "Y_raw": 1, "closestDefDist": 3.0, "prev_shot_make": np.nan},
            {"gameId": 1, "canonical_player_id": 1, "startFrame": 200, "shotId": "b",
             "Y_raw": 0, "closestDefDist": 4.0, "prev_shot_make": 1},
            {"gameId": 1, "canonical_player_id": 1, "startFrame": 300, "shotId": "c",
             "Y_raw": 1, "closestDefDist": 5.0, "prev_shot_make": 0},
            {"gameId": 2, "canonical_player_id": 1, "startFrame": 50, "shotId": "d",
             "Y_raw": 0, "closestDefDist": 6.0, "prev_shot_make": np.nan},
        ])

        shots, _, stats = defender_side_mod.build_defender_distance_analysis(d)
        by_id = shots.set_index("shotId")
        self.assertAlmostEqual(by_id.loc["b", "prior_game_fg_pct"], 1.0)
        self.assertAlmostEqual(by_id.loc["c", "prior_game_fg_pct"], 0.5)
        self.assertNotIn("a", by_id.index)
        self.assertNotIn("d", by_id.index)
        self.assertEqual(stats["n_excluded_first_shots"], 2)

    def test_section27_figures_are_created(self):
        from hotness import figures as fig_mod

        rows = [
            {"gameId": 1, "canonical_player_id": 1, "startFrame": f,
             "Y_raw": y, "residual_primary": y - 0.5,
             "p_primary": 0.4, "distance": 12.0, "three": f % 2 == 0,
             "catchAndShoot": f % 3 == 0, "contestLevel": "open",
             "prior_make_streak": streak}
            for f, y, streak in zip(range(100, 900, 100),
                                    [1, 0, 1, 1, 0, 1, 0, 1],
                                    [0, 0, 1, 2, 0, 1, 2, 3])
        ]
        d = pd.DataFrame(rows)
        d["shotId"] = [f"s{i}" for i in range(len(d))]
        d["closestDefDist"] = 4.5
        d["contested"] = True

        with tempfile.TemporaryDirectory() as out_dir:
            self.assertIsInstance(
                fig_mod.figure_shot_selection_difficulty(
                    d, os.path.join(out_dir, "difficulty.png")
                ),
                pd.DataFrame,
            )
            for fname, figure in [
                ("type.png", fig_mod.figure_shot_selection_type),
                ("contest.png", fig_mod.figure_shot_selection_contest),
            ]:
                self.assertIsInstance(figure(d, os.path.join(out_dir, fname)), pd.DataFrame)
                self.assertTrue(os.path.exists(os.path.join(out_dir, fname)))


class TestRealDataIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            data_mod.load_frozen_and_context()
        except FileNotFoundError:
            raise unittest.SkipTest("Ingest and expected-make outputs not found; run those stages first.")

    def test_full_pipeline_runs_and_preserves_row_count(self):
        from hotness.pipeline import run_hotness
        result = run_hotness(output_dir="/tmp/stage4_test_output")
        self.assertEqual(len(result["df"]), result["readiness"]["n_rows"])

    def test_ability_prior_never_negative_or_exceeds_attempts(self):
        from hotness.pipeline import run_hotness
        result = run_hotness(output_dir="/tmp/stage4_test_output")
        ov = result["overall_ability"]
        self.assertTrue((ov["player_prior_attempts"] >= 0).all())
        self.assertTrue((ov["player_prior_makes"] <= ov["player_prior_attempts"]).all())


if __name__ == "__main__":
    unittest.main()

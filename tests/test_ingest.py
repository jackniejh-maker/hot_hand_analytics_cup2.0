"""
Ingest stage test suite.

Uses the standard-library `unittest` rather than pytest: pytest is not
installed in this environment and there is no network access to install
it (documented adjustment; see output/README.md). Run with:

    cd hot_hand_pipeline && python -m unittest tests.test_ingest -v

Two kinds of tests:
  * synthetic, hand-built fixtures for edge cases (first shot of a game,
    ties, missing data, etc.) -- fast, fully deterministic, and don't
    depend on any particular real game being available.
  * an integration test against whatever real per-game data is currently
    discoverable, which exercises the full pipeline end-to-end.
"""
import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from ingest import joins as joins_mod
from ingest import chronological as chrono_mod
from ingest import canonicalize as canon_mod
from ingest import validate as validate_mod
from ingest import actions as actions_mod
from ingest import config as config_mod
from ingest import loading as loading_mod
from ingest.pipeline import run_ingest


# ---------------------------------------------------------------------------
# Minimal synthetic fixture builder
# ---------------------------------------------------------------------------

def make_minimal_dynamic_events(shots, touches=None, matchups=None, chances=None,
                                 possessions=None, chance_players=None, passes=None,
                                 fouls=None, free_throws=None, **action_tables):
    """Build a dynamic_events dict with sensible empty defaults for every
    one of the 20 required keys, so tests only need to specify the tables
    they actually care about.
    """
    base = {
        "possessions": possessions or [],
        "chances": chances or [],
        "chance_players": chance_players or [],
        "matchups": matchups or [],
        "shots": shots,
        "free_throws": free_throws or [],
        "rebounds": [],
        "turnovers": [],
        "fouls": fouls or [],
        "timeouts": [],
        "passes": passes or [],
        "touches": touches or [],
        "dribbles": [],
        "picks": action_tables.get("picks", []),
        "handoffs": action_tables.get("handoffs", []),
        "off_ball_screens": action_tables.get("off_ball_screens", []),
        "drives": action_tables.get("drives", []),
        "isolations": action_tables.get("isolations", []),
        "posts": action_tables.get("posts", []),
        "closeouts": action_tables.get("closeouts", []),
    }
    return base


def make_shot(shot_id, period=1, start_frame=1000, chance_id="c1", possession_id="p1",
              touch_id="t1", shooter_id=101, foul_id=None, fouled=False, outcome=True,
              passer_id=None, three=False):
    return {
        "id": shot_id, "gameId": None, "season": "2025-2026", "period": period,
        "chanceId": chance_id, "possessionId": possession_id, "touchId": touch_id,
        "startFrame": start_frame, "startWallClock": start_frame * 40, "startGameClock": 600.0,
        "endFrame": start_frame + 25, "endWallClock": (start_frame + 25) * 40, "endGameClock": 599.0,
        "location": [0.0, 0.0], "region": "key", "shotClock": 15.0, "shooterId": shooter_id,
        "offTeamId": 1, "defTeamId": 2, "three": three, "outcome": outcome, "fouled": fouled,
        "foulId": foul_id, "assisted": False, "assistOpp": False, "passerId": passer_id,
        "blocked": False, "blockerId": None, "distance": 10.0, "dribblesBefore": 0,
        "shotType": "layup", "complexShotType": "layup", "catchAndShoot": False,
        "createdFromPaint": True, "contested": False, "contestLevel": "open",
        "releaseTime": 1.0, "shotQuality": 50.0, "closestDefDist": 5.0, "closestDefId": 201,
    }


def make_touch(touch_id, player_id=101, start_frame=990, end_frame=1000, defender_id=201):
    return {
        "id": touch_id, "gameId": None, "season": "2025-2026", "period": 1,
        "chanceId": "c1", "possessionId": "p1", "startFrame": start_frame, "endFrame": end_frame,
        "startWallClock": start_frame * 40, "endWallClock": end_frame * 40,
        "startGameClock": 601.0, "endGameClock": 600.0, "shotClock": 16.0,
        "offTeamId": 1, "defTeamId": 2, "playerId": player_id, "defenderId": defender_id,
        "closestDefLoc": [1.0, 1.0], "location": [0.0, 0.0], "endLoc": [0.0, 0.0],
        "numDribbles": 0, "ledToShot": True, "touchTime": 1.0, "outcomes": ["FGM"],
        "regionsIn": ["key"], "endClosestDefLoc": [1.0, 1.0], "direct": True,
    }


def make_matchup(mu_id, chance_id="c1", off_player_id=101, def_player_id=201,
                  start_frame=0, end_frame=2000):
    return {
        "id": mu_id, "gameId": None, "season": "2025-2026", "chanceId": chance_id,
        "possessionId": "p1", "period": 1, "startGameClock": 700.0, "startFrame": start_frame,
        "startWallClock": start_frame * 40, "endGameClock": 600.0, "endFrame": end_frame,
        "endWallClock": end_frame * 40, "shotClock": 20.0,
        "defPlayerId": def_player_id, "offPlayerId": off_player_id,
    }


def make_chance(chance_id="c1", quality_index=5):
    return {
        "id": chance_id, "possessionId": "p1", "gameId": None, "season": "2025-2026", "period": 1,
        "startFrame": 0, "endFrame": 2000, "startWallClock": 0, "endWallClock": 80000,
        "startGameClock": 700.0, "endGameClock": 600.0, "offTeamId": 1, "defTeamId": 2,
        "startType": "DEFOB", "outcome": "FGM", "offPlayerIds": [101], "defPlayerIds": [201],
        "homeStartScore": 0, "awayStartScore": 0, "ptsScored": 2, "startShotClock": 20.0,
        "endShotClock": 15.0, "ballInPaint": False, "endOfPossession": True, "endLoc": [0.0, 0.0],
        "frontcourtFrame": 0, "transition": False, "lastChanceId": None,
        "qualityIndex": quality_index, "usable": quality_index >= 3,
    }


def make_possession(possession_id="p1"):
    return {
        "id": possession_id, "gameId": None, "season": "2025-2026", "period": 1,
        "startFrame": 0, "endFrame": 2000, "startWallClock": 0, "endWallClock": 80000,
        "startGameClock": 700.0, "endGameClock": 600.0, "offTeamId": 1, "defTeamId": 2,
        "startType": "DEFOB", "outcome": ["FGM"], "offPlayerIds": [101], "defPlayerIds": [201],
        "homeStartScore": 0, "awayStartScore": 0, "ptsScored": 2, "ballInPaint": False,
        "endLoc": [0.0, 0.0], "leftHoop": True,
    }


def make_chance_player(chance_id="c1", player_id=101, minutes_before=5.0):
    return {
        "id": f"cp-{chance_id}-{player_id}", "gameId": None, "season": "2025-2026",
        "chanceId": chance_id, "possessionId": "p1", "period": 1, "playerId": player_id,
        "offense": True, "startMatchupId": None, "endMatchupId": None,
        "shotLoc": None, "rimLoc": None, "reboundLoc": None, "minutesPlayedBefore": minutes_before,
    }


# ---------------------------------------------------------------------------
# Synthetic edge-case tests
# ---------------------------------------------------------------------------

class TestSyntheticEdgeCases(unittest.TestCase):

    def test_first_shot_of_game_and_player(self):
        """First shot of a game AND first shot of the player: both index
        fields should be 1."""
        shots = [make_shot("s1", start_frame=100, shooter_id=101)]
        df = joins_mod.build_shots_base(shots, game_id=999)
        df["canonical_player_id"] = df["shooterId"]
        df, diag = chrono_mod.sort_and_index(df)
        self.assertEqual(df.loc[0, "shot_index_game"], 1)
        self.assertEqual(df.loc[0, "shot_index_player_game"], 1)
        self.assertEqual(df.loc[0, "shot_index_player_quarter"], 1)

    def test_consecutive_shots_same_frame_tiebreak(self):
        """Two shots sharing a startFrame (data anomaly, but must be
        handled deterministically, not via arbitrary row order)."""
        shots = [
            make_shot("shot-999-1-5", start_frame=500, shooter_id=101),
            make_shot("shot-999-1-2", start_frame=500, shooter_id=102),
        ]
        df = joins_mod.build_shots_base(shots, game_id=999)
        df["canonical_player_id"] = df["shooterId"]
        df, diag = chrono_mod.sort_and_index(df)
        self.assertEqual(diag["n_duplicate_startframe_rows"], 2)
        # deterministic tie-break: shot id trailing sequence number (2 before 5)
        self.assertEqual(df.loc[0, "shotId"], "shot-999-1-2")
        self.assertEqual(df.loc[1, "shotId"], "shot-999-1-5")
        self.assertEqual(df["shot_index_game"].tolist(), [1, 2])

    def test_quarter_transition_preserves_global_order(self):
        """A period boundary must not reset or corrupt the global
        chronological index, even though startGameClock resets each period."""
        shots = [
            make_shot("shot-999-1-90", period=1, start_frame=9000, shooter_id=101),
            make_shot("shot-999-2-1", period=2, start_frame=9500, shooter_id=101),
        ]
        df = joins_mod.build_shots_base(shots, game_id=999)
        df["canonical_player_id"] = df["shooterId"]
        df, diag = chrono_mod.sort_and_index(df)
        self.assertEqual(df["shot_index_game"].tolist(), [1, 2])
        self.assertEqual(df["shot_index_player_quarter"].tolist(), [1, 1])  # resets per-quarter by design
        self.assertEqual(df["shot_index_player_game"].tolist(), [1, 2])     # does NOT reset

    def test_missing_touch_is_null_not_fabricated(self):
        """A shot with no touchId (e.g. a tip-in) must get explicit
        nulls/False for touch-derived fields, never a fabricated default
        like 0 dribbles or an invented defender."""
        shot = make_shot("s1", touch_id=None, shooter_id=101)
        df = joins_mod.build_shots_base([shot], game_id=999)
        df = joins_mod.join_touches(df, touches_raw=[])
        self.assertTrue(df.loc[0, "touch_missing"])
        self.assertTrue(pd.isna(df.loc[0, "touch_numDribbles"]))
        self.assertTrue(pd.isna(df.loc[0, "touch_defenderId"]))

    def test_unmatched_matchup_not_fabricated(self):
        """No matchup row covers this shot's frame -> matchupDefId must be
        null and status 'unmatched', never guessed from the nearest interval."""
        shots = [make_shot("s1", chance_id="c1", start_frame=5000, shooter_id=101)]
        df = joins_mod.build_shots_base(shots, game_id=999)
        matchups = [make_matchup("m1", chance_id="c1", off_player_id=101, start_frame=0, end_frame=100)]
        df = joins_mod.join_matchups(df, matchups)
        self.assertIsNone(df.loc[0, "matchupDefId"])
        self.assertEqual(df.loc[0, "matchup_join_status"], "unmatched")

    def test_player_switch_multiple_matchup_not_resolved(self):
        """Two overlapping matchup rows assign different defenders to the
        same offPlayerId at the shot's frame -- must surface as 'multiple'
        with a null defender, never silently pick one."""
        shots = [make_shot("s1", chance_id="c1", start_frame=50, shooter_id=101)]
        df = joins_mod.build_shots_base(shots, game_id=999)
        matchups = [
            make_matchup("m1", chance_id="c1", off_player_id=101, def_player_id=201, start_frame=0, end_frame=100),
            make_matchup("m2", chance_id="c1", off_player_id=101, def_player_id=202, start_frame=0, end_frame=100),
        ]
        df = joins_mod.join_matchups(df, matchups)
        self.assertIsNone(df.loc[0, "matchupDefId"])
        self.assertEqual(df.loc[0, "matchup_join_status"], "multiple")
        self.assertEqual(df.loc[0, "matchup_n_candidates"], 2)
        self.assertEqual(len(df), 1)  # crucially: still exactly one shot row, not duplicated

    def test_duplicate_source_shot_record_is_flagged_not_silently_kept(self):
        """If the raw shots list somehow contains the same shot id twice,
        Ingest stage must SURFACE this via the uniqueness check, not silently
        treat it as two legitimate attempts."""
        shot = make_shot("dup-1", shooter_id=101)
        df = joins_mod.build_shots_base([shot, copy.deepcopy(shot)], game_id=999)
        report = validate_mod.check_uniqueness(df)
        self.assertEqual(report["n_rows"], 2)
        self.assertEqual(report["n_unique_shot_uid"], 1)
        self.assertEqual(report["n_duplicate_shot_uid_rows"], 2)

    def test_join_steps_never_change_row_count(self):
        """The core leakage-prevention invariant for the join map: no join
        step may multiply or drop shot rows, even when its own source table
        has a one-to-many or zero-match relationship to the shot."""
        shots = [make_shot("s1", chance_id="c1", touch_id="t1", shooter_id=101),
                 make_shot("s2", chance_id="c1", touch_id="t2", shooter_id=102)]
        df = joins_mod.build_shots_base(shots, game_id=999)
        n0 = len(df)

        touches = [make_touch("t1", player_id=101), make_touch("t2", player_id=102)]
        df = joins_mod.join_touches(df, touches)
        self.assertEqual(len(df), n0)

        # deliberately-ambiguous matchups (2 rows for the same off player/frame)
        matchups = [
            make_matchup("m1", off_player_id=101, def_player_id=201),
            make_matchup("m2", off_player_id=101, def_player_id=202),
            make_matchup("m3", off_player_id=102, def_player_id=203),
        ]
        df = joins_mod.join_matchups(df, matchups)
        self.assertEqual(len(df), n0)

        chances = [make_chance("c1")]
        df = joins_mod.join_chances(df, chances)
        self.assertEqual(len(df), n0)

        possessions = [make_possession("p1")]
        df = joins_mod.join_possessions(df, possessions)
        self.assertEqual(len(df), n0)

        cps = [make_chance_player("c1", 101), make_chance_player("c1", 102)]
        df = joins_mod.join_chance_players(df, cps)
        self.assertEqual(len(df), n0)

        df = joins_mod.join_fouls_and_convention(df, fouls_raw=[], free_throws_raw=[])
        self.assertEqual(len(df), n0)


class TestActionsOneToMany(unittest.TestCase):
    """The touch<->action-table relationship is genuinely one-to-many (see
    actions.py docstring). This must never leak into the shot grain."""

    def test_multiple_actions_same_touch_summarized_not_duplicated(self):
        dyn = make_minimal_dynamic_events(
            shots=[],
            picks=[
                {"id": "pick-1", "gameId": 999, "chanceId": "c1", "touchId": "t1", "frame": 100,
                 "bhrDefType": "switch", "scrDefType": "show", "locationType": "middle",
                 "handoffPick": False, "period": 1, "season": "2025-2026", "wallClock": 4000,
                 "direct": True, "location": [0, 0], "region": "key", "shotClock": 15.0,
                 "ballhandlerId": 101, "screenerId": 105, "ballhandlerDefId": 201, "screenerDefId": 205,
                 "offTeamId": 1, "defTeamId": 2, "bhrOutcomes": [], "scrOutcomes": []},
            ],
            drives=[
                {"id": "drive-1", "gameId": 999, "chanceId": "c1", "touchId": "t1",
                 "startFrame": 110, "endFrame": 130, "period": 1, "season": "2025-2026",
                 "startWallClock": 4400, "endWallClock": 5200, "direct": True, "location": [0, 0],
                 "region": "key", "endLoc": [5, 5], "shotClock": 14.0, "ballhandlerId": 101,
                 "ballhandlerDefId": 201, "offTeamId": 1, "defTeamId": 2, "category": "pick",
                 "blowby": True, "endType": "shotNearBasket", "direction": "left",
                 "bhrOutcomes": [], "dribbleThrough": False},
            ],
        )
        long_df = actions_mod.build_touch_actions_long(dyn, game_id=999)
        self.assertEqual(len(long_df), 2)  # both events preserved, lossless

        summary = actions_mod.summarize_actions_per_touch(long_df)
        self.assertEqual(len(summary), 1)  # ONE summary row per touch, not per action event
        row = summary.iloc[0]
        self.assertEqual(row["n_actions_in_touch"], 2)
        self.assertEqual(row["primary_action_source"], "drives")  # ends later (frame 130) than the pick (frame 100)
        self.assertEqual(row["drive_category"], "pick")
        self.assertIsNone(row["pick_bhrDefType"])  # pick was NOT primary -> its columns stay null for this touch


class TestCanonicalization(unittest.TestCase):

    def test_deterministic_and_identity_for_unmapped(self):
        alias_df = pd.DataFrame([
            {"player_id": 999, "player_name": "A Typo", "canonical_player_id": 100,
             "canonical_player_name": "A Typo Fixed", "acb_player_id": 1},
        ])
        result = canon_mod.build_canonicalization(alias_df)
        self.assertEqual(result.canonicalize(999), 100)
        self.assertEqual(result.canonicalize(999), 100)  # deterministic on repeat call
        self.assertEqual(result.canonicalize(12345), 12345)  # unmapped id passes through unchanged
        self.assertTrue(pd.isna(result.canonicalize(None)))

    def test_conflicting_mapping_raises(self):
        """A player_id mapping to two DIFFERENT canonical ids would silently
        merge or split identity depending on row order -- must raise, not
        pick one arbitrarily."""
        alias_df = pd.DataFrame([
            {"player_id": 999, "player_name": "A", "canonical_player_id": 100,
             "canonical_player_name": "A", "acb_player_id": 1},
            {"player_id": 999, "player_name": "A", "canonical_player_id": 200,
             "canonical_player_name": "A2", "acb_player_id": 1},
        ])
        with self.assertRaises(ValueError):
            canon_mod.build_canonicalization(alias_df)

    def test_low_name_similarity_flagged(self):
        alias_df = pd.DataFrame([
            {"player_id": 1, "player_name": "Completely Different Name",
             "canonical_player_id": 2, "canonical_player_name": "Zzz Nothing Alike", "acb_player_id": 1},
        ])
        result = canon_mod.build_canonicalization(alias_df)
        self.assertEqual(len(result.low_similarity_pairs), 1)


class TestLeakageSafePriorShots(unittest.TestCase):

    def _sample_df(self):
        rows = [
            {"gameId": 1, "canonical_player_id": 101, "startFrame": 100},
            {"gameId": 1, "canonical_player_id": 101, "startFrame": 200},
            {"gameId": 1, "canonical_player_id": 101, "startFrame": 300},
            {"gameId": 1, "canonical_player_id": 102, "startFrame": 250},
            {"gameId": 2, "canonical_player_id": 101, "startFrame": 50},   # different game, same player id
        ]
        return pd.DataFrame(rows)

    def test_never_includes_future_shots(self):
        df = self._sample_df()
        prior = chrono_mod.prior_shots(df, game_id=1, player_id=101, before_frame=250)
        self.assertEqual(sorted(prior["startFrame"].tolist()), [100, 200])
        self.assertNotIn(300, prior["startFrame"].tolist())

    def test_never_crosses_game_boundary(self):
        df = self._sample_df()
        prior = chrono_mod.prior_shots(df, game_id=1, player_id=101, before_frame=1000)
        self.assertNotIn(50, prior["startFrame"].tolist())  # that row belongs to game 2
        self.assertEqual(len(prior), 3)

    def test_strict_inequality_excludes_self(self):
        df = self._sample_df()
        prior = chrono_mod.prior_shots(df, game_id=1, player_id=101, before_frame=200)
        # the shot AT frame 200 must not be able to see itself
        self.assertEqual(prior["startFrame"].tolist(), [100])


# ---------------------------------------------------------------------------
# Integration test against whatever real data is currently discoverable
# ---------------------------------------------------------------------------

class TestRealDataIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        paths = config_mod.discover_paths()
        if not paths.games:
            raise unittest.SkipTest("No real per-game dynamic_events files discovered on disk.")
        cls.output_dir = "/tmp/stage1_test_output"
        cls.result = run_ingest(output_dir=cls.output_dir)

    def test_nested_local_game_files_are_discovered_with_sibling_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            game_dir = os.path.join(temp_dir, "matches", "987654")
            os.makedirs(game_dir)
            aggregate_dir = os.path.join(temp_dir, "aggregates")
            os.makedirs(aggregate_dir)
            dynamic_path = os.path.join(game_dir, "987654_dynamic_events.json")
            game_data_path = os.path.join(game_dir, "987654_game_data.json")
            aggregate_path = os.path.join(
                aggregate_dir, config_mod.REFERENCE_FILENAMES["shots_aggregates"]
            )
            with open(dynamic_path, "w") as f:
                f.write("{}")
            with open(game_data_path, "w") as f:
                f.write("{}")
            with open(aggregate_path, "w") as f:
                f.write("")

            paths = config_mod.discover_paths(extra_dirs=[temp_dir])

            self.assertEqual(paths.games[987654]["dynamic_events"], dynamic_path)
            self.assertEqual(paths.games[987654]["game_data"], game_data_path)
            self.assertEqual(
                paths.reference_files["shots_aggregates"], aggregate_path
            )

    def test_row_count_matches_raw_shot_count(self):
        """Every analytical shot row maps to exactly one source shot event."""
        df = self.result["shots_df"]
        paths = config_mod.discover_paths()
        total_raw = 0
        for gid, p in paths.games.items():
            dyn = loading_mod.load_dynamic_events(p["dynamic_events"])
            total_raw += len(dyn["shots"])
        self.assertEqual(len(df), total_raw)

    def test_shot_uid_unique(self):
        df = self.result["shots_df"]
        self.assertEqual(df["shot_uid"].nunique(), len(df))

    def test_startframe_globally_sorted_within_game(self):
        df = self.result["shots_df"]
        for gid, g in df.groupby("gameId"):
            frames = g["startFrame"].to_numpy()
            self.assertTrue((frames[:-1] <= frames[1:]).all(), f"startFrame not monotonic in game {gid}")

    def test_no_join_step_multiplied_shot_rows(self):
        report = self.result["report"]
        self.assertEqual(report["uniqueness"]["n_rows"], sum(report["counts_by_game"].values()))

    def test_touch_missing_shots_have_null_touch_fields(self):
        df = self.result["shots_df"]
        missing = df[df["touch_missing"]]
        if len(missing):
            self.assertTrue(missing["touch_numDribbles"].isna().all())

    def test_matchup_ambiguous_cases_never_have_a_defender_assigned(self):
        df = self.result["shots_df"]
        ambiguous = df[df["matchup_join_status"].isin(["unmatched", "multiple"])]
        self.assertTrue(ambiguous["matchupDefId"].isna().all())


if __name__ == "__main__":
    unittest.main()

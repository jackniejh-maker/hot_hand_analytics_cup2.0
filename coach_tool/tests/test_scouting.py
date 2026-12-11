"""Unit tests for the scouting views on synthetic data; they need no SkillCorner files."""
import itertools
import unittest

import numpy as np
import pandas as pd

from coach_tool import scouting as sc


def _brute_force_run(p, k):
    total = 0.0
    for outcome in itertools.product([0, 1], repeat=len(p)):
        prob = np.prod([q if o else 1 - q for o, q in zip(outcome, p)])
        run = best = 0
        for o in outcome:
            run = run + 1 if o else 0
            best = max(best, run)
        total += prob * (best >= k)
    return total


def _toy_frame(seed=0, n_games=6, shots=8):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        for player in (1, 2, 3):
            for i in range(shots):
                p = rng.uniform(0.2, 0.8)
                rows.append({"gameId": g, "canonical_player_id": player, "player_game_shot_index": i + 1,
                             "possessionId": f"pos-{g}-{player}-{i}", "period": 1, "startGameClock": 600 - 30 * i,
                             "region": "key", "contestLevel": "open" if p > 0.6 else "plus",
                             "p_primary": p, "Y_raw": float(rng.random() < p),
                             "offTeamName": f"T{player % 2}", "defTeamName": f"T{(player + 1) % 2}",
                             "shooter_firstName": "P", "shooter_lastName": str(player),
                             "player_season_attempts": 200, "player_season_makes": 90,
                             "player_prior_fg_pct": 0.45, "catchAndShoot": True, "three": i % 2 == 0})
    return sc.prepare_shot_frame(pd.DataFrame(rows))


class RunProbability(unittest.TestCase):
    def test_matches_brute_force(self):
        p = [0.3, 0.6, 0.5, 0.8, 0.45, 0.2, 0.7]
        for k in (1, 2, 3, 4):
            self.assertAlmostEqual(sc.prob_run_at_least(p, k), _brute_force_run(p, k), places=12)

    def test_scalar_form_and_edges(self):
        self.assertAlmostEqual(sc.prob_run_at_least(0.5, 2, 3), _brute_force_run([0.5] * 3, 2))
        self.assertEqual(sc.prob_run_at_least(0.9, 4, 3), 0.0)
        self.assertAlmostEqual(sc.prob_run_at_least(1.0, 3, 5), 1.0)

    def test_one_game_in(self):
        self.assertEqual(sc.one_game_in(0.25), "about 1 game in 4")
        self.assertEqual(sc.one_game_in(0.0), "almost never")


class Runs(unittest.TestCase):
    def test_run_ids(self):
        np.testing.assert_array_equal(sc._run_ids(np.array([1, 1, 0, 1, 0, 1, 1, 1])),
                                      [0, 0, -1, 1, -1, 2, 2, 2])

    def test_make_runs_reads_easy_and_tough(self):
        base = {"gameId": 1, "canonical_player_id": 7, "period": 1, "startGameClock": 300.0, "region": "key",
                "contestLevel": "open", "offTeamName": "A", "defTeamName": "B", "possessionId": "x",
                "shooter_firstName": "Pat", "shooter_lastName": "Lee"}
        made = [1, 1, 1, 0, 1, 1, 0]
        p = [0.9, 0.85, 0.95, 0.4, 0.2, 0.25, 0.5]
        f = pd.DataFrame([{**base, "player_game_shot_index": i + 1, "Y_raw": float(m), "p_primary": q}
                          for i, (m, q) in enumerate(zip(made, p))])
        # add other made shots so the league reference sits near 0.55
        other = [{**base, "canonical_player_id": 8, "player_game_shot_index": i + 1, "Y_raw": 1.0,
                  "p_primary": 0.55} for i in range(1)]
        f = sc.prepare_shot_frame(pd.concat([f, pd.DataFrame(other)], ignore_index=True))
        runs = sc.make_runs(f).set_index("first_shot")
        self.assertEqual(runs.loc[1, "length"], 3)
        self.assertAlmostEqual(runs.loc[1, "expected_makes"], 2.7)
        self.assertEqual(runs.loc[1, "reading"], "Easy looks")
        self.assertEqual(runs.loc[5, "reading"], "Tough shot-making")

    def test_timeline_cumulative(self):
        f = _toy_frame()
        tl = sc.shot_quality_timeline(f, 0, 1)
        s = f[(f.gameId == 0) & (f.canonical_player_id == 1)]
        self.assertAlmostEqual(tl["makes_above_expected"].iloc[-1], float((s.Y_raw - s.p_primary).sum()))


class Calibration(unittest.TestCase):
    def test_counts_consistent(self):
        cal = sc.streak_calibration(_toy_frame(seed=3), n_sim=2000)
        self.assertTrue((cal["range_low"] <= cal["expected_shot_quality"]).all())
        self.assertTrue((cal["expected_shot_quality"] <= cal["range_high"]).all())
        self.assertTrue(cal["observed"].is_monotonic_decreasing)

    def test_independent_shots_are_not_flagged_often(self):
        flagged = 0
        for seed in range(20):
            cal = sc.streak_calibration(_toy_frame(seed=100 + seed, n_games=10), ks=(3,), n_sim=2000)
            r = cal.iloc[0]
            flagged += int(r["observed"] < r["range_low"] or r["observed"] > r["range_high"])
        self.assertLessEqual(flagged, 4)


class Coverage(unittest.TestCase):
    def _touches(self, tight_team="T0", shift=-2.0, seed=0):
        rng = np.random.default_rng(seed)
        f = _toy_frame(seed=seed, n_games=8)
        rows = []
        for g in range(8):
            for player in (1, 2, 3):
                for i in range(40):
                    defense = f"T{(player + 1) % 2}"
                    d = 9 + rng.normal(0, 3) + (shift if defense == tight_team else 0.0)
                    rows.append({"gameId": g, "possessionId": f"pos-{g}-{player}-{i % 8}",
                                 "canonical_player_id": player, "chance_startType": "FGM",
                                 "quarter_third": "opening", "tracking_defender_distance_start": max(d, 0.1)})
        zone = pd.DataFrame([{"gameId": g, "canonical_player_id": p, "zone_family": z, "zone_prior_attempts": 50}
                             for g in range(8) for p in (1, 2, 3) for z in ("three", "rim")])
        return pd.DataFrame(rows), f, zone

    def test_planted_tight_defense_is_found(self):
        touch, f, zone = self._touches()
        cov = sc.catch_coverage(sc.catch_coverage_rows(touch, f, zone), n_boot=500).set_index("defense")
        self.assertTrue(cov.loc["T0", "reading"].startswith("Tighter"))
        self.assertLess(cov.loc["T0", "over_expected_ft"], -0.5)

    def test_expectation_is_leave_one_game_out(self):
        touch, f, zone = self._touches(shift=0.0)
        rows = sc.catch_coverage_rows(touch, f, zone)
        for g in range(8):
            other = rows[rows.gameId != g]["distance_ft"].mean()
            self.assertAlmostEqual(rows[rows.gameId == g]["expected_ft"].iloc[0], other, places=6)

    def test_reading_rule(self):
        self.assertEqual(sc.coverage_reading(-1.0, -0.1), "Tighter than expected in this game")
        self.assertEqual(sc.coverage_reading(0.2, 1.0, games=2), "Looser than expected across 2 games")
        self.assertEqual(sc.coverage_reading(-0.5, 0.5), "Within normal range")

    def test_wilson(self):
        lo, hi = sc.wilson(5, 10)
        self.assertAlmostEqual((lo + hi) / 2, 0.5)
        self.assertTrue(0.2 < lo < 0.25 and 0.75 < hi < 0.8)


if __name__ == "__main__":
    unittest.main()

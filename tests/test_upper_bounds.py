"""Checks of the bound constructions in scripts/upper_bounds on synthetic inputs with known answers."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "upper_bounds"))

from coach_bounds import invert, pg_sums  # noqa: E402
from scenario_gravity_bounds import neyman_bound, two_sided_bounds  # noqa: E402


class TestPlayerGameSums(unittest.TestCase):
    def test_weighted_hot_minus_not_hot(self):
        # One player-game: hot values 3 and 5, not-hot 1. Difference 4 - 1 = 3, weight 2*1/3.
        value = np.array([3.0, 5.0, 1.0])
        hot = np.array([True, True, False])
        num, w = pg_sums(value, hot, np.zeros(3, int), 1)
        self.assertAlmostEqual(w[0], 2 / 3)
        self.assertAlmostEqual(num[0] / w[0], 3.0)

    def test_player_game_without_contrast_has_no_weight(self):
        num, w = pg_sums(np.array([1.0, 2.0]), np.array([True, True]), np.zeros(2, int), 1)
        self.assertEqual(w[0], 0.0)
        self.assertEqual(num[0], 0.0)


class TestInversion(unittest.TestCase):
    def test_recovers_normal_interval(self):
        # Null draws N(0, 1) and unattenuated hot flags (c_b = 0): the inverted set is a +/- 1.96.
        rng = np.random.default_rng(1)
        a_b = rng.standard_normal(20_000)
        c_b = np.zeros_like(a_b)
        grid = np.round(np.arange(-3, 5.0001, 0.005), 3)
        out = invert(1.0, 1.0, a_b, c_b, grid)
        self.assertAlmostEqual(out["ci95_low"], 1.0 - 1.96, delta=0.05)
        self.assertAlmostEqual(out["ci95_high"], 1.0 + 1.96, delta=0.05)
        self.assertAlmostEqual(out["one_sided95_high"], 1.0 + 1.645, delta=0.05)
        self.assertFalse(out["edge_hit"])

    def test_attenuation_widens_the_interval(self):
        # If half of the hot flags survive reordering (c_b = 0.5), a shift delta moves the
        # statistic by only delta / 2 relative to the null, so the limits double.
        rng = np.random.default_rng(2)
        a_b = rng.standard_normal(20_000)
        grid = np.round(np.arange(-8, 8.0001, 0.005), 3)
        out = invert(0.0, 1.0, a_b, np.full_like(a_b, 0.5), grid)
        self.assertAlmostEqual(out["ci95_high"], 2 * 1.96, delta=0.1)


class TestNeymanBound(unittest.TestCase):
    def test_largest_planted_effect_consistent_with_observation(self):
        # Simulated estimates ~ N(effect, 1); observing 0 gives a one-sided 95% bound of 1.645.
        rng = np.random.default_rng(3)
        effects = np.round(np.arange(0, 4.01, 0.25), 2)
        sims = pd.DataFrame([(e, rng.normal(e, 1.0)) for e in effects for _ in range(5_000)],
                            columns=["effect_size", "estimate"])
        bound, status = neyman_bound(sims, observed=0.0, sign=1.0)
        self.assertEqual(status, "ok")
        self.assertAlmostEqual(bound, 1.645, delta=0.05)

    def test_reports_when_the_grid_is_too_short(self):
        sims = pd.DataFrame({"effect_size": np.repeat([0.0, 0.1], 50), "estimate": 0.0})
        bound, status = neyman_bound(sims, observed=0.0, sign=1.0)
        self.assertEqual(status, "beyond_grid")
        self.assertEqual(bound, 0.1)


class TestTwoSidedBounds(unittest.TestCase):
    def test_simulation_side_and_deattenuated_other_side(self):
        # Hypothesised decrease: the lower limit is the simulation bound; the upper limit is the
        # 90% null-spread limit divided by the recovery ratio.
        out = two_sided_bounds(est=0.1, sd=1.0, rec=0.5, sign=-1.0, neyman_model=-2.0, neyman_status="ok")
        self.assertEqual(out["lower"], -2.0)
        self.assertAlmostEqual(out["upper"], (0.1 + 1.6448536269514722) / 0.5)
        self.assertEqual(out["route_lower"], "power-simulation inversion")
        self.assertEqual(out["route_upper"], "null spread, de-attenuated")

    def test_no_direction_uses_the_null_spread_on_both_sides(self):
        out = two_sided_bounds(est=0.0, sd=1.0, rec=float("nan"), sign=0.0)
        self.assertAlmostEqual(out["lower"], -1.6448536269514722)
        self.assertAlmostEqual(out["upper"], 1.6448536269514722)
        self.assertEqual(out["route_lower"], "null spread")


if __name__ == "__main__":
    unittest.main()

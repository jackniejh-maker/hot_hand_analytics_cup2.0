import math
import unittest

import numpy as np

from power import gravity_pass_power as G


class ShuffleWithinTest(unittest.TestCase):
    def test_keeps_each_group_multiset_and_nans(self):
        values = np.array([1.0, 2.0, 3.0, np.nan, 10.0, 20.0])
        groups = np.array([0, 0, 0, 0, 1, 1])
        out = G._shuffle_within(values, groups, np.random.default_rng(1))
        self.assertTrue(np.isnan(out[3]))
        self.assertEqual(sorted(out[:3]), [1.0, 2.0, 3.0])
        self.assertEqual(sorted(out[4:]), [10.0, 20.0])


class StandardiseTest(unittest.TestCase):
    def test_mean_zero_sd_one_ignoring_nan(self):
        out = G._standardise(np.array([1.0, 2.0, np.nan, 3.0]))
        finite = out[np.isfinite(out)]
        self.assertAlmostEqual(finite.mean(), 0.0)
        self.assertAlmostEqual(finite.std(), 1.0)
        self.assertTrue(np.isnan(out[2]))


class RecordTest(unittest.TestCase):
    def _result(self, observed, null_sd=0.01, perm_p=0.01):
        return {"status": "ok", "observed": observed, "null_mean": 0.0, "null_sd": null_sd,
                "perm_p": perm_p, "n_permutations": 100}

    def test_holm_multiplier_is_family_size(self):
        row = G._record("stage47.gravity_all.z_q", 0.05, 0, 1, 100, self._result(0.03))
        normal = 2 * (1 - 0.9986501019683699)  # z = 3
        self.assertAlmostEqual(row["normal_p"], normal, places=6)
        self.assertAlmostEqual(row["component_holm_p"], min(1.0, 4 * normal), places=6)
        self.assertTrue(row["component_holm_detected"])

    def test_wrong_sign_is_not_a_detection_when_planted(self):
        row = G._record("stage47.gravity_all.z_q", 0.05, 0, 1, 100, self._result(-0.05))
        self.assertFalse(row["component_holm_detected"])
        self.assertFalse(row["unadjusted_detected"])

    def test_any_sign_counts_at_zero_effect(self):
        row = G._record("stage47.gravity_all.z_q", 0.0, 0, 1, 100, self._result(-0.05))
        self.assertTrue(row["component_holm_detected"])
        self.assertTrue(math.isnan(row["recovery_ratio"]))

    def test_permutation_holm_only_when_reachable(self):
        row = G._record("stage47.any_pass_received", 0.1, 0, 1, 19, self._result(0.05))
        self.assertTrue(math.isnan(row["component_holm_perm_detected"]))


class GridTest(unittest.TestCase):
    def test_grids_start_at_zero_and_increase(self):
        for test in G.TESTS.values():
            grid = test["grid"]
            self.assertEqual(grid[0], 0.0)
            self.assertTrue(all(b > a for a, b in zip(grid, grid[1:])))


if __name__ == "__main__":
    unittest.main()

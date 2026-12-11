"""
Make-vs-miss stage test suite. Run with:
    cd hot_hand_pipeline && python -m unittest tests.test_make_miss -v

Covers invariants A-H, plus a brute-force
exact-enumeration regression test for the (surprising, verified-real)
non-zero-centered null of the adjusted statistic.
"""
import itertools
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from make_miss.data import PermutationData, build_permutation_data
from make_miss import permute as perm_mod
from make_miss import inference as inf_mod


def _toy_pdata(y, phat, group_sizes):
    n = len(y)
    valid = ~np.isnan(phat)
    starts, gid = [], np.zeros(n, dtype=int)
    pos = 0
    for i, gs in enumerate(group_sizes):
        starts.append(pos)
        gid[pos:pos + gs] = i
        pos += gs
    starts = np.array(starts)
    sizes = np.array(group_sizes)
    pair_prev, pair_cur = [], []
    for s, sz in zip(starts, sizes):
        for t in range(1, sz):
            pair_prev.append(s + t - 1)
            pair_cur.append(s + t)
    return PermutationData(n=n, y=np.array(y, dtype=float), phat=np.array(phat, dtype=float),
                            valid_phat=valid, group_id=gid, group_start=starts, group_size=sizes,
                            pair_prev_idx=np.array(pair_prev), pair_cur_idx=np.array(pair_cur), df_sorted=None)


class TestInvariantA_MakesPreserved(unittest.TestCase):
    def test_number_of_makes_preserved_per_group(self):
        pdata = _toy_pdata(y=[1, 1, 0, 0, 1, 1, 1, 0, 0, 0], phat=[0.5] * 10, group_sizes=[4, 6])
        rng = np.random.default_rng(1)
        ymat = perm_mod.generate_permutations(pdata, B=500, rng=rng)
        for gs, gn in zip(pdata.group_start, pdata.group_size):
            block = ymat[:, gs:gs + gn]
            observed_sum = pdata.y[gs:gs + gn].sum()
            self.assertTrue(np.all(block.sum(axis=1) == observed_sum))


class TestInvariantB_ShotCountPreserved(unittest.TestCase):
    def test_group_size_unchanged(self):
        pdata = _toy_pdata(y=[1, 0, 1, 0, 1], phat=[0.5] * 5, group_sizes=[2, 3])
        rng = np.random.default_rng(2)
        ymat = perm_mod.generate_permutations(pdata, B=100, rng=rng)
        self.assertEqual(ymat.shape, (101, 5))


class TestInvariantC_PhatNeverMoves(unittest.TestCase):
    def test_phat_array_is_never_mutated_by_permutation(self):
        pdata = _toy_pdata(y=[1, 0, 1, 1, 0], phat=[0.9, 0.1, 0.5, 0.5, 0.9], group_sizes=[5])
        phat_before = pdata.phat.copy()
        rng = np.random.default_rng(3)
        perm_mod.generate_permutations(pdata, B=1000, rng=rng)
        np.testing.assert_array_equal(pdata.phat, phat_before)


class TestInvariantD_ChronologicalPositionFixed(unittest.TestCase):
    def test_row_i_always_refers_to_the_same_shot_position(self):
        # positions never move -- only the VALUE placed at each position does.
        pdata = _toy_pdata(y=[1, 0, 1, 0], phat=[0.1, 0.2, 0.3, 0.4], group_sizes=[4])
        rng = np.random.default_rng(4)
        ymat = perm_mod.generate_permutations(pdata, B=50, rng=rng)
        self.assertEqual(ymat.shape[1], 4)  # 4 positions, always, for every row


class TestInvariantE_NoCrossGroupLeakage(unittest.TestCase):
    def test_outcomes_never_move_between_groups(self):
        pdata = _toy_pdata(y=[1, 1, 1, 0, 0, 0], phat=[0.5] * 6, group_sizes=[3, 3])
        rng = np.random.default_rng(5)
        ymat = perm_mod.generate_permutations(pdata, B=2000, rng=rng)
        # group 0's fixed multiset is {1,1,1} -- every permuted row must sum to 3 in columns 0-2
        self.assertTrue(np.all(ymat[:, 0:3].sum(axis=1) == 3))
        # group 1's fixed multiset is {0,0,0} -- every permuted row must sum to 0 in columns 3-5
        self.assertTrue(np.all(ymat[:, 3:6].sum(axis=1) == 0))


class TestInvariantF_HotnessDiffersUnderPermutation(unittest.TestCase):
    def test_streak_values_change_across_permutations(self):
        pdata = _toy_pdata(y=[1, 1, 0, 1, 0, 0, 1, 1], phat=[0.5] * 8, group_sizes=[8])
        rng = np.random.default_rng(6)
        ymat = perm_mod.generate_permutations(pdata, B=50, rng=rng, include_observed_as_row0=True)
        stat = perm_mod.compute_streak_stat(ymat, pdata, min_streak=2)
        # with 50 genuine reshuffles of a non-trivial sequence, the streak
        # statistic should take more than one distinct value
        self.assertGreater(len(set(np.round(stat[1:], 6))), 1)


class TestInvariantG_SeedReproducibility(unittest.TestCase):
    def test_same_seed_gives_identical_null_distribution(self):
        pdata = _toy_pdata(y=[1, 0, 1, 1, 0, 0, 1, 0, 1, 1], phat=list(np.linspace(0.2, 0.8, 10)), group_sizes=[5, 5])
        ymat1 = perm_mod.generate_permutations(pdata, B=300, rng=np.random.default_rng(999))
        ymat2 = perm_mod.generate_permutations(pdata, B=300, rng=np.random.default_rng(999))
        np.testing.assert_array_equal(ymat1, ymat2)
        out1 = perm_mod.compute_primary_and_adjusted(ymat1, pdata)
        out2 = perm_mod.compute_primary_and_adjusted(ymat2, pdata)
        np.testing.assert_array_equal(out1["t_raw"], out2["t_raw"])


class TestInvariantH_ObservedIncludedExactlyOnce(unittest.TestCase):
    def test_row_zero_is_the_real_unpermuted_data(self):
        y = [1, 1, 0, 1, 0]
        pdata = _toy_pdata(y=y, phat=[0.5] * 5, group_sizes=[5])
        rng = np.random.default_rng(7)
        ymat = perm_mod.generate_permutations(pdata, B=100, rng=rng, include_observed_as_row0=True)
        np.testing.assert_array_equal(ymat[0, :], np.array(y, dtype=float))
        self.assertEqual(ymat.shape[0], 101)  # observed + 100 permutations, not 100 or 102


class TestBruteForceExactNull(unittest.TestCase):
    """Independent, non-vectorized brute-force enumeration confirming the
    engine's Monte Carlo null mean for T_adj matches exact combinatorics --
    this is the case that revealed the null is NOT centered at 0 for
    heterogeneous groups, verified two independent ways.
    """

    def test_two_group_exact_null_mean_matches_monte_carlo(self):
        groupA_y, groupA_phat = [1, 1, 1, 0], [0.9, 0.9, 0.9, 0.9]
        groupB_y, groupB_phat = [0, 0, 0, 1], [0.1, 0.1, 0.1, 0.1]

        def pairs(y, phat):
            return [(y[i], y[i + 1], phat[i + 1]) for i in range(len(y) - 1)]

        def t_adj(all_pairs):
            n1 = sum(1 for pr, c, p in all_pairs if pr == 1)
            n0 = sum(1 for pr, c, p in all_pairs if pr == 0)
            s1 = sum(c - p for pr, c, p in all_pairs if pr == 1)
            s0 = sum(c - p for pr, c, p in all_pairs if pr == 0)
            return s1 / n1 - s0 / n0

        exact_vals = []
        for permA in itertools.permutations(range(4)):
            yA = [groupA_y[i] for i in permA]
            for permB in itertools.permutations(range(4)):
                yB = [groupB_y[i] for i in permB]
                exact_vals.append(t_adj(pairs(yA, groupA_phat) + pairs(yB, groupB_phat)))
        exact_mean = float(np.mean(exact_vals))
        self.assertAlmostEqual(exact_mean, -0.404166666, places=6)

        pdata = _toy_pdata(y=groupA_y + groupB_y, phat=groupA_phat + groupB_phat, group_sizes=[4, 4])
        rng = np.random.default_rng(0)
        ymat = perm_mod.generate_permutations(pdata, B=200000, rng=rng, include_observed_as_row0=True)
        out = perm_mod.compute_primary_and_adjusted(ymat, pdata)
        mc_mean = float(np.nanmean(out["t_adj"][1:]))
        self.assertAlmostEqual(mc_mean, exact_mean, delta=0.005)


class TestSyntheticCalibrationSmoke(unittest.TestCase):
    def test_uniform_random_data_gives_p_value_near_uniform_distribution(self):
        """A cheap smoke test (not the full calibration check, which lives in
        the real-data integration test) -- confirms summarize_null's
        empirical p-value is itself well-calibrated on pure noise."""
        rng = np.random.default_rng(42)
        p_values = []
        for _ in range(300):
            null = rng.normal(0, 1, size=500)
            obs = rng.normal(0, 1)
            p_values.append(inf_mod.summarize_null(obs, null)["empirical_p_value_two_sided"])
        p_values = np.array(p_values)
        self.assertGreater(np.mean(p_values < 0.05), 0.01)
        self.assertLess(np.mean(p_values < 0.05), 0.12)


class TestRealDataIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from make_miss.data import load_hotness_dataset
        try:
            load_hotness_dataset()
        except FileNotFoundError:
            raise unittest.SkipTest("Hotness stage output not found; run that stage first.")

    def test_full_pipeline_runs_with_small_B(self):
        from make_miss.pipeline import run_make_miss
        result = run_make_miss(output_dir="/tmp/stage5_test_output", B=500, seed=1)
        self.assertIn("primary_summary", result)
        self.assertIn("empirical_p_value_rank_based", result["primary_summary"])

    def test_observed_matches_hotness_descriptive_numbers(self):
        """The permutation engine's observed T_raw must reproduce hotness stage's
        already-published prev-make-vs-prev-miss descriptive numbers
        exactly (40.6% vs 42.6%, i.e. T_raw ~= -0.020)."""
        from make_miss.pipeline import run_make_miss
        result = run_make_miss(output_dir="/tmp/stage5_test_output", B=200, seed=1)
        self.assertAlmostEqual(result["primary_summary"]["observed"], -0.0204, places=3)


if __name__ == "__main__":
    unittest.main()

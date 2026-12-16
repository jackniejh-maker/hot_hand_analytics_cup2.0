"""The README results table: one row per measure, bounds joined by test id, figures read only from it."""
import os
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from power.readme_figures import ROWS, add_distance_check, estimates_vs_detectable, results_table


def _mde():
    return pd.DataFrame([dict(test_id=t, null_sd_model=0.5, observed_effect_model=0.1, observed_recovered_model=0.2,
                              observed_ci_low_model=np.nan, observed_ci_high_model=np.nan, natural_unit="ft",
                              mde_family_80_model=1.0, mde_family_80_natural=2.0, mde_family_80_status="ok",
                              mde_unadjusted_80_model=0.8, mde_unadjusted_80_natural=1.6) for t, _, _ in ROWS])


class TestResultsTable(unittest.TestCase):
    def test_rows_labels_and_bounds(self):
        summary = pd.DataFrame({"test_id": [ROWS[0][0]], "effect_size": [0.1]})
        with tempfile.TemporaryDirectory() as d:
            pd.DataFrame([dict(test="stage5.previous_make_vs_miss", unit="pp", estimate=-1.6, ney_ci95_low=-9,
                               ney_ci95_high=4, ney_one_sided95_low=-8, ney_one_sided95_high=3.2, ney_status="ok")]
                         ).to_csv(os.path.join(d, "offense_simulation_bounds.csv"), index=False)
            t = results_table(summary, _mde(), bounds_dir=d)
            self.assertEqual(len(t), len(ROWS))
            self.assertEqual(t.test_id.is_unique, True)
            first = t.iloc[0]
            self.assertAlmostEqual(first.estimate_model, 0.2)  # make-miss uses the bias-corrected estimate
            self.assertAlmostEqual(first.ci95_low_model, 0.2 - 1.96 * 0.5)
            self.assertEqual(first.bound95_upper, 3.2)
            self.assertEqual(first.bound95_lower, -8)
            self.assertAlmostEqual(first.bound95_upper_model, 0.032)  # pp -> proportion, like estimate_model
            self.assertEqual(first.bound_route_lower, "power-simulation inversion")
            self.assertTrue(np.isnan(t.iloc[1].bound95_upper))
            self.assertTrue(np.isnan(t.iloc[1].bound95_lower))
            self.assertEqual(set(t.evidence), {"confirmatory", "exploratory"})
            self.assertFalse(t.label.str.endswith("*").any())
            out = estimates_vs_detectable(t, os.path.join(d, "fig.png"))
            self.assertTrue(os.path.getsize(out) > 0)


class TestDistanceCheck(unittest.TestCase):
    def test_rows_and_overlay(self):
        base = pd.DataFrame(dict(test_id=["x", "E.p_primary.streak_low_z_vs_reference_no_streak", "y"]))
        with tempfile.TemporaryDirectory() as d:
            pd.DataFrame(dict(component=[base.test_id[1]], controls=["distance"], estimate_sd=[-0.15],
                              ci95_low_sd=[-0.41], ci95_high_sd=[0.11])).to_csv(
                os.path.join(d, "shot_quality_distance.csv"), index=False)
            pd.DataFrame(dict(measure=["shot_quality", "shot_quality_distance_adjusted", "shot_distance"],
                              hot_rule="streak3", estimate_bias_corrected=[-4.1, -1.15, 3.5], null_sd=[2.6, 2.4, 1.3],
                              inv_one_sided95_low=[-8.6, -5.0, 1.4], inv_one_sided95_high=[0.3, 2.8, 5.8])).to_csv(
                os.path.join(d, "shot_quality_distance_inversion.csv"), index=False)
            t = add_distance_check(base.copy(), d)
        self.assertEqual(t.test_id.tolist(), ["x", base.test_id[1], "inversion.shot_quality.streak3",
                                              "inversion.shot_distance.streak3", "y"])
        self.assertAlmostEqual(t.adj_estimate_model[1], -0.15)
        self.assertAlmostEqual(t.adj_estimate_model[2], -1.15)
        self.assertEqual(t.bound95_lower[3], 1.4)
        self.assertTrue(np.isnan(t.mde80_model[2]))
        self.assertEqual(len(add_distance_check(t, d)), 5)  # idempotent


if __name__ == "__main__":
    unittest.main()

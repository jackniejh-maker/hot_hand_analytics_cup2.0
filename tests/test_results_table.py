"""The README results table: one row per measure, bounds joined by test id, figures read only from it."""
import os
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from power.readme_figures import ROWS, estimates_vs_detectable, results_table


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
            self.assertEqual(first.bound95_one_sided, 3.2)
            self.assertEqual(first.bound_side, "upper")
            self.assertTrue(np.isnan(t.iloc[1].bound95_one_sided))
            self.assertEqual(set(t.evidence), {"confirmatory", "exploratory"})
            self.assertFalse(t.label.str.endswith("*").any())
            out = estimates_vs_detectable(t, os.path.join(d, "fig.png"))
            self.assertTrue(os.path.getsize(out) > 0)


if __name__ == "__main__":
    unittest.main()

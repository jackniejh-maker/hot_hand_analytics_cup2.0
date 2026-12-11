from __future__ import annotations

import tempfile
import unittest

import numpy as np
import pandas as pd

from power.power import (
    _interpolated_mde,
    _null_family_false_positive_rates,
    _one_sided_p,
    run_make_miss_power,
    simulate_serial_outcomes,
    smoke_configuration,
    summarize_power,
)
from make_miss.data import build_permutation_data


def _permutation_fixture() -> object:
    rows = []
    for group in range(60):
        for shot in range(8):
            rows.append({
                "gameId": group // 6,
                "canonical_player_id": group,
                "startFrame": shot * 100,
                "Y_raw": float((group + shot) % 2),
                "p_primary": 0.5,
                "residual_primary": float((group + shot) % 2) - 0.5,
                "prior_make_streak": 0,
                "prior3_residual_mean": 0.0,
                "player_prior_fg_pct": 0.5,
                "distance": 10.0,
                "contestLevel": "open",
            })
    return build_permutation_data(pd.DataFrame(rows))


class PowerPowerTests(unittest.TestCase):
    def test_smoke_configuration_is_small_but_exercises_permutation_path(self):
        settings = smoke_configuration()
        self.assertEqual(settings["replications"], 5)
        self.assertEqual(settings["permutations"], 50)

    def test_serial_generator_plants_expected_direction(self):
        pdata = _permutation_fixture()
        null = simulate_serial_outcomes(
            pdata, 0.0, np.random.default_rng(4901)
        )
        hot = simulate_serial_outcomes(
            pdata, 0.08, np.random.default_rng(4901)
        )
        self.assertEqual(null.shape, pdata.y.shape)
        self.assertTrue(np.isin(hot, (0.0, 1.0)).all())
        self.assertGreater(self._transition_difference(hot, pdata), 0.04)

    def test_make_miss_smoke_runner_persists_each_replication(self):
        with tempfile.TemporaryDirectory() as output_dir:
            results = run_make_miss_power(
                output_dir,
                _permutation_fixture(),
                effects=(0.0, 0.04),
                replications=5,
                permutations=50,
                workers=2,
                seed=4901,
            )
        self.assertEqual(len(results), 5 * 5 * 2)
        self.assertTrue((results["status"] == "ok").all())
        self.assertTrue(results["unadjusted_p"].between(0.0, 1.0).all())

    def test_mde_interpolates_at_eighty_percent(self):
        summary = pd.DataFrame({
            "effect_size": [0.5, 1.0, 1.5],
            "power_unadjusted": [0.4, 0.8, 0.95],
        })
        mde = _interpolated_mde(summary)
        self.assertAlmostEqual(mde.value, 1.0)
        summary["power_unadjusted"] = [0.1, 0.4, 0.7]
        self.assertTrue(np.isnan(_interpolated_mde(summary).value))

    def test_summary_coerces_object_valued_holm_flags(self):
        results = pd.DataFrame({
            "analysis": ["stage46_power", "stage46_power"],
            "test_id": ["D.any_touch.moderate_vs_reference"] * 2,
            "effect_size": [0.5, 0.5],
            "replication": [0, 1],
            "status": ["ok", "ok"],
            "unadjusted_detected": [True, False],
            "component_holm_detected": [True, False],
            "component_holm_perm_detected": [False, False],
            "scenario_holm_detected": pd.Series([True, False], dtype=object),
            "recovered_estimate": [-0.1, -0.2],
            "recovery_ratio": [0.2, 0.4],
            "unadjusted_p": [0.02, 0.1],
        })
        summary = summarize_power(results)
        self.assertEqual(summary.loc[0, "power_unadjusted"], 0.5)
        self.assertEqual(summary.loc[0, "power_scenario_holm"], 0.5)
        self.assertTrue(pd.api.types.is_numeric_dtype(summary["power_scenario_holm"]))

    def test_null_calibration_coerces_family_flags_and_counts_each_replication_once(self):
        null_results = pd.DataFrame({
            "replication": [0, 0, 1, 1],
            "scenario_family_false_positive": [False, False, "True", "True"],
            "contradiction_family_false_positive": [False, False, False, False],
            "holm_family_false_positive": [False, False, False, False],
            "holm_perm_family_false_positive": [False, False, False, False],
        })
        rates = _null_family_false_positive_rates(null_results)
        scenario_rate, scenario_reps = rates["scenario_family_false_positive"]
        contradiction_rate, contradiction_reps = rates["contradiction_family_false_positive"]
        self.assertEqual(scenario_rate, 0.5)
        self.assertEqual(scenario_reps, 2)
        self.assertEqual(contradiction_rate, 0.0)
        self.assertEqual(contradiction_reps, 2)

    @staticmethod
    def _transition_difference(y: np.ndarray, pdata) -> float:
        prev = y[pdata.pair_prev_idx]
        current = y[pdata.pair_cur_idx]
        return float(current[prev == 1].mean() - current[prev == 0].mean())


if __name__ == "__main__":
    unittest.main()

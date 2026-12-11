from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scenarios.figures import FIGURE_FILES
from scenarios.pipeline import STATUS_FILE, run_scenarios_analysis, write_sensitivity_comparison
from scenarios.report import render_report
from scenarios.spec import SCENARIOS


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path("output/scenarios")
REQUIRED_ARTIFACTS = (
    "component_estimates.csv",
    "null_draws.csv",
    "scenario_verdicts.csv",
    "mechanism_diagnostic.csv",
    "opportunity_reconciliation.csv",
    "tier_coverage.csv",
    "SCENARIO_SPEC.md",
    "STAGE46_SCENARIO_REPORT.md",
    "shot_panel.csv",
    "touch_panel.csv",
    "opportunity_panel.csv",
    "player_possession_panel.csv",
    "person_second_panel.csv",
    "stage46_status.json",
    *FIGURE_FILES.values(),
)


def _has_competition_data() -> bool:
    return (
        (ROOT / "output/hotness" / "stage4_hotness_dataset.csv").is_file()
        and (ROOT / "Data" / "data" / "matches").is_dir()
        and (ROOT / "Data" / "data" / "player_id_aliases.csv").is_file()
    )


class TestScenariosReport(unittest.TestCase):
    def test_report_contains_every_scenario_and_exploratory_section(self):
        scenarios = pd.DataFrame([
            {
                "scenario_id": scenario.id,
                "name": scenario.name,
                "verdict": "inconclusive",
                "scenario_p": 1.0,
                "scenario_p_holm": 1.0,
                "n_primary": len(scenario.primary_components),
                "n_passing": 0,
                "n_contradicting": 0,
                "n_insufficient": 0,
            }
            for scenario in SCENARIOS
        ])
        estimates = pd.DataFrame([
            {"component": "primary", "primary": True, "status": "ok", "estimate": 0.0},
            {"component": "secondary", "primary": False, "result_scope": "exploratory",
             "status": "ok", "estimate": 0.0},
        ])
        mechanism = pd.DataFrame([{
            "tier": "moderate",
            "triggered": False,
            "trigger_components": "",
            "mechanism": "not_triggered",
        }])
        report = render_report(estimates, scenarios, mechanism, "abc123", ["B is too small"])
        for scenario in SCENARIOS:
            self.assertIn(scenario.name, report)
        self.assertIn("Exploratory secondary components", report)
        self.assertIn("Access-mechanism diagnostic", report)
        self.assertIn("abc123", report)
        self.assertIn("B is too small", report)

    def test_sensitivity_comparison_requires_matching_primary_run_settings(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            primary_dir = Path(temp_dir) / "primary"
            sensitivity_dir = Path(temp_dir) / "sensitivity"
            primary_dir.mkdir()
            sensitivity_dir.mkdir()
            primary_status = {
                "anomaly": "q",
                "population": "usable",
                "person_second_clock": "chance_start",
                "seed": 41,
                "n_permutations": 1000,
            }
            sensitivity_status = {
                **primary_status,
                "seed": 42,
            }
            for directory, status in (
                (primary_dir, primary_status),
                (sensitivity_dir, sensitivity_status),
            ):
                (directory / STATUS_FILE).write_text(json.dumps(status), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same seed and permutation count"):
                write_sensitivity_comparison(primary_dir, sensitivity_dir, "test", temp_dir)


@unittest.skipUnless(_has_competition_data(), "Competition data is not present.")
class TestScenariosEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory(prefix="stage46_pipeline_")
        cls.output_dir = Path(cls.temp_dir.name)
        cls.primary = run_scenarios_analysis(
            cls.output_dir, n_permutations=3, seed=41,
        )
        from run_scenarios_scenarios import main

        cls.sensitivity_result = main([
            "--permutations", "3",
            "--seed", "41",
            "--output-dir", str(cls.output_dir),
            "--anomaly", "season",
            "--all-chances",
            "--frontcourt-clock",
        ])
        cls.sensitivity_dir = (
            cls.output_dir / "sensitivities" / "anomaly-season_all-chances_frontcourt-clock"
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_smoke_run_writes_each_required_artifact_and_permutation_warning(self):
        for artifact in REQUIRED_ARTIFACTS:
            with self.subTest(artifact=artifact):
                self.assertTrue((self.output_dir / artifact).is_file())
        with open(self.output_dir / "stage46_status.json", encoding="utf-8") as handle:
            status = json.load(handle)
        self.assertEqual(status["p_floor"], 1 / (status["n_permutations"] + 1))
        self.assertTrue(any("scenario support" in warning.lower() for warning in status["warnings"]))
        self.assertTrue(any("contradiction" in warning for warning in status["warnings"]))
        report = (self.output_dir / "STAGE46_SCENARIO_REPORT.md").read_text(encoding="utf-8")
        for scenario in SCENARIOS:
            self.assertIn(scenario.name, report)
        self.assertIn(status["spec_hash"], report)
        self.assertIn("Access-mechanism diagnostic", report)
        self.assertIn("Exploratory secondary components", report)

    def test_figures_can_be_rebuilt_from_saved_csvs(self):
        from run_scenarios_figures import main

        self.assertEqual(main(["--output-dir", str(self.output_dir)]), 0)
        for filename in FIGURE_FILES.values():
            self.assertTrue((self.output_dir / filename).is_file())

    def test_sensitivity_options_change_run_metadata_and_write_comparison(self):
        with open(self.sensitivity_dir / "stage46_status.json", encoding="utf-8") as handle:
            status = json.load(handle)
        self.assertEqual(status["anomaly"], "season")
        self.assertEqual(status["population"], "all")
        self.assertEqual(status["person_second_clock"], "frontcourt")
        estimates = pd.read_csv(self.sensitivity_dir / "component_estimates.csv")
        self.assertEqual(set(estimates["anomaly"]), {"season"})
        all_chance = estimates[estimates["measure"] == "shot_defender_distance"]
        self.assertEqual(set(all_chance["population"]), {"all"})
        primary_people = pd.read_csv(self.output_dir / "person_second_panel.csv")
        sensitivity_people = pd.read_csv(self.sensitivity_dir / "person_second_panel.csv")
        self.assertLess(len(sensitivity_people), len(primary_people))
        comparison = pd.read_csv(self.output_dir / "sensitivity_comparison.csv")
        self.assertEqual(len(comparison), 8)
        self.assertEqual(set(comparison["analysis"]), {"scenario", "mechanism"})
        report = (self.output_dir / "STAGE46_SCENARIO_REPORT.md").read_text(encoding="utf-8")
        self.assertIn("Primary versus sensitivity runs", report)


if __name__ == "__main__":
    unittest.main()

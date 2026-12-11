from __future__ import annotations

import unittest

import numpy as np
from scipy.special import ndtr

from scenarios.spec import MEASURE_REGISTRY, SCENARIOS
from scenarios.verdict import (
    ALPHA,
    contradiction_decisions,
    decide_component,
    scenario_verdicts,
)


class TestScenariosDecisionLayerNullCalibration(unittest.TestCase):
    def test_null_support_and_contradiction_family_rates(self):
        rng = np.random.default_rng(46095)
        components = [component for scenario in SCENARIOS for component in scenario.primary_components]
        self.assertEqual(len(components), 21)
        repetitions = 10_000
        false_scenario_support = 0
        false_scenario_contradiction = 0

        for _ in range(repetitions):
            decisions = []
            for component, estimate in zip(components, rng.normal(size=len(components))):
                margin = MEASURE_REGISTRY[component.measure].margin
                p_increase = float(ndtr(-estimate))
                p_decrease = float(ndtr(estimate))
                p_two_sided = float(2.0 * ndtr(-abs(estimate)))
                p_noninferiority = float(ndtr(-(estimate + margin)))
                p_nonsuperiority = float(ndtr(estimate - margin))
                row = {
                    "component": component.id,
                    "scenario": component.scenario,
                    "direction": component.direction,
                    "primary": component.primary,
                    "status": "ok",
                    "p_increase": p_increase,
                    "p_decrease": p_decrease,
                    "p_two_sided": p_two_sided,
                    "p_equivalence": max(p_noninferiority, p_nonsuperiority),
                    "p_noninferiority": p_noninferiority,
                    "p_nonsuperiority": p_nonsuperiority,
                }
                decisions.append(decide_component(row, component))

            contradictions = contradiction_decisions(decisions)
            verdicts = scenario_verdicts(decisions, contradictions)
            false_scenario_support += any(
                verdicts[scenario.id].supported for scenario in SCENARIOS if scenario.id != "A"
            )
            false_scenario_contradiction += any(
                verdict.contradicted for verdict in verdicts.values()
            )

        support_rate = false_scenario_support / repetitions
        contradiction_rate = false_scenario_contradiction / repetitions
        self.assertLessEqual(support_rate, ALPHA + 0.01)
        self.assertLessEqual(contradiction_rate, ALPHA + 0.01)

    def test_significant_change_inside_equivalence_margin_is_not_a_contradiction(self):
        components = [component for scenario in SCENARIOS for component in scenario.primary_components]
        decisions = []
        target = next(component for component in components if component.direction == "no_change")
        for component in components:
            row = {
                "component": component.id,
                "scenario": component.scenario,
                "direction": component.direction,
                "primary": True,
                "status": "ok",
                "p_increase": 0.9,
                "p_decrease": 0.9,
                "p_two_sided": 0.9,
                "p_equivalence": 0.9,
                "p_noninferiority": 0.9,
                "p_nonsuperiority": 0.9,
            }
            if component.id == target.id:
                margin = MEASURE_REGISTRY[component.measure].margin
                estimate, standard_error = margin / 2, margin / 20
                row.update({
                    "p_increase": 0.0,
                    "p_decrease": 1.0,
                    "p_two_sided": 0.000001,
                    "p_equivalence": 0.000001,
                })
                self.assertLess(estimate, margin)
                self.assertLess(standard_error, estimate)
            decisions.append(decide_component(row, component))

        contradictions = contradiction_decisions(decisions)
        verdicts = scenario_verdicts(decisions, contradictions)
        self.assertTrue(next(d for d in decisions if d.component == target.id).passes)
        self.assertFalse(contradictions[target.id].contradicts)
        self.assertTrue(all(not v.supported or not v.contradicted for v in verdicts.values()))


if __name__ == "__main__":
    unittest.main()

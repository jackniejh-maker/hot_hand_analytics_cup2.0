"""End-to-end scenario stage panel, contrast, verdict and artifact pipeline."""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from typing import Any, Optional

import numpy as np
import pandas as pd

from .contrasts import DEFAULT_SEED, build_component_inputs, run_components, results_table
from .coverage import OUTPUT_DIR
from .figures import write_figures
from .registry_check import write_registry_check
from .report import write_report
from .spec import COMPONENTS, SCENARIOS, MECHANISM_TRIGGER_TIERS, spec_hash, write_scenario_spec
from .verdict import apply_verdicts, mechanism_diagnostic_table, run_mechanism_contrasts

STATUS_FILE = "stage46_status.json"
COMPONENTS_FILE = "component_estimates.csv"
NULL_DRAWS_FILE = "null_draws.csv"
SCENARIOS_FILE = "scenario_verdicts.csv"
MECHANISM_FILE = "mechanism_diagnostic.csv"

_DIRECTIONAL = frozenset(("increase", "decrease"))


def _permutation_warnings(n_permutations: int) -> list[str]:
    warnings = []
    directional = [
        scenario.id for scenario in SCENARIOS
        if any(c.primary and c.direction in _DIRECTIONAL for c in scenario.components)
    ]
    if n_permutations < 120:
        warnings.append(
            "Permutation resolution cannot guarantee scenario support for scenarios "
            f"{', '.join(directional)} at this B; directional scenario support requires B >= 120."
        )
    if n_permutations < 420:
        warnings.append(
            "Permutation resolution cannot guarantee any primary contradiction verdict at this B; "
            "the 21-component Holm family requires B >= 420."
        )
    return warnings


def _build_panels(
    output_dir: str,
    anomaly: str,
    clock: str,
    hotness: Optional[str],
    tracking_dir: Optional[str],
    events_dir: Optional[str],
    aggregates_path: Optional[str],
) -> None:
    from .offball import write_opportunity_outputs
    from .shots import build_shot_panel, write_shot_panel
    from .touch import build_touch_panel, write_touch_panel

    shot_panel = build_shot_panel(
        hotness=hotness, tracking_dir=tracking_dir, events_dir=events_dir, anomaly=anomaly
    )
    write_shot_panel(output_dir, panel=shot_panel)
    touch_panel = build_touch_panel(
        hotness=hotness, tracking_dir=tracking_dir, events_dir=events_dir, anomaly=anomaly
    )
    write_touch_panel(output_dir, panel=touch_panel)
    write_opportunity_outputs(
        output_dir=output_dir,
        hotness=hotness,
        tracking_dir=tracking_dir,
        events_dir=events_dir,
        aggregates_path=aggregates_path,
        anomaly=anomaly,
        clock=clock,
    )
    write_registry_check(output_dir)


def _run_mechanism_diagnostics(inputs, n_permutations: int, seed: int,
                               progress: Optional[Callable[[str, int, int], None]]):
    results = []
    draws: dict[str, np.ndarray] = {}
    for tier in MECHANISM_TRIGGER_TIERS:
        tier_results, tier_draws = run_mechanism_contrasts(
            inputs, tier, n_permutations=n_permutations, seed=seed, progress=progress,
        )
        results.extend(tier_results)
        draws.update(tier_draws)
    return results, draws


def run_scenarios_analysis(
    output_dir: str | os.PathLike = OUTPUT_DIR,
    n_permutations: int = 1000,
    seed: int = DEFAULT_SEED,
    *,
    anomaly: str = "q",
    population: str = "usable",
    clock: str = "chance_start",
    hotness: Optional[str] = None,
    tracking_dir: Optional[str] = None,
    events_dir: Optional[str] = None,
    aggregates_path: Optional[str] = None,
    panels: Optional[Mapping[str, pd.DataFrame]] = None,
    progress: Optional[Callable[[str, int, int], None]] = None,
    make_figures: bool = True,
) -> dict[str, Any]:
    """Run all pre-registered components and diagnostics and write the complete artifact set."""
    if isinstance(n_permutations, bool) or int(n_permutations) != n_permutations or n_permutations < 1:
        raise ValueError(f"n_permutations must be a positive integer, got {n_permutations!r}.")
    if anomaly not in ("q", "season"):
        raise ValueError("anomaly must be 'q' or 'season'.")
    if population not in ("usable", "all"):
        raise ValueError("population must be 'usable' or 'all'.")
    if clock not in ("chance_start", "frontcourt"):
        raise ValueError("clock must be 'chance_start' or 'frontcourt'.")
    output_dir = os.fspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    started = time.perf_counter()

    if panels is None:
        _build_panels(output_dir, anomaly, clock, hotness, tracking_dir, events_dir, aggregates_path)
    else:
        panels = dict(panels)
        for name, frame in panels.items():
            path = os.path.join(output_dir, {
                "shot": "shot_panel.csv",
                "touch": "touch_panel.csv",
                "opportunity": "opportunity_panel.csv",
                "player_possession": "player_possession_panel.csv",
                "person_second": "person_second_panel.csv",
            }[name])
            frame.to_csv(path, index=False)
        write_registry_check(output_dir, panels)

    spec_path = os.path.join(output_dir, "SCENARIO_SPEC.md")
    rendered_hash = write_scenario_spec(spec_path)
    if rendered_hash != spec_hash():
        raise RuntimeError("The rendered scenario specification hash changed during the run.")

    inputs = build_component_inputs(
        output_dir, panels=panels, anomaly=anomaly, population=population, verify=True,
    )

    def report_progress(component_id: str, done: int, total: int) -> None:
        if progress is not None:
            progress(component_id, done, total)

    estimates, component_draws = run_components(
        COMPONENTS, inputs, n_permutations=int(n_permutations), seed=int(seed),
        progress=report_progress,
    )
    component_table, scenario_table = apply_verdicts(estimates)
    component_table["result_scope"] = np.where(
        component_table["primary"].astype(bool), "primary", "exploratory"
    )

    diagnostic_results, diagnostic_draws = _run_mechanism_diagnostics(
        inputs, int(n_permutations), int(seed), report_progress,
    )
    mechanism_table = mechanism_diagnostic_table(diagnostic_results)
    diagnostic_result_table = results_table(diagnostic_results)
    null_draws = pd.concat([component_draws, pd.DataFrame(diagnostic_draws)], axis=1)
    null_draws.index.name = "draw"

    component_table.to_csv(os.path.join(output_dir, COMPONENTS_FILE), index=False)
    null_draws.to_csv(os.path.join(output_dir, NULL_DRAWS_FILE))
    scenario_table.to_csv(os.path.join(output_dir, SCENARIOS_FILE), index=False)
    mechanism_table.to_csv(os.path.join(output_dir, MECHANISM_FILE), index=False)

    warnings = _permutation_warnings(int(n_permutations))
    run_status = {
        "status": "complete",
        "seed": int(seed),
        "n_permutations": int(n_permutations),
        "p_floor": 1.0 / (int(n_permutations) + 1),
        "anomaly": anomaly,
        "population": population,
        "person_second_clock": clock,
        "spec_hash": rendered_hash,
        "warnings": warnings,
        "panel_rows": {name: int(len(frame)) for name, frame in inputs.frames.items()},
        "component_count": int(len(component_table)),
        "primary_component_count": int(component_table["primary"].astype(bool).sum()),
        "diagnostic_contrast_count": int(len(diagnostic_result_table)),
        "scenario_count": int(len(scenario_table)),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "files": [
            COMPONENTS_FILE, NULL_DRAWS_FILE, SCENARIOS_FILE, MECHANISM_FILE,
            "opportunity_reconciliation.csv", "tier_coverage.csv", "SCENARIO_SPEC.md",
            "STAGE46_SCENARIO_REPORT.md",
        ],
    }
    with open(os.path.join(output_dir, STATUS_FILE), "w", encoding="utf-8", newline="\n") as handle:
        json.dump(run_status, handle, indent=2, sort_keys=True)
        handle.write("\n")

    write_report(
        output_dir, component_table, scenario_table, mechanism_table, rendered_hash, warnings,
    )
    if make_figures:
        figure_paths = write_figures(output_dir)
        run_status["files"].extend(os.path.basename(path) for path in figure_paths.values())
        with open(os.path.join(output_dir, STATUS_FILE), "w", encoding="utf-8", newline="\n") as handle:
            json.dump(run_status, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return {
        "status": run_status,
        "component_estimates": component_table,
        "null_draws": null_draws,
        "scenario_verdicts": scenario_table,
        "mechanism_diagnostic": mechanism_table,
        "diagnostic_estimates": diagnostic_result_table,
    }


def compare_sensitivity_runs(
    primary_dir: str | os.PathLike,
    sensitivity_dir: str | os.PathLike,
    label: str,
) -> pd.DataFrame:
    """Compare scenario verdicts and mechanism attributions across two completed runs."""
    primary_dir, sensitivity_dir = os.fspath(primary_dir), os.fspath(sensitivity_dir)
    primary_scenarios = pd.read_csv(os.path.join(primary_dir, SCENARIOS_FILE))
    sensitivity_scenarios = pd.read_csv(os.path.join(sensitivity_dir, SCENARIOS_FILE))
    primary_mechanisms = pd.read_csv(os.path.join(primary_dir, MECHANISM_FILE))
    sensitivity_mechanisms = pd.read_csv(os.path.join(sensitivity_dir, MECHANISM_FILE))
    records = []
    for left, right in (
        (primary_scenarios.set_index("scenario_id"), sensitivity_scenarios.set_index("scenario_id")),
        (primary_mechanisms.set_index("tier"), sensitivity_mechanisms.set_index("tier")),
    ):
        missing = sorted(set(left.index) ^ set(right.index))
        if missing:
            raise ValueError(f"Sensitivity run {label!r} has mismatched rows: {missing}.")
    for scenario_id, left in primary_scenarios.set_index("scenario_id").iterrows():
        right = sensitivity_scenarios.set_index("scenario_id").loc[scenario_id]
        primary_value, sensitivity_value = str(left["verdict"]), str(right["verdict"])
        records.append({
            "analysis": "scenario",
            "label": label,
            "id": scenario_id,
            "primary_result": primary_value,
            "sensitivity_result": sensitivity_value,
            "changed": primary_value != sensitivity_value,
        })
    for tier, left in primary_mechanisms.set_index("tier").iterrows():
        right = sensitivity_mechanisms.set_index("tier").loc[tier]
        primary_value, sensitivity_value = str(left["mechanism"]), str(right["mechanism"])
        records.append({
            "analysis": "mechanism",
            "label": label,
            "id": tier,
            "primary_result": primary_value,
            "sensitivity_result": sensitivity_value,
            "changed": primary_value != sensitivity_value,
        })
    return pd.DataFrame(
        records, columns=["analysis", "label", "id", "primary_result", "sensitivity_result", "changed"]
    )


def write_sensitivity_comparison(
    primary_dir: str | os.PathLike,
    sensitivity_dir: str | os.PathLike,
    label: str,
    output_dir: str | os.PathLike,
) -> pd.DataFrame:
    """Write the primary-versus-sensitivity table and refresh both generated reports."""
    primary_dir, sensitivity_dir = os.fspath(primary_dir), os.fspath(sensitivity_dir)
    with open(os.path.join(primary_dir, STATUS_FILE), encoding="utf-8") as handle:
        primary_status = json.load(handle)
    with open(os.path.join(sensitivity_dir, STATUS_FILE), encoding="utf-8") as handle:
        sensitivity_status = json.load(handle)
    if (primary_status.get("anomaly"), primary_status.get("population"),
            primary_status.get("person_second_clock")) != ("q", "usable", "chance_start"):
        raise ValueError("The reference run is not the pre-registered primary configuration.")
    if (primary_status.get("seed"), primary_status.get("n_permutations")) != (
        sensitivity_status.get("seed"), sensitivity_status.get("n_permutations")
    ):
        raise ValueError("Primary and sensitivity runs must use the same seed and permutation count.")
    comparison = compare_sensitivity_runs(primary_dir, sensitivity_dir, label)
    output_dir = os.fspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    comparison.to_csv(os.path.join(output_dir, "sensitivity_comparison.csv"), index=False)
    for run_dir in {primary_dir, sensitivity_dir}:
        estimates = pd.read_csv(os.path.join(run_dir, COMPONENTS_FILE))
        scenarios = pd.read_csv(os.path.join(run_dir, SCENARIOS_FILE))
        mechanisms = pd.read_csv(os.path.join(run_dir, MECHANISM_FILE))
        with open(os.path.join(run_dir, STATUS_FILE), encoding="utf-8") as handle:
            status = json.load(handle)
        write_report(
            run_dir, estimates, scenarios, mechanisms, status["spec_hash"],
            status.get("warnings", ()), comparison,
        )
    return comparison

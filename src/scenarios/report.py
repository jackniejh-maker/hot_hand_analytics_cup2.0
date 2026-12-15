"""Reproducible scenario stage reports rendered from saved result tables."""
from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Optional

import pandas as pd


REPORT_FILE = "STAGE46_SCENARIO_REPORT.md"


def _format(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float,)):
        return f"{value:.4g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(frame: pd.DataFrame, columns: Iterable[str]) -> str:
    selected = [column for column in columns if column in frame.columns]
    if not selected:
        return "_No rows._"
    values = [[_format(value) for value in row] for row in frame.loc[:, selected].itertuples(index=False, name=None)]
    header = "| " + " | ".join(selected) + " |"
    separator = "| " + " | ".join("---" for _ in selected) + " |"
    body = ["| " + " | ".join(row) + " |" for row in values]
    return "\n".join([header, separator, *body])


def render_report(
    component_estimates: pd.DataFrame,
    scenario_verdicts: pd.DataFrame,
    mechanism_diagnostic: pd.DataFrame,
    spec_hash: str,
    warnings: Iterable[str] = (),
    sensitivity_comparison: Optional[pd.DataFrame] = None,
) -> str:
    """Render a report using only the supplied estimate, verdict and diagnostic tables."""
    primary = component_estimates[
        component_estimates["primary"].astype(str).str.lower().isin(("true", "1"))
    ] if "primary" in component_estimates else component_estimates.iloc[0:0]
    exploratory = component_estimates[
        ~component_estimates["primary"].astype(str).str.lower().isin(("true", "1"))
    ] if "primary" in component_estimates else component_estimates.iloc[0:0]

    sections = [
        "# scenario analysis",
        "",
        "This report is generated from the saved scenario stage result tables. Scenario verdicts follow the frozen specification; secondary components are exploratory and do not enter either Holm family. Associations are observational and do not identify causal or psychological mechanisms.",
        "",
        f"**Specification SHA-256:** `{spec_hash}`",
        "",
        "## Permutation-resolution warnings",
        "",
    ]
    warning_list = list(warnings)
    sections.append("\n".join(f"- {warning}" for warning in warning_list) if warning_list else "_None recorded._")
    sections.extend([
        "",
        "## Scenario verdicts",
        "",
        _markdown_table(
            scenario_verdicts,
            ("scenario_id", "name", "verdict", "scenario_p", "scenario_p_holm",
             "n_primary", "n_passing", "n_contradicting", "n_insufficient"),
        ),
        "",
        "## Primary component estimates",
        "",
        _markdown_table(
            primary,
            ("component", "status", "estimate", "null_sd", "p_increase", "p_decrease",
             "p_two_sided", "support_p", "contradiction_p", "contradiction_p_holm",
             "n", "n_offset_excluded"),
        ),
        "",
        "## Exploratory secondary components",
        "",
        _markdown_table(
            exploratory,
            ("component", "status", "estimate", "null_sd", "p_increase", "p_decrease",
             "p_two_sided", "n", "n_offset_excluded", "result_scope"),
        ),
        "",
        "## Access-mechanism diagnostic",
        "",
        "The diagnostic is separate from the scenario verdicts and is not included in either Holm family.",
        "",
        _markdown_table(
            mechanism_diagnostic,
            ("tier", "triggered", "trigger_components", "mechanism",
             "access_reading", "off_ball_pressure_reading",
             "passes_per_open_second_reading", "access_after_lineup_reading"),
        ),
    ])
    if sensitivity_comparison is not None:
        sections.extend([
            "",
            "## Primary versus sensitivity runs",
            "",
            _markdown_table(
                sensitivity_comparison,
                ("analysis", "label", "id", "primary_result", "sensitivity_result", "changed"),
            ),
        ])
    sections.append("")
    return "\n".join(sections)


def write_report(
    output_dir: str | os.PathLike,
    component_estimates: pd.DataFrame,
    scenario_verdicts: pd.DataFrame,
    mechanism_diagnostic: pd.DataFrame,
    spec_hash: str,
    warnings: Iterable[str] = (),
    sensitivity_comparison: Optional[pd.DataFrame] = None,
) -> str:
    """Write :data:`REPORT_FILE` from already-saved analysis tables."""
    output_dir = os.fspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, REPORT_FILE)
    report = render_report(
        component_estimates, scenario_verdicts, mechanism_diagnostic, spec_hash,
        warnings, sensitivity_comparison,
    )
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(report)
    return path

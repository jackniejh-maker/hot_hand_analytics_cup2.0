"""Registry-completeness check for the scenario stage panels.

Every pre-registered measure in ``scenarios.spec.MEASURE_REGISTRY`` names its
panel, and its outcome (the measure name), controls, factors and offset are
columns of that panel. :func:`check_registry_completeness` checks that each of
those columns exists in the panel and holds at least one value, together with
the anomaly columns ``scenarios.anomaly.ANOMALY_COLUMNS`` (``z``, ``tier``,
``n_prior``, ``prior_makes``, ``prior_make_streak``) that the group predicates
read on every panel. It also checks that the measure rows cover exactly
``scenarios.spec.PANEL_COLUMNS``, and confirms by name the two columns added
last: ``current_residual`` on the shot panel and ``n_def_within_6ft_start``
on the touch panel (:data:`CONFIRMED_COLUMNS`).

The report (``output/scenarios/registry_check.csv``, :data:`REPORT_COLUMNS`) has
one row per (panel, measure, role, column):

``panel``, ``measure``
    The registry measure, or an empty measure for the anomaly rows.
``role``
    ``outcome``, ``control``, ``factor``, ``offset`` or ``anomaly``.
``column``, ``present``
    The column, and whether the panel has it.
``n_rows``, ``n_nonnull``, ``share_nonnull``
    Panel rows, those with a value in the column, and their share (0 when
    the column is absent).
``ok``
    ``present`` and ``n_nonnull > 0``.

Rows follow registry order (outcome, controls, factors, offset), then the
anomaly rows per panel in ``scenarios.spec.PANELS`` order.

The panels are read from the CSVs the panel writers put in ``output/scenarios/``
(:data:`PANEL_FILES`), reading only the checked columns. To run the check and
write the report::

    python -c "from scenarios.registry_check import write_registry_check; write_registry_check()"
"""
from __future__ import annotations

import os
from collections.abc import Mapping

import pandas as pd

from .anomaly import ANOMALY_COLUMNS
from .coverage import OUTPUT_DIR
from .spec import MEASURE_REGISTRY, PANEL_COLUMNS, PANELS

PANEL_FILES: Mapping[str, str] = {
    "shot": "shot_panel.csv",
    "touch": "touch_panel.csv",
    "opportunity": "opportunity_panel.csv",
    "player_possession": "player_possession_panel.csv",
    "person_second": "person_second_panel.csv",
}
REGISTRY_CHECK_FILE = "registry_check.csv"
REGISTRY_CHECK_CSV = os.path.join(OUTPUT_DIR, REGISTRY_CHECK_FILE)
REPORT_COLUMNS: tuple[str, ...] = (
    "panel", "measure", "role", "column", "present", "n_rows", "n_nonnull", "share_nonnull", "ok",
)
# Columns confirmed by name: (panel, measure) pairs that must be registered and resolve.
CONFIRMED_COLUMNS: tuple[tuple[str, str], ...] = (
    ("shot", "current_residual"),
    ("touch", "n_def_within_6ft_start"),
)


class RegistryCheckError(ValueError):
    """A registry column is missing from its panel or holds no value; ``report`` has every row."""

    def __init__(self, message: str, report: pd.DataFrame):
        super().__init__(message)
        self.report = report


def required_columns() -> list[tuple[str, str, str, str]]:
    """``(panel, measure, role, column)`` for every column the check reads, in report order."""
    wanted: list[tuple[str, str, str, str]] = []
    for measure in MEASURE_REGISTRY.values():
        wanted.append((measure.panel, measure.name, "outcome", measure.name))
        wanted.extend((measure.panel, measure.name, "control", c) for c in measure.controls)
        wanted.extend((measure.panel, measure.name, "factor", c) for c in measure.factors)
        if measure.offset:
            wanted.append((measure.panel, measure.name, "offset", measure.offset))
    for panel in PANELS:
        listed = {column for p, _, _, column in wanted if p == panel}
        if listed != set(PANEL_COLUMNS[panel]):
            raise RuntimeError(
                f"The registry rows of panel {panel!r} do not match scenarios.spec.PANEL_COLUMNS."
            )
    for panel in PANELS:
        wanted.extend((panel, "", "anomaly", column) for column in ANOMALY_COLUMNS)
    for panel, name in CONFIRMED_COLUMNS:
        measure = MEASURE_REGISTRY.get(name)
        if measure is None or measure.panel != panel:
            raise RuntimeError(f"{name!r} is not a registered measure of the {panel} panel.")
    return wanted


def check_registry_completeness(panels: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Report whether every registry column resolves to a column with values in its panel.

    ``panels`` maps each name in ``scenarios.spec.PANELS`` to that panel (a
    DataFrame with at least the checked columns); a panel left out counts
    as having none of its columns. Returns the report described in the
    module docstring. Raises :class:`RegistryCheckError`, carrying the
    report, when any row is not ``ok``.
    """
    rows = []
    for panel_name, measure, role, column in required_columns():
        panel = panels.get(panel_name)
        present = panel is not None and column in panel.columns
        n_rows = 0 if panel is None else len(panel)
        n_nonnull = int(panel[column].notna().sum()) if present else 0
        rows.append({
            "panel": panel_name,
            "measure": measure,
            "role": role,
            "column": column,
            "present": present,
            "n_rows": n_rows,
            "n_nonnull": n_nonnull,
            "share_nonnull": n_nonnull / n_rows if n_rows else 0.0,
            "ok": present and n_nonnull > 0,
        })
    report = pd.DataFrame(rows, columns=list(REPORT_COLUMNS))
    failed = report[~report["ok"]]
    if len(failed):
        listed = "; ".join(
            f"{r.panel}.{r.column} ({r.role} of {r.measure or 'anomaly'}: "
            f"{'no values' if r.present else 'absent'})"
            for r in failed.itertuples()
        )
        raise RegistryCheckError(f"{len(failed)} registry columns do not resolve: {listed}", report)
    return report


def load_written_panels(output_dir: str | os.PathLike = OUTPUT_DIR) -> dict[str, pd.DataFrame]:
    """The written panel CSVs of ``output_dir``, with only the columns the check reads.

    A panel whose file is missing is left out, so the check reports its
    columns as absent.
    """
    wanted: dict[str, set[str]] = {}
    for panel, _, _, column in required_columns():
        wanted.setdefault(panel, set()).add(column)
    panels = {}
    for panel, filename in PANEL_FILES.items():
        path = os.path.join(os.fspath(output_dir), filename)
        if os.path.exists(path):
            columns = wanted.get(panel, set())
            panels[panel] = pd.read_csv(path, usecols=lambda c: c in columns, low_memory=False)
    return panels


def write_registry_check(
    output_dir: str | os.PathLike = OUTPUT_DIR,
    panels: Mapping[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Run :func:`check_registry_completeness` and write ``registry_check.csv``.

    ``panels`` defaults to :func:`load_written_panels` of ``output_dir``.
    The report is written only when every row is ``ok``; otherwise
    :class:`RegistryCheckError` is raised and nothing is written. Returns
    the report.
    """
    if panels is None:
        panels = load_written_panels(output_dir)
    report = check_registry_completeness(panels)
    output_dir = os.fspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    report.to_csv(os.path.join(output_dir, REGISTRY_CHECK_FILE), index=False)
    return report

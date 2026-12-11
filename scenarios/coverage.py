"""Tier coverage table for the scenario stage.

``output/scenarios/tier_coverage.csv`` counts, for each panel and each anomaly
definition, the rows in each tier and the rows without a tier. A row without a
tier is excluded from every tier contrast, so the table shows
how much of each panel the contrasts can use. The shot panel is written first;
later steps add the opportunity, touch and other panels with
:func:`update_tier_coverage`, which replaces the rows of the panels it is given
and keeps the rest of the file.

Columns (:data:`COVERAGE_COLUMNS`), one row per panel, anomaly definition and
tier:

``panel``
    Panel name. The design's panels (:data:`PANEL_ORDER`: ``shot``, ``touch``,
    ``opportunity``, ``player_possession``, ``person_second``) come first in
    that order; any other name sorts after them alphabetically.
``anomaly``
    ``q`` (z_q from ``p_primary``, primary) or ``season`` (z_season from
    ``zone_ability_fg_pct``, sensitivity): the keys of
    :data:`scenarios.anomaly.ANOMALY_DEFINITIONS`.
``tier``
    ``reference``, ``ordinary``, ``moderate``, ``far`` or ``undefined``, in
    that order (:data:`COVERAGE_TIERS`). Every panel and definition has all
    five rows; an empty tier has ``n = 0``.
``n``
    Rows of the panel in the tier.
``share``
    ``n`` divided by the panel's row count, so the five shares of a panel and
    definition sum to 1 (NaN for an empty panel).
``n_few_prior_shots``
    Undefined rows with fewer than ``MIN_PRIOR_SHOTS_FOR_TIER`` (3) prior
    shots in the player-game. 0 on the four tier rows.
``n_zero_variance``
    Undefined rows with at least 3 prior shots. :mod:`scenarios.anomaly` leaves
    such a row without a tier only when ``sum p (1 - p)`` over its prior shots
    is 0, so ``z`` is undefined. 0 on the four tier rows; on
    the ``undefined`` row the two counts add up to ``n``.

Rewriting the file with the same contents gives the same bytes: rows are
sorted by panel, definition and tier, and stored values are read back exactly.

To write the shot-panel rows::

    python -c "from scenarios.coverage import write_shot_tier_coverage; write_shot_tier_coverage()"
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ingest.config import PROJECT_ROOT
from permutation.permutation import ShotTable

from .anomaly import ANOMALY_DEFINITIONS, MIN_PRIOR_SHOTS_FOR_TIER, TIERS, attach_anomaly

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output/scenarios")
TIER_COVERAGE_CSV = os.path.join(OUTPUT_DIR, "tier_coverage.csv")

UNDEFINED_TIER = "undefined"
COVERAGE_TIERS: tuple[str, ...] = TIERS + (UNDEFINED_TIER,)
COVERAGE_COLUMNS: tuple[str, ...] = (
    "panel", "anomaly", "tier", "n", "share", "n_few_prior_shots", "n_zero_variance",
)
PANEL_ORDER: tuple[str, ...] = ("shot", "touch", "opportunity", "player_possession", "person_second")
ANOMALY_ORDER: tuple[str, ...] = tuple(ANOMALY_DEFINITIONS)
SHOT_PANEL = "shot"

_KEY_COLUMNS = ["panel", "anomaly", "tier"]


def tier_counts(
    panel: pd.DataFrame,
    panel_name: str,
    anomaly: str,
    tier_col: str = "tier",
    n_prior_col: str = "n_prior",
) -> pd.DataFrame:
    """Coverage rows of one panel for one anomaly definition.

    ``panel`` carries the output of :func:`scenarios.anomaly.attach_anomaly`:
    ``tier_col`` holds a label from ``TIERS`` or a missing value (None or NaN)
    and ``n_prior_col`` the number of prior shots. Returns five rows with the
    columns :data:`COVERAGE_COLUMNS`, one per entry of :data:`COVERAGE_TIERS`.

    Raises ``ValueError`` for an empty ``panel_name``, an anomaly name that is
    not a key of ``ANOMALY_DEFINITIONS``, a missing column, a tier label
    outside ``TIERS``, a missing ``n_prior``, or a row that has a tier with
    fewer than 3 prior shots.
    """
    if not isinstance(panel_name, str) or not panel_name:
        raise ValueError("panel_name must be a non-empty string.")
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(
            f"Unknown anomaly definition {anomaly!r}; expected one of {list(ANOMALY_DEFINITIONS)}."
        )
    missing = [c for c in (tier_col, n_prior_col) if c not in panel.columns]
    if missing:
        raise ValueError(f"tier_counts needs panel columns {missing}.")

    tier = panel[tier_col]
    undefined = tier.isna().to_numpy(dtype=bool)
    labels = tier[~undefined]
    unknown = set(labels.tolist()) - set(TIERS)
    if unknown:
        raise ValueError(f"{tier_col} holds labels outside {list(TIERS)}: {sorted(map(repr, unknown))}.")
    n_prior = pd.to_numeric(panel[n_prior_col], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if np.isnan(n_prior).any():
        raise ValueError(f"{n_prior_col} has missing or non-numeric values.")
    few_prior = n_prior < MIN_PRIOR_SHOTS_FOR_TIER
    tiered_early = few_prior & ~undefined
    if tiered_early.any():
        raise ValueError(
            f"{int(tiered_early.sum())} rows have a tier with fewer than "
            f"{MIN_PRIOR_SHOTS_FOR_TIER} prior shots."
        )

    counts = {label: int((labels == label).sum()) for label in TIERS}
    counts[UNDEFINED_TIER] = int(undefined.sum())
    n_few_prior = int((undefined & few_prior).sum())
    total = len(panel)
    rows = [
        {
            "panel": panel_name,
            "anomaly": anomaly,
            "tier": label,
            "n": counts[label],
            "share": counts[label] / total if total else np.nan,
            "n_few_prior_shots": n_few_prior if label == UNDEFINED_TIER else 0,
            "n_zero_variance": counts[UNDEFINED_TIER] - n_few_prior if label == UNDEFINED_TIER else 0,
        }
        for label in COVERAGE_TIERS
    ]
    return pd.DataFrame(rows, columns=list(COVERAGE_COLUMNS))


def anomaly_tier_rows(panel: pd.DataFrame, panel_name: str, shots: ShotTable) -> pd.DataFrame:
    """Coverage rows of ``panel`` for every anomaly definition.

    Attaches each definition in ``ANOMALY_DEFINITIONS`` with
    :func:`scenarios.anomaly.attach_anomaly` (``panel`` needs ``gameId``,
    ``canonical_player_id`` and ``reference_frame``) and counts its tiers with
    :func:`tier_counts`. ``panel`` itself is not changed.
    """
    tables = []
    for anomaly, p_expected_col in ANOMALY_DEFINITIONS.items():
        suffix = f"_{anomaly}"
        attached = attach_anomaly(panel, shots, p_expected_col, suffix=suffix)
        tables.append(tier_counts(
            attached, panel_name, anomaly, tier_col=f"tier{suffix}", n_prior_col=f"n_prior{suffix}",
        ))
    return pd.concat(tables, ignore_index=True)


def update_tier_coverage(path: str | os.PathLike, rows: pd.DataFrame) -> pd.DataFrame:
    """Write ``rows`` into the coverage CSV at ``path``, replacing their panels' old rows.

    Each panel named in ``rows`` loses all its earlier rows, for every anomaly
    definition; rows of other panels are kept unchanged. The table is sorted
    by panel (:data:`PANEL_ORDER`, then other names alphabetically), anomaly
    definition (:data:`ANOMALY_ORDER`) and tier (:data:`COVERAGE_TIERS`).
    Missing parent directories are created. Returns the table as written.

    Raises ``ValueError`` when ``rows`` or the existing file has columns other
    than :data:`COVERAGE_COLUMNS`, an unknown tier or anomaly name, a missing
    panel name, a repeated (panel, anomaly, tier) row, or a panel and
    definition without exactly the five tier rows. Nothing is written then.
    """
    path = os.fspath(path)
    rows = _validated(rows, "rows")
    combined = rows
    if os.path.exists(path):
        # round_trip parsing keeps stored shares exact, so a rewrite is byte-stable.
        existing = _validated(pd.read_csv(path, float_precision="round_trip"), path)
        kept = existing[~existing["panel"].isin(set(rows["panel"]))]
        if len(kept):
            combined = pd.concat([kept, rows], ignore_index=True)
    combined = _sorted(_validated(combined, f"{path} after the update"))
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    combined.to_csv(path, index=False)
    return combined


def shot_tier_rows(shot_panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Coverage rows of the shot panel for both anomaly definitions.

    ``shot_panel`` defaults to :func:`scenarios.shots.build_shot_panel` (the
    1,459 shots of the 10 tracked games), which loads the hotness
    dataset, the dynamic events and the shots' release frames. The shots form
    their own shot table, so each shot's anomaly uses only the player's shots
    with an earlier ``startFrame``.
    """
    if shot_panel is None:
        # Imported here so that panel modules can import this module without a cycle.
        from .shots import build_shot_panel

        shot_panel = build_shot_panel()
    return anomaly_tier_rows(shot_panel, SHOT_PANEL, ShotTable(shot_panel))


def write_shot_tier_coverage(
    path: str | os.PathLike = TIER_COVERAGE_CSV,
    shot_panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Write the shot panel's coverage rows to ``path`` (default :data:`TIER_COVERAGE_CSV`).

    Rows of other panels already in the file are kept. Returns the whole table
    as written.
    """
    return update_tier_coverage(path, shot_tier_rows(shot_panel))


def _validated(table: pd.DataFrame, source: str) -> pd.DataFrame:
    """``table`` with its columns in :data:`COVERAGE_COLUMNS` order, after the format checks."""
    if len(table.columns) != len(COVERAGE_COLUMNS) or set(table.columns) != set(COVERAGE_COLUMNS):
        raise ValueError(f"{source}: expected columns {list(COVERAGE_COLUMNS)}, found {list(table.columns)}.")
    table = table.loc[:, list(COVERAGE_COLUMNS)]
    if table["panel"].isna().any():
        raise ValueError(f"{source}: some rows have no panel name.")
    for column, allowed in (("tier", COVERAGE_TIERS), ("anomaly", ANOMALY_ORDER)):
        unknown = set(table[column].tolist()) - set(allowed)
        if unknown:
            raise ValueError(f"{source}: {column} values outside {list(allowed)}: {sorted(map(repr, unknown))}.")
    repeated = table.duplicated(_KEY_COLUMNS)
    if repeated.any():
        first = table.loc[repeated, _KEY_COLUMNS].iloc[0].tolist()
        raise ValueError(f"{source}: (panel, anomaly, tier) rows repeat, e.g. {first}.")
    sizes = table.groupby(["panel", "anomaly"]).size()
    incomplete = sizes[sizes != len(COVERAGE_TIERS)]
    if len(incomplete):
        raise ValueError(
            f"{source}: each panel and anomaly definition needs the {len(COVERAGE_TIERS)} tier rows "
            f"{list(COVERAGE_TIERS)}; incomplete: {[tuple(k) for k in incomplete.index]}."
        )
    return table


def _sorted(table: pd.DataFrame) -> pd.DataFrame:
    """Rows ordered by panel, anomaly definition and tier, with a fresh index."""
    keyed = table.assign(
        _panel_rank=[PANEL_ORDER.index(p) if p in PANEL_ORDER else len(PANEL_ORDER) for p in table["panel"]],
        _anomaly_rank=[ANOMALY_ORDER.index(a) for a in table["anomaly"]],
        _tier_rank=[COVERAGE_TIERS.index(t) for t in table["tier"]],
    )
    keyed = keyed.sort_values(["_panel_rank", "panel", "_anomaly_rank", "_tier_rank"], kind="mergesort")
    return keyed.loc[:, list(COVERAGE_COLUMNS)].reset_index(drop=True)

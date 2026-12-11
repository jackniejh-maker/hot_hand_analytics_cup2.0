"""Shot-level measures for the scenario stage.

The shot panel has one row per field-goal attempt: the hotness dataset
(1,459 shots in the 10 tracked games) with the columns below added by
:func:`attach_shot_measures`. Field meanings follow the SkillCorner data
dictionary (``opendata-basketball/docs/data_dictionary/shots.md``, ``isolations.md`` and
``drives.md``).

``catch_and_shoot``
    0/1 copy of the vendor ``catchAndShoot`` flag (``releaseTime <= 1.5 s`` or
    ``complexShotType == "catchAndShoot"``).
``touch_has_iso``
    1 when the shot's touch has an isolation, or a drive with
    ``category == "iso"``, joined on ``touchId``. A shot without a touch has no
    linked action, so the flag is 0.
``self_created``
    not catch-and-shoot, and ``complexShotType`` in
    :data:`SELF_CREATED_TYPES` or ``touch_has_iso``.
``three_attempt``
    0/1 from the shot's ``three`` field.
``n_def_within_6ft_release``
    the chance's defenders (``chances.defPlayerIds``) within
    6 ft of the shooter in the tracking frame at release.
``early_clock``
    ``shotClock >= 14`` seconds.
``release_time``
    The shot's ``releaseTime``: seconds from the start of the touch to release.
``shot_defender_distance``
    The permutation stage's tracked distance from the shooter to the nearest defender at
    the shot start (``tracking_defender_distance_start`` in
    ``permutation.tracking.build_tracking_panels``), computed by the same function
    on the same frame.
``current_residual``
    ``Y_raw - p_primary`` of the shot itself, equal to the
    Hotness stage ``residual_primary``.
``contested``
    The vendor flag with blocked shots set to missing, as in
    ``permutation.analysis.prepare_stage45_data``: a block is always a miss, so
    counting it as contested would partly measure the result. The column keeps
    boolean values (True/False, NaN when missing) because that function's
    parser turns float 0/1 into missing.
``reference_frame``
    The shot's ``startFrame``, the reference point
    :func:`scenarios.anomaly.attach_anomaly` reads the anomaly before.

The shots table's ``startFrame`` is the release frame (``shots.md``), so the
Permutation stage "shot-start" distance and the release-frame defender count use the
same frame. ``p_primary``, ``catchAndShoot``, ``distance``, ``shotClock`` and
the controls are carried unchanged.

Permutation: every measure column is an attribute of its shot, as are shot
distance and shot clock, so all of them move with their shot under the
within-player-game permutation (:data:`SHOT_MOVING_COLUMNS`). The base
controls and factors describe the slot and stay fixed. Only
``current_residual`` contains the shot result, deliberately (Scenario E's
efficiency outcome); the behavior and defense measures do not.

Missing inputs give missing values, never a fabricated 0 or 1.
``self_created`` uses three-valued logic, so it is missing only when a missing
input could change the answer: a catch-and-shoot shot is not self-created even
when its shot type is unknown. ``tracking_missing_reason`` records why the two
tracking measures are missing (:data:`TRACKING_MISSING_REASONS`, the reasons of
``scenarios.touch``), None when they are measured.

Anomaly (:func:`attach_shot_anomaly`): the shots form their own shot table,
and ``scenarios.anomaly.attach_anomaly`` reads each shot's anomaly before its
``reference_frame`` (its own release frame), so ``k`` is the shot's own slot
in its player-game and the anomaly uses only strictly earlier shots. The
active definition fills ``z``, ``tier``, ``n_prior``, ``prior_makes`` and
``prior_make_streak`` (z_q by default, z_season in the season-anomaly sensitivity run), followed by both definitions with the suffixes ``_q`` and
``_season``. The hotness stage ``prior_make_streak`` column is replaced by the
anomaly one, which equals it wherever hotness stage defines it (Hotness stage leaves a
player's first shot of the game missing; the anomaly gives 0).

Outputs (:func:`write_shot_panel`), in ``output/scenarios/``:

``shot_panel.csv``
    :func:`shot_panel_table`: one row per shot, the columns
    :data:`SHOT_PANEL_COLUMNS` in that order, rows sorted by ``gameId``,
    ``startFrame`` and ``shotId``.
``shot_coverage.csv``
    :func:`shot_coverage`: per measure, for all shots and for usable-chance
    shots, the non-null count and share, the mean, minimum and maximum, the
    count of 1s for flags, a release-time data check and the reasons for
    missing tracking values, in the layout of ``touch_coverage.csv``.
``tier_coverage.csv``
    The ``shot`` rows for both anomaly definitions; other panels' rows are
    kept.

To write the outputs::

    python -c "from scenarios.shots import write_shot_panel; write_shot_panel()"
"""
from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from ingest.canonicalize import CanonicalizationResult, build_canonicalization
from ingest.config import MATCHES_DIR, PROJECT_ROOT, discover_paths
from ingest.loading import load_dynamic_events, load_player_id_aliases
from permutation.permutation import ShotTable
from .anomaly import ANOMALY_COLUMNS, ANOMALY_DEFINITIONS, attach_anomaly
from .coverage import OUTPUT_DIR, TIER_COVERAGE_CSV, tier_counts, update_tier_coverage
from .spec import MEASURE_REGISTRY, PANEL_COLUMNS
from ._shared import check_canonical_ids, is_missing as _is_missing
from permutation.tracking import (
    BASE_COVARIATES,
    SHOT_CONTEXT_CONTROLS,
    SHOT_FACTORS,
    TRACKING_SUFFIX,
    _find_dynamic_events_path,
    _frame_player,
    _load_event_frames,
    _nearest_defender_distance,
    discover_tracking_files,
)

SELF_CREATED_TYPES = frozenset({"dribblePullUp", "stepback", "shakeAndRaise", "offMove"})
ISO_DRIVE_CATEGORY = "iso"
EARLY_CLOCK_SECONDS = 14.0
DEFENDER_RADIUS_FT = 6.0

# Model columns under their hotness stage / permutation stage names. Every shot measure
# controls for player FG% and minutes played before the shot (SHOT_CONTROLS),
# with the factors SHOT_FACTORS (gameId, period, quarter_third).
# the primary specification for shot-start defender distance
# adds shot distance and shot clock (SHOT_CONTEXT_CONTROLS), permutation stage's
# shot-context model. SHOT_CONTEXT_CONTROLS and SHOT_FACTORS are re-exported
# from permutation.tracking.
SHOT_CONTROLS: tuple[str, ...] = BASE_COVARIATES
SHOT_DEFENDER_DISTANCE_PRIMARY_CONTROLS: tuple[str, ...] = SHOT_CONTROLS + SHOT_CONTEXT_CONTROLS

# Outcome columns the shot panel provides.
SHOT_MEASURE_COLUMNS: tuple[str, ...] = (
    "p_primary",
    "current_residual",
    "self_created",
    "catch_and_shoot",
    "contested",
    "three_attempt",
    "shot_defender_distance",
    "n_def_within_6ft_release",
    "early_clock",
    "release_time",
)
# Shot attributes: they move with their shot under permutation.
SHOT_MOVING_COLUMNS: tuple[str, ...] = SHOT_MEASURE_COLUMNS + SHOT_CONTEXT_CONTROLS

REQUIRED_SHOT_COLUMNS: tuple[str, ...] = tuple(dict.fromkeys((
    "shotId", "gameId", "chanceId", "touchId", "startFrame", "shooterId",
    "canonical_player_id", "Y_raw", "p_primary", "catchAndShoot", "complexShotType",
    "three", "shotClock", "releaseTime", "contested", "contestLevel",
    *SHOT_CONTROLS, *SHOT_CONTEXT_CONTROLS, *SHOT_FACTORS,
)))

HOTNESS_HOTNESS_CSV = os.path.join(PROJECT_ROOT, "output/hotness", "stage4_hotness_dataset.csv")

# Values of tracking_missing_reason, in the order they are checked (as in scenarios.touch).
TRACKING_MISSING_REASONS: tuple[str, ...] = (
    "no_frame", "no_chance", "player_absent", "no_defenders_listed", "no_defender_in_frame",
)
# Measures read from the tracking frame at release; the others come from the event tables.
SHOT_TRACKING_MEASURES: tuple[str, ...] = ("shot_defender_distance", "n_def_within_6ft_release")
SHOT_FLAG_MEASURES: tuple[str, ...] = (
    "self_created", "catch_and_shoot", "contested", "three_attempt", "early_clock",
)
SHOT_COUNT_MEASURES: tuple[str, ...] = ("n_def_within_6ft_release",)
# Usable chance: qualityIndex >= 3.
USABLE_QUALITY_INDEX_MIN = 3

# Layout of shot_panel.csv.
SHOT_ID_COLUMNS: tuple[str, ...] = (
    "shotId", "gameId", "period", "chanceId", "possessionId", "touchId", "startFrame",
    "reference_frame", "shooterId", "canonical_player_id",
)
# Hotness stage inputs a contrast or a rebuilt ShotTable needs: the result, both
# expected-make probabilities and the raw fields behind the measures.
SHOT_INPUT_COLUMNS: tuple[str, ...] = (
    "Y_raw", "residual_primary", "zone_ability_fg_pct",
    "catchAndShoot", "complexShotType", "three", "contestLevel", "releaseTime",
)
SHOT_CONTEXT_COLUMNS: tuple[str, ...] = (
    "touch_has_iso", "chance_qualityIndex", "chance_usable", "tracking_missing_reason",
)
SHOT_HISTORY_COLUMNS: tuple[str, ...] = ("group", "k")
# The active anomaly definition without a suffix, then every definition with one.
SHOT_ANOMALY_COLUMNS: tuple[str, ...] = ANOMALY_COLUMNS + tuple(
    f"{name}_{definition}" for definition in ANOMALY_DEFINITIONS for name in ANOMALY_COLUMNS
)
SHOT_PANEL_COLUMNS: tuple[str, ...] = tuple(dict.fromkeys((
    *SHOT_ID_COLUMNS, *SHOT_FACTORS, *SHOT_CONTROLS, *SHOT_CONTEXT_CONTROLS,
    *SHOT_INPUT_COLUMNS, *SHOT_MEASURE_COLUMNS, *SHOT_CONTEXT_COLUMNS,
    *SHOT_HISTORY_COLUMNS, *SHOT_ANOMALY_COLUMNS,
)))
SHOT_SORT_COLUMNS: tuple[str, ...] = ("gameId", "startFrame", "shotId")

# Outputs of write_shot_panel.
SHOT_PANEL = "shot"  # the panel's name in scenarios.spec and in tier_coverage.csv
SHOT_PANEL_FILE = "shot_panel.csv"
SHOT_COVERAGE_FILE = "shot_coverage.csv"
SHOT_PANEL_CSV = os.path.join(OUTPUT_DIR, SHOT_PANEL_FILE)
SHOT_COVERAGE_CSV = os.path.join(OUTPUT_DIR, SHOT_COVERAGE_FILE)
SHOT_COVERAGE_COLUMNS: tuple[str, ...] = (
    "measure", "source", "kind", "registered", "population", "primary",
    "n_shots", "n_nonnull", "share_nonnull", "mean", "min", "max", "n_ones",
    "threshold", "n_above_threshold", "missing_reasons",
)
COVERAGE_POPULATIONS: tuple[str, ...] = ("all", "usable")
# A release time longer than a full shot clock means the touch started in dead time.
SHOT_CLOCK_SECONDS = 24.0
COVERAGE_THRESHOLDS: Mapping[str, float] = MappingProxyType({"release_time": SHOT_CLOCK_SECONDS})

_TRUE_TEXT = frozenset({"true", "1", "1.0"})
_FALSE_TEXT = frozenset({"false", "0", "0.0"})
# Largest |current_residual - residual_primary| accepted as equal.
_RESIDUAL_TOLERANCE = 1e-9


def defender_distances(
    frame: Mapping[str, Any], player_id: int, defender_ids: Iterable[int]
) -> np.ndarray | None:
    """Distances (ft) from a player to each listed defender in one tracking frame.

    Only defenders present in the frame are measured. Returns None when the
    player is not in the frame or none of the defenders is, the same cases in
    which ``permutation.tracking._nearest_defender_distance`` returns no distance.
    """
    player = _frame_player(frame, int(player_id))
    if player is None:
        return None
    px, py = player["xyz"][:2]
    wanted = {int(v) for v in defender_ids}
    distances = [
        float(np.hypot(px - other["xyz"][0], py - other["xyz"][1]))
        for side in ("homePlayers", "awayPlayers")
        for other in frame.get(side, [])
        if int(other.get("playerId", -1)) in wanted
    ]
    return np.asarray(distances) if distances else None


def count_defenders_within(
    frame: Mapping[str, Any],
    player_id: int,
    defender_ids: Iterable[int],
    radius_ft: float = DEFENDER_RADIUS_FT,
) -> float:
    """Number of listed defenders at most ``radius_ft`` from the player; NaN if unmeasurable."""
    distances = defender_distances(frame, player_id, defender_ids)
    if distances is None:
        return np.nan
    return float(np.count_nonzero(distances <= radius_ft))


def touches_with_iso(game_events: Mapping[str, list]) -> set[str]:
    """``touchId`` values of one game's touches with an isolation or an iso-category drive."""
    touches = {r["touchId"] for r in game_events["isolations"] if r.get("touchId") is not None}
    touches.update(
        r["touchId"] for r in game_events["drives"]
        if r.get("touchId") is not None and r.get("category") == ISO_DRIVE_CATEGORY
    )
    return touches


def self_created_flag(catch_and_shoot, complex_shot_type, touch_has_iso) -> np.ndarray:
    """As 0/1 floats, NaN where a missing input decides the answer.

    ``self_created = (not catch_and_shoot) and (complex_shot_type in
    SELF_CREATED_TYPES or touch_has_iso)``, evaluated with three-valued logic:
    a False operand settles an "and" and a True operand settles an "or" even
    when the other operand is missing. A catch-and-shoot shot is therefore 0
    whatever its type, and a shot that is neither a listed type nor on an
    isolation touch is 0 even if its catch-and-shoot flag is missing.
    Flags may be bools, 0/1 numbers or "True"/"False" text; missing values
    are None or NaN.
    """
    not_catch = 1.0 - _as_flag(catch_and_shoot, "catch_and_shoot")
    types = pd.Series(complex_shot_type, dtype=object).to_numpy()
    listed_type = np.array(
        [np.nan if _is_missing(v) else float(v in SELF_CREATED_TYPES) for v in types], dtype=float
    )
    created = _kleene_or(listed_type, _as_flag(touch_has_iso, "touch_has_iso"))
    return _kleene_and(not_catch, created)


def early_clock_flag(shot_clock) -> np.ndarray:
    """1.0 when ``shot_clock >= 14`` s (14 itself counts), 0.0 below, NaN if missing."""
    clock = _as_float(shot_clock)
    out = np.full(len(clock), np.nan)
    known = np.isfinite(clock)
    out[known] = (clock[known] >= EARLY_CLOCK_SECONDS).astype(float)
    return out


def attach_shot_measures(
    shot_panel: pd.DataFrame,
    events: Mapping[int, Mapping[str, list]],
    frames_by_game: Mapping[int, Mapping[int, dict]],
    canonical: CanonicalizationResult | None = None,
) -> pd.DataFrame:
    """Return a copy of ``shot_panel`` with the scenario stage shot measures added.

    ``shot_panel`` holds hotness dataset rows, as read from its CSV or
    pickle or after ``permutation.analysis.prepare_stage45_data``, with at least
    :data:`REQUIRED_SHOT_COLUMNS`. ``shooterId`` must be the raw (tracking)
    player id. ``events`` maps each ``gameId`` to that game's dynamic events
    (``ingest.loading.load_dynamic_events``); ``chances``, ``isolations`` and
    ``drives`` are read. ``frames_by_game`` maps each ``gameId`` to
    ``{frameIdx: tracking frame}`` (``permutation.tracking._load_event_frames``)
    and must hold each shot's release frame (``startFrame``) for the tracking
    measures. When ``canonical`` is given, every ``shooterId`` must
    canonicalize to the row's ``canonical_player_id``.

    Rows, their order and the index are unchanged. Added columns are listed in
    the module docstring; ``contested`` is replaced by its blocked-masked
    version. The tracking measures are NaN when the release frame, the chance,
    the shooter or all of the chance's defenders are missing; the other
    measures are NaN when their own inputs are missing.

    Raises ``ValueError`` on missing columns, a repeated ``shotId``, a game
    absent from ``events``, a shooter id that disagrees with
    ``canonical_player_id``, or a ``current_residual`` that differs from a
    ``residual_primary`` column.
    """
    missing = [c for c in REQUIRED_SHOT_COLUMNS if c not in shot_panel.columns]
    if missing:
        raise ValueError(f"attach_shot_measures needs shot panel columns {missing}.")
    repeated = shot_panel["shotId"][shot_panel["shotId"].duplicated()]
    if len(repeated):
        raise ValueError(f"shotId repeats in the shot panel: {sorted(map(str, repeated.unique()))[:5]}")
    games = shot_panel["gameId"].to_numpy(dtype=np.int64)
    absent = sorted(set(games.tolist()) - {int(g) for g in events})
    if absent:
        raise ValueError(f"No dynamic events were given for games {absent}.")
    shooters = shot_panel["shooterId"].to_numpy(dtype=np.int64)
    if canonical is not None:
        check_canonical_ids(
            shot_panel, shooters, canonical,
            entity="shots", id_column="shotId", raw_id="shooterId",
        )

    out = shot_panel.copy()
    catch_and_shoot = _as_flag(out["catchAndShoot"], "catchAndShoot")
    iso_touches = {g: touches_with_iso(events[g]) for g in set(games.tolist())}
    touch_has_iso = np.array([
        0.0 if _is_missing(touch) else float(touch in iso_touches[g])
        for g, touch in zip(games.tolist(), out["touchId"].tolist())
    ])

    out["reference_frame"] = out["startFrame"].to_numpy(dtype=np.int64)
    out["catch_and_shoot"] = catch_and_shoot
    out["touch_has_iso"] = touch_has_iso
    out["self_created"] = self_created_flag(catch_and_shoot, out["complexShotType"], touch_has_iso)
    out["three_attempt"] = _as_flag(out["three"], "three")
    out["early_clock"] = early_clock_flag(out["shotClock"])
    out["release_time"] = _as_float(out["releaseTime"])
    out["contested"] = _contested_without_blocks(out["contested"], out["contestLevel"])
    out["current_residual"] = _as_float(out["Y_raw"]) - _as_float(out["p_primary"])
    if "residual_primary" in out.columns:
        _check_residual(out["current_residual"].to_numpy(), _as_float(out["residual_primary"]))

    nearest, within, reasons = _release_frame_defenders(out, games, shooters, events, frames_by_game)
    out["shot_defender_distance"] = nearest
    out["n_def_within_6ft_release"] = within
    out["tracking_missing_reason"] = pd.Series(reasons, index=out.index, dtype=object)
    return out


def build_shot_panel(
    hotness: pd.DataFrame | str | os.PathLike | None = None,
    tracking_dir: str | None = None,
    events_dir: str | None = None,
    anomaly: str | None = "q",
) -> pd.DataFrame:
    """Load the inputs for every game in the hotness dataset and attach the shot measures.

    ``hotness`` is the hotness dataset or a path to it (default
    :data:`STAGE4_HOTNESS_CSV`). Dynamic events are found beside each tracking
    payload or under ``events_dir`` (default ``Data/data/matches``), as in
    ``permutation.tracking.build_tracking_panels``. Only the shots' release frames
    are parsed from each tracking payload; a game without a payload keeps NaN
    tracking measures. Player ids are canonicalized with
    ``player_id_aliases.csv``.

    ``anomaly`` names the definition of the unsuffixed anomaly columns added
    by :func:`attach_shot_anomaly`: ``"q"`` (z_q, primary) or ``"season"``
    (z_season, the season-anomaly sensitivity run); both definitions are
    always added with their suffixes. ``None`` returns the measures without
    anomaly columns. An unknown ``anomaly`` raises ``ValueError`` before any
    data is loaded. Nothing is written to disk; :func:`write_shot_panel`
    writes the panel and its coverage summary.
    """
    if anomaly is not None:
        _check_anomaly(anomaly)
    panel = _shot_measure_panel(hotness, tracking_dir, events_dir)
    return panel if anomaly is None else attach_shot_anomaly(panel, anomaly)


def attach_shot_anomaly(panel: pd.DataFrame, anomaly: str = "q") -> pd.DataFrame:
    """Add ``group``, ``k`` and both anomaly definitions to the shot panel.

    ``panel`` is the output of :func:`attach_shot_measures` (it needs the
    ``permutation.permutation.ShotTable`` columns, ``reference_frame`` and
    ``shotId``). The shots form their own shot table, and
    ``scenarios.anomaly.attach_anomaly`` adds each definition in
    ``ANOMALY_DEFINITIONS`` with the suffix ``"_<definition>"``. A shot's
    reference frame is its own release frame, so ``k`` is its slot in the
    player-game and its anomaly uses only strictly earlier shots. The active
    definition ``anomaly`` (``"q"`` or ``"season"``) is copied into the
    unsuffixed columns ``z``, ``tier``, ``n_prior``, ``prior_makes`` and
    ``prior_make_streak``, replacing the hotness stage ``prior_make_streak``.

    The other columns keep their order, followed by
    :data:`SHOT_HISTORY_COLUMNS` and :data:`SHOT_ANOMALY_COLUMNS`. Rows and
    the index are unchanged. Raises ``ValueError`` for an unknown ``anomaly``,
    a repeated ``shotId``, a ``reference_frame`` other than ``startFrame``,
    two shots of a player-game at the same frame (``k`` would not be the
    slot), or a hotness stage ``prior_make_streak`` that disagrees with the
    anomaly's where hotness stage defines it.
    """
    _check_anomaly(anomaly)
    if panel["shotId"].duplicated().any():
        raise ValueError("shotId repeats in the shot panel.")
    reference = panel["reference_frame"].to_numpy(dtype=np.int64)
    if not np.array_equal(reference, panel["startFrame"].to_numpy(dtype=np.int64)):
        raise ValueError("reference_frame differs from startFrame on the shot panel.")
    tied = panel.duplicated(["gameId", "canonical_player_id", "startFrame"])
    if tied.any():
        raise ValueError(
            "Shots of one player-game share a start frame, so k would not be their slot: "
            f"{panel.loc[tied, 'shotId'].tolist()[:5]}."
        )
    shots = ShotTable(panel)
    out = panel
    for definition, p_expected_col in ANOMALY_DEFINITIONS.items():
        out = attach_anomaly(out, shots, p_expected_col, suffix=f"_{definition}")

    # k must be the shot's own slot (and group its player-game) in the shot table.
    slot = pd.Series(shots.slot, index=shots.frame["shotId"].to_numpy())
    group = pd.Series(shots.group_of, index=shots.frame["shotId"].to_numpy())
    ids = out["shotId"].to_numpy()
    if not (np.array_equal(out["k"].to_numpy(dtype=np.int64), slot.loc[ids].to_numpy(dtype=np.int64))
            and np.array_equal(out["group"].to_numpy(dtype=np.int64),
                               group.loc[ids].to_numpy(dtype=np.int64))):
        raise RuntimeError("The shot panel's group/k do not match the shots' own player-game slots.")

    if "prior_make_streak" in panel.columns:
        hotness = pd.to_numeric(panel["prior_make_streak"], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        ours = out[f"prior_make_streak_{next(iter(ANOMALY_DEFINITIONS))}"].to_numpy(dtype=float)
        known = np.isfinite(hotness)
        if not np.array_equal(hotness[known], ours[known]):
            raise ValueError("The hotness stage prior_make_streak disagrees with the anomaly's.")

    active = out.loc[:, [f"{name}_{anomaly}" for name in ANOMALY_COLUMNS]].rename(
        columns={f"{name}_{anomaly}": name for name in ANOMALY_COLUMNS}
    )
    out = pd.concat([out.drop(columns=[c for c in ANOMALY_COLUMNS if c in out.columns]), active], axis=1)
    added = set(SHOT_HISTORY_COLUMNS) | set(SHOT_ANOMALY_COLUMNS)
    others = [c for c in out.columns if c not in added]
    return out.loc[:, others + list(SHOT_HISTORY_COLUMNS) + list(SHOT_ANOMALY_COLUMNS)]


def shot_panel_table(panel: pd.DataFrame) -> pd.DataFrame:
    """The shot panel in the layout of ``shot_panel.csv``.

    Returns the columns :data:`SHOT_PANEL_COLUMNS` of ``panel`` in that
    order (the other hotness stage columns are left out), rows sorted by
    :data:`SHOT_SORT_COLUMNS` (``gameId``, ``startFrame``, ``shotId``) with
    a fresh index, so the same panel always gives the same table.
    ``chance_usable`` is written as 0/1 (NaN without a quality index), as on
    the touch panel.

    Raises ``ValueError`` when ``panel`` lacks a column of
    :data:`SHOT_PANEL_COLUMNS`, repeats a ``shotId``, or has a
    ``chance_usable`` that disagrees with ``chance_qualityIndex >= 3``.
    Raises ``RuntimeError`` if :data:`SHOT_PANEL_COLUMNS` does not cover the
    shot columns of ``scenarios.spec.PANEL_COLUMNS`` and the anomaly columns.
    """
    model_columns = (*PANEL_COLUMNS[SHOT_PANEL], *ANOMALY_COLUMNS)
    unlisted = [c for c in model_columns if c not in SHOT_PANEL_COLUMNS]
    if unlisted:
        raise RuntimeError(f"SHOT_PANEL_COLUMNS lacks the model columns {unlisted}.")
    missing = [c for c in SHOT_PANEL_COLUMNS if c not in panel.columns]
    if missing:
        raise ValueError(f"The shot panel lacks columns {missing}.")
    if panel["shotId"].duplicated().any():
        raise ValueError("shotId repeats in the shot panel.")
    table = panel.loc[:, list(SHOT_PANEL_COLUMNS)].copy()
    quality = _as_float(table["chance_qualityIndex"])
    usable = _as_flag(table["chance_usable"], "chance_usable")
    derived = np.where(np.isfinite(quality), (quality >= USABLE_QUALITY_INDEX_MIN).astype(float), np.nan)
    if not np.array_equal(usable, derived, equal_nan=True):
        raise ValueError("chance_usable disagrees with chance_qualityIndex >= 3 on the shot panel.")
    table["chance_usable"] = usable
    table = table.sort_values(list(SHOT_SORT_COLUMNS), kind="mergesort")
    return table.reset_index(drop=True)


def shot_coverage(panel: pd.DataFrame) -> pd.DataFrame:
    """Coverage summary of the shot measures: the rows of ``shot_coverage.csv``.

    The layout of ``scenarios.touch.touch_coverage`` with ``n_shots`` for
    ``n_touches``. One row per measure, in :data:`SHOT_MEASURE_COLUMNS`
    order, and population (``all`` shots, or ``usable``: shots whose chance
    has ``qualityIndex >= 3``); columns :data:`SHOT_COVERAGE_COLUMNS`.
    ``source`` is ``tracking`` for :data:`SHOT_TRACKING_MEASURES` (release
    frame) and ``event`` otherwise; ``kind`` is ``flag``, ``count`` or
    ``continuous``; ``registered`` marks shot-panel outcomes of
    ``scenarios.spec.MEASURE_REGISTRY``; ``primary`` marks the population a
    primary-run fit uses (usable chances for tracking measures, Requirement
    5.8, all shots otherwise). ``threshold``/``n_above_threshold`` count
    release times above 24 s; ``missing_reasons`` lists ``reason=count``
    pairs from ``tracking_missing_reason`` for tracking measures.

    Raises ``ValueError`` for a missing column, a flag with a value other
    than 0 or 1, or a missing tracking value without a recorded reason.
    Raises ``RuntimeError`` if a registered measure's ``Measure.tracking``
    disagrees with :data:`SHOT_TRACKING_MEASURES`.
    """
    needed = (*SHOT_MEASURE_COLUMNS, "chance_usable", "tracking_missing_reason")
    missing = [c for c in needed if c not in panel.columns]
    if missing:
        raise ValueError(f"shot_coverage needs shot panel columns {missing}.")
    usable = _as_flag(panel["chance_usable"], "chance_usable") == 1.0
    members = {"all": np.ones(len(panel), dtype=bool), "usable": usable}
    reasons = panel["tracking_missing_reason"].to_numpy(dtype=object, na_value=None)

    rows = []
    for measure in SHOT_MEASURE_COLUMNS:
        values = (
            _as_flag(panel[measure], measure) if measure in SHOT_FLAG_MEASURES
            else _as_float(panel[measure])
        )
        tracking = measure in SHOT_TRACKING_MEASURES
        registered = measure in MEASURE_REGISTRY and MEASURE_REGISTRY[measure].panel == SHOT_PANEL
        if registered and MEASURE_REGISTRY[measure].tracking != tracking:
            raise RuntimeError(
                f"scenarios.spec marks {measure!r} tracking={MEASURE_REGISTRY[measure].tracking}, "
                f"but SHOT_TRACKING_MEASURES says {tracking}."
            )
        if measure in SHOT_FLAG_MEASURES:
            kind = "flag"
        else:
            kind = "count" if measure in SHOT_COUNT_MEASURES else "continuous"
        threshold = COVERAGE_THRESHOLDS.get(measure)
        primary_population = "usable" if tracking else "all"
        for population in COVERAGE_POPULATIONS:
            member = members[population]
            in_population = values[member]
            known = in_population[~np.isnan(in_population)]
            rows.append({
                "measure": measure,
                "source": "tracking" if tracking else "event",
                "kind": kind,
                "registered": registered,
                "population": population,
                "primary": population == primary_population,
                "n_shots": int(member.sum()),
                "n_nonnull": int(known.size),
                "share_nonnull": known.size / member.sum() if member.any() else np.nan,
                "mean": float(known.mean()) if known.size else np.nan,
                "min": float(known.min()) if known.size else np.nan,
                "max": float(known.max()) if known.size else np.nan,
                "n_ones": int((known == 1.0).sum()) if kind == "flag" else pd.NA,
                "threshold": np.nan if threshold is None else threshold,
                "n_above_threshold": pd.NA if threshold is None else int((known > threshold).sum()),
                "missing_reasons": (
                    _missing_reason_text(measure, reasons[member & np.isnan(values)])
                    if tracking else ""
                ),
            })
    table = pd.DataFrame(rows, columns=list(SHOT_COVERAGE_COLUMNS))
    for column in ("n_ones", "n_above_threshold"):
        table[column] = table[column].astype("Int64")
    return table


def shot_tier_rows(panel: pd.DataFrame) -> pd.DataFrame:
    """``tier_coverage.csv`` rows of the shot panel for every anomaly definition.

    Counts the suffixed columns that :func:`attach_shot_anomaly` attached
    with ``scenarios.coverage.tier_counts`` under the panel name ``"shot"``.
    They equal ``scenarios.coverage.shot_tier_rows`` without attaching the
    anomaly again.
    """
    return pd.concat(
        [
            tier_counts(
                panel, SHOT_PANEL, definition,
                tier_col=f"tier_{definition}", n_prior_col=f"n_prior_{definition}",
            )
            for definition in ANOMALY_DEFINITIONS
        ],
        ignore_index=True,
    )


def write_shot_panel(
    output_dir: str | os.PathLike = OUTPUT_DIR,
    panel: pd.DataFrame | None = None,
) -> dict[str, str]:
    """Write the shot panel, its coverage summary and its tier coverage rows.

    ``panel`` defaults to :func:`build_shot_panel` (z_q active). Writes into
    ``output_dir`` (default ``output/scenarios/``, created when missing):
    ``shot_panel.csv`` (:func:`shot_panel_table`), ``shot_coverage.csv``
    (:func:`shot_coverage`) and the ``shot`` rows of ``tier_coverage.csv``
    (:func:`shot_tier_rows`, written with
    ``scenarios.coverage.update_tier_coverage``, so other panels' rows are
    kept). The tables are built first and the tier coverage file, whose
    update checks the existing file, is written before the other two, so a
    failed check writes nothing. Writing the same panel again gives the same
    bytes. Returns the paths written, keyed ``"shot_panel"``,
    ``"shot_coverage"`` and ``"tier_coverage"``.
    """
    if panel is None:
        panel = build_shot_panel()
    table = shot_panel_table(panel)
    coverage = shot_coverage(table)
    tiers = shot_tier_rows(table)
    output_dir = os.fspath(output_dir)
    paths = {
        "shot_panel": os.path.join(output_dir, SHOT_PANEL_FILE),
        "shot_coverage": os.path.join(output_dir, SHOT_COVERAGE_FILE),
        "tier_coverage": os.path.join(output_dir, os.path.basename(TIER_COVERAGE_CSV)),
    }
    os.makedirs(output_dir, exist_ok=True)
    update_tier_coverage(paths["tier_coverage"], tiers)
    table.to_csv(paths["shot_panel"], index=False)
    coverage.to_csv(paths["shot_coverage"], index=False)
    return paths


def _shot_measure_panel(
    hotness: pd.DataFrame | str | os.PathLike | None,
    tracking_dir: str | None,
    events_dir: str | None,
) -> pd.DataFrame:
    """:func:`attach_shot_measures` on the hotness dataset with its loaded inputs."""
    if hotness is None or isinstance(hotness, (str, os.PathLike)):
        hotness = pd.read_csv(HOTNESS_HOTNESS_CSV if hotness is None else hotness, low_memory=False)
    events_root = events_dir or MATCHES_DIR
    tracking_files = discover_tracking_files(tracking_dir)
    events: dict[int, dict] = {}
    frames_by_game: dict[int, dict[int, dict]] = {}
    for game_id, release_frames in hotness.groupby("gameId")["startFrame"]:
        game_id = int(game_id)
        tracking_path = tracking_files.get(game_id)
        # Without a tracking payload, look for the events in the game's own folder.
        anchor = tracking_path or os.path.join(events_root, str(game_id), f"{game_id}{TRACKING_SUFFIX}")
        events[game_id] = load_dynamic_events(_find_dynamic_events_path(game_id, anchor, events_root))
        frames_by_game[game_id] = (
            _load_event_frames(tracking_path, {int(f) for f in release_frames}) if tracking_path else {}
        )
    aliases_path = discover_paths([events_root]).reference_files.get("player_id_aliases")
    canonical = build_canonicalization(load_player_id_aliases(aliases_path))
    return attach_shot_measures(hotness, events, frames_by_game, canonical)


def _release_frame_defenders(
    panel: pd.DataFrame,
    games: np.ndarray,
    shooters: np.ndarray,
    events: Mapping[int, Mapping[str, list]],
    frames_by_game: Mapping[int, Mapping[int, dict]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest-defender distance, defenders within 6 ft and the missing reason at each release frame.

    The reason (one of :data:`TRACKING_MISSING_REASONS`) is None exactly where
    both measures have a value.
    """
    chances = {g: {c["id"]: c for c in events[g]["chances"]} for g in set(games.tolist())}
    release = panel["startFrame"].to_numpy(dtype=np.int64)
    nearest = np.full(len(panel), np.nan)
    within = np.full(len(panel), np.nan)
    reasons = np.full(len(panel), None, dtype=object)
    for i, (game, chance_id) in enumerate(zip(games.tolist(), panel["chanceId"].tolist())):
        chance = chances[game].get(chance_id)
        frame = frames_by_game.get(game, {}).get(int(release[i]))
        if not frame:
            reasons[i] = "no_frame"
            continue
        if not chance:
            reasons[i] = "no_chance"
            continue
        shooter = int(shooters[i])
        defenders = chance["defPlayerIds"]
        distance, _ = _nearest_defender_distance(frame, shooter, defenders)
        if distance is not None:
            nearest[i] = distance
        within[i] = count_defenders_within(frame, shooter, defenders)
        if np.isnan(within[i]):
            if _frame_player(frame, shooter) is None:
                reasons[i] = "player_absent"
            elif not list(defenders):
                reasons[i] = "no_defenders_listed"
            else:
                reasons[i] = "no_defender_in_frame"
    recorded = np.array([reason is not None for reason in reasons], dtype=bool)
    for name, values in (("shot_defender_distance", nearest), ("n_def_within_6ft_release", within)):
        if not np.array_equal(np.isnan(values), recorded):
            raise RuntimeError(
                f"{name} is missing on {int(np.isnan(values).sum())} shots but a tracking missing "
                f"reason is recorded on {int(recorded.sum())}; the two must coincide."
            )
    return nearest, within, reasons


def _check_anomaly(anomaly: str) -> None:
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(
            f"Unknown anomaly definition {anomaly!r}; expected one of {list(ANOMALY_DEFINITIONS)}."
        )


def _missing_reason_text(measure: str, reasons: np.ndarray) -> str:
    """``reason=count`` pairs, in :data:`TRACKING_MISSING_REASONS` order, for shots without a value."""
    counts: Counter = Counter()
    for reason in reasons:
        if reason is None:
            raise ValueError(f"{measure} is missing on a shot without a tracking_missing_reason.")
        counts[reason] += 1
    unknown = sorted(set(counts) - set(TRACKING_MISSING_REASONS))
    if unknown:
        raise ValueError(
            f"Unknown tracking_missing_reason values {unknown}; expected {list(TRACKING_MISSING_REASONS)}."
        )
    return "; ".join(f"{r}={counts[r]}" for r in TRACKING_MISSING_REASONS if counts[r])


def _contested_without_blocks(contested: pd.Series, contest_level: pd.Series) -> pd.Series:
    """Vendor ``contested`` as True/False, NaN for blocked shots and a missing contest level."""
    flag = _as_flag(contested, "contested")
    level = contest_level.astype("string").str.strip().str.lower()
    keep = (level.notna() & (level != "blocked")).fillna(False).to_numpy(dtype=bool)
    values = [bool(v) if k and np.isfinite(v) else np.nan for v, k in zip(flag, keep)]
    return pd.Series(values, index=contested.index, dtype=object)


def _check_residual(current: np.ndarray, hotness: np.ndarray) -> None:
    same_missing = np.array_equal(np.isnan(current), np.isnan(hotness))
    both = np.isfinite(current) & np.isfinite(hotness)
    gap = float(np.abs(current[both] - hotness[both]).max()) if both.any() else 0.0
    if not same_missing or gap > _RESIDUAL_TOLERANCE:
        raise ValueError(
            "current_residual (Y_raw - p_primary) disagrees with residual_primary "
            f"(same missing pattern: {same_missing}; largest difference {gap:.3g})."
        )


def _as_flag(values, name: str) -> np.ndarray:
    """0/1 floats (NaN when missing) from bools, 0/1 numbers or "True"/"False" text."""
    items = pd.Series(values, dtype=object).to_numpy()
    out = np.full(len(items), np.nan)
    for i, value in enumerate(items):
        if _is_missing(value):
            continue
        if isinstance(value, str):
            text = value.strip().lower()
            if text in _TRUE_TEXT or text in _FALSE_TEXT:
                out[i] = float(text in _TRUE_TEXT)
                continue
        elif isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)) and value in (0, 1):
            out[i] = float(value)
            continue
        raise ValueError(f"{name}: cannot read {value!r} as a 0/1 flag.")
    return out


def _as_float(values) -> np.ndarray:
    return pd.to_numeric(pd.Series(values), errors="raise").to_numpy(dtype=float, na_value=np.nan)


def _kleene_or(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where((a == 1) | (b == 1), 1.0, np.where((a == 0) & (b == 0), 0.0, np.nan))


def _kleene_and(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where((a == 0) | (b == 0), 0.0, np.where((a == 1) & (b == 1), 1.0, np.nan))

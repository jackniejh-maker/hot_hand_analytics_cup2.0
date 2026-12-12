"""Pre-registered specification for the scenario tests.

Every scenario's group condition, components, predicted directions and
equivalence margins, and the access-mechanism signatures, are frozen here
before any model is fit. Importing this module
loads no data. Construction validates every name, so a mistake fails at import:
a component that refers to an unknown measure, group (tier) label or direction
raises :class:`SpecificationError`, and so do primary
component counts other than A 4, B 4, C 4, D 2, E 3, F 4 (21 in total).

:func:`render_scenario_spec` renders SCENARIO_SPEC.md from these frozen objects
alone, :func:`write_scenario_spec` writes it and returns its SHA-256, and
:func:`spec_hash` returns the same digest without writing anything.
Repeated renders are byte-identical.

Column contract
---------------
A measure's ``name`` is also its outcome column, and its ``controls``,
``factors`` and ``offset`` are further columns of the same panel. The panel
builders must produce all of them. :data:`PANEL_COLUMNS` lists them per panel
and each :class:`Measure` ``description`` defines its outcome. The control,
factor and offset columns are:

``player_prior_fg_pct``, ``shooter_minutesPlayedBefore``
    The player's leave-this-game-out season FG% and minutes played before the
    row's chance (``chance_players.minutesPlayedBefore``) on the shot and
    touch panels. These are the hotness dataset and the permutation stage names
    (``permutation.tracking.BASE_COVARIATES``) and are fixed slot attributes.
``distance``, ``shotClock``
    Shot distance and shot clock, controls of ``shot_defender_distance`` only.
   They are
    shot characteristics, so they move with their shot under permutation, as
    in ``permutation.tracking._shot_panel``.
``gameId``, ``period``, ``quarter_third``
    Factors on every panel (``permutation.tracking.SHOT_FACTORS``).
``chance_startType``
    ``chances.startType``. A factor on the touch panel (as in
    ``permutation.tracking.ROW_FACTORS``) and on the opportunity population.
``minutesPlayedBefore``, ``transition``
    ``chance_players.minutesPlayedBefore`` and ``chances.transition`` on the
    opportunity population, named as in the design's
    ``build_opportunity_panel``.
``follow_up_same_possession``
    1 when the player's most recent shot before the row's reference frame was
    in the row's possession, i.e. the chance starts in the same possession as
    the player's previous shot. ``permutation.tracking.attach_shot_context``
    produces it under this name when given the panel's real ``possessionId``
    (``scenarios.anomaly.attach_anomaly`` does not keep it). It is not a control
    on the player-possession panel: that panel's reference frame is the
    possession start, so the flag would always be 0 there.
``time_bin``
    Seconds since the chance start in 1-second bins, capped at
    :data:`HAZARD_TIME_BIN_CAP` (24, the FIBA shot clock; seconds 24 and
    later pooled into the last level), a factor on the person-second panel.
``open_seconds``
    Exposure of ``passes_per_open_second``. The engine adds
    ``log(open_seconds)`` to the linear predictor and drops rows with
    ``open_seconds = 0``.
``teammate_usage`` (:data:`LINEUP_CONTROL`)
    Summed season usage of the other four on-court offensive players. Used
    only by the mechanism diagnostic's access-after-lineup-control column;
    no registry measure may use it. It is on the opportunity panel and, with
    ``n_usage_teammates`` and ``n_teammates``, on the player-possession panel,
    where ``touches_per_100_poss`` is an access measure.

On the player-possession panel the opportunity controls (and
``teammate_usage``) are taken from the player's first chance of the
possession. Every panel row also carries the
anomaly columns :data:`ANOMALY_COLUMNS` attached by :mod:`scenarios.anomaly`;
the group predicates read ``tier``, ``prior_makes`` and ``prior_make_streak``.
"""
from __future__ import annotations

import hashlib
import math
import operator
import os
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional, Sequence, get_args

import numpy as np
import pandas as pd

from .anomaly import (
    ANOMALY_COLUMNS,
    ANOMALY_DEFINITIONS,
    HOT_THRESHOLDS,
    MIN_PRIOR_SHOTS_FOR_TIER,
    PRIOR_MAKES_EARLY,
    PRIOR_MAKES_LATE_MIN,
    TIERS,
    Z_SNAP_TOLERANCE,
)


class SpecificationError(ValueError):
    """An invalid pre-registered name or count, raised before any data is loaded."""


Direction = Literal["increase", "decrease", "no_change", "not_lower", "not_higher"]
PanelName = Literal["shot", "touch", "opportunity", "player_possession", "person_second"]
Family = Literal["binomial", "poisson", "gaussian"]
Role = Literal["defense", "offense"]
LineupResponse = Literal["stays", "shrinks_half"]

DIRECTIONS: tuple[str, ...] = get_args(Direction)
PANELS: tuple[str, ...] = get_args(PanelName)
FAMILIES: tuple[str, ...] = get_args(Family)
ROLES: tuple[str, ...] = get_args(Role)
LINEUP_RESPONSES: tuple[str, ...] = get_args(LineupResponse)

# 0.10 outcome SD for continuous outcomes, and an odds or
# rate ratio between 0.80 and 1.25 (log(1.25) on the log scale) for binary and
# count outcomes, unless a measure sets its own margin.
MARGIN_SD = 0.10
MARGIN_LOG_RATIO = math.log(1.25)
DEFAULT_MARGINS: Mapping[str, float] = MappingProxyType(
    {"gaussian": MARGIN_SD, "binomial": MARGIN_LOG_RATIO, "poisson": MARGIN_LOG_RATIO}
)

# Control and factor columns (see the module docstring). Spelled out rather
# than imported from permutation so the pre-registration changes only when this
# file does.
SHOT_CONTROLS = ("player_prior_fg_pct", "shooter_minutesPlayedBefore")
SHOT_CONTEXT_CONTROLS = ("distance", "shotClock")
SHOT_FACTORS = ("gameId", "period", "quarter_third")
TOUCH_CONTROLS = SHOT_CONTROLS
TOUCH_FACTORS = ("gameId", "period", "quarter_third", "chance_startType")
OPPORTUNITY_CONTROLS = ("minutesPlayedBefore", "follow_up_same_possession")
OPPORTUNITY_FACTORS = ("gameId", "period", "quarter_third", "chance_startType", "transition")
POSSESSION_CONTROLS = ("minutesPlayedBefore",)
POSSESSION_FACTORS = OPPORTUNITY_FACTORS
PERSON_SECOND_CONTROLS = OPPORTUNITY_CONTROLS
PERSON_SECOND_FACTORS = OPPORTUNITY_FACTORS + ("time_bin",)
# Last level of the hazard's time_bin factor: the 24-second FIBA shot clock.
# Levels 0 to 23 are single seconds and level 24 pools every second from 24 s
# on. scenarios.opportunity reads it (as TIME_BIN_CAP), so the spec hash covers it.
HAZARD_TIME_BIN_CAP = 24
# catch_dist_to_hoop is measured on frontcourt touches only: a touch is in the
# frontcourt when its event-table start location has x < FRONTCOURT_X_MAX. The
# event tables put the offensive hoop on the negative-x side (PRIMER.md), and
# scenarios.touch reads this bound.
FRONTCOURT_X_MAX = 0.0
OPEN_SECONDS = "open_seconds"
LINEUP_CONTROL = "teammate_usage"
# p_primary is built from defender distance, contest level, catch-and-shoot and
# dribbles, so adjusting for it would condition on the outcomes studied.
FORBIDDEN_CONTROLS = ("p_primary",)

# Anomaly count columns a group condition may read (besides ``tier``).
COUNT_COLUMNS = ("prior_makes", "prior_make_streak")
# Scenario E's comparison group needs a prior make streak of at least this.
PRIOR_MAKE_STREAK_MIN = 2

PRIMARY_COUNTS: Mapping[str, int] = MappingProxyType(
    {"A": 4, "B": 4, "C": 4, "D": 2, "E": 3, "F": 4}
)
N_PRIMARY_COMPONENTS = 21

MECHANISM_NAMES = ("restriction", "teammate_choice", "fewer_opportunities")
SIGNATURE_DIRECTIONS = ("increase", "decrease", "no_change")
# The diagnostic runs when one of these access measures changes for one of
# these tiers.
MECHANISM_TRIGGER_MEASURES = ("any_touch", "touches_per_100_poss")
MECHANISM_TRIGGER_TIERS = ("moderate", "far")
# Significance level of the diagnostic's trigger and column readings.
MECHANISM_ALPHA = 0.05
# How a diagnostic column is read: increase / decrease when
# the one-sided permutation p in that direction is <= MECHANISM_ALPHA, and
# no_change when it is not significant, i.e. the two-sided permutation p is
# > MECHANISM_ALPHA. "Unchanged" is not an equivalence test: at the real data
# size the null SDs (about 0.09-0.19 SD for denial_share against a 0.10
# margin, 0.22-0.39 log-rate for passes_per_open_second against 0.223) leave
# equivalence essentially unreachable. scenarios.verdict checks this value.
MECHANISM_UNCHANGED_RULE = "not_significant"
MECHANISM_COLUMN_PVALUES: Mapping[str, str] = MappingProxyType({
    "increase": "p_increase",
    "decrease": "p_decrease",
    "no_change": "p_two_sided",
})

_OPERATORS = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt}


def _require_choice(value: Any, choices: Any, what: str) -> None:
    if not (isinstance(value, str) and value in choices):
        raise SpecificationError(
            f"{what}: unknown name {value!r}; expected one of {', '.join(choices)}"
        )


def _require_identifier(value: Any, what: str) -> None:
    if not (isinstance(value, str) and value.isidentifier()):
        raise SpecificationError(f"{what} must be a non-empty identifier, got {value!r}")


def _name_tuple(values: Any, what: str) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, (tuple, list)):
        raise SpecificationError(f"{what} must be a tuple of names, got {values!r}")
    names = tuple(values)
    for name in names:
        _require_identifier(name, what)
    return names


def _index(items: Sequence[Any], key: str, what: str) -> Mapping[str, Any]:
    """Read-only mapping key -> item; raises on a duplicate key."""
    out: dict[str, Any] = {}
    for item in items:
        name = getattr(item, key)
        if name in out:
            raise SpecificationError(f"duplicate {what} {name!r}")
        out[name] = item
    return MappingProxyType(out)


def _label_values(values: Any) -> np.ndarray:
    """Tier labels as an object array (0-d for a scalar); missing values become None."""
    if isinstance(values, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        return values.to_numpy(dtype=object, na_value=None)
    labels = np.asarray(values, dtype=object)
    missing = pd.isna(labels)
    return np.where(missing, None, labels) if np.any(missing) else labels


def _count_values(values: Any) -> np.ndarray:
    """Counts as a float array (0-d for a scalar); missing values become NaN."""
    if isinstance(values, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        return values.to_numpy(dtype=float, na_value=np.nan)
    counts = np.asarray(values)
    if counts.dtype == object:
        counts = np.where(pd.isna(counts), np.nan, counts)
    return counts.astype(float, copy=False)


@dataclass(frozen=True)
class Measure:
    """One pre-registered outcome with its panel, model family, controls and margin.

    ``name`` is also the outcome column on ``panel``. ``controls`` are
    continuous columns and ``factors`` categorical ones. ``margin`` is in
    outcome-SD units for gaussian measures and a log-odds or log-rate
    half-width for binomial and poisson ones; left as None it becomes the
    family default in :data:`DEFAULT_MARGINS`. ``offset`` names an exposure
    column whose log enters the linear predictor (poisson only).
    ``tracking`` marks an outcome computed from tracking frames: it is fit on
    usable chances (qualityIndex >= 3) in the primary run and on all chances
    in the all-chances sensitivity run (Requirements 5.8, 12.2); event-derived
    outcomes always use all chances.
    """

    name: str
    panel: PanelName
    family: Family
    controls: tuple[str, ...]
    factors: tuple[str, ...]
    margin: Optional[float] = None
    offset: Optional[str] = None
    tracking: bool = False
    description: str = ""

    def __post_init__(self):
        _require_identifier(self.name, "measure name")
        what = f"measure {self.name!r}"
        _require_choice(self.panel, PANELS, f"{what} panel")
        _require_choice(self.family, FAMILIES, f"{what} family")
        controls = _name_tuple(self.controls, f"{what} controls")
        factors = _name_tuple(self.factors, f"{what} factors")
        object.__setattr__(self, "controls", controls)
        object.__setattr__(self, "factors", factors)
        if self.offset is not None:
            _require_identifier(self.offset, f"{what} offset")
            if self.family != "poisson":
                raise SpecificationError(f"{what}: an exposure offset needs the poisson family")
        used = (self.name,) + controls + factors + ((self.offset,) if self.offset else ())
        if len(set(used)) != len(used):
            raise SpecificationError(f"{what} uses a column twice: {used}")
        forbidden = [c for c in controls + factors if c in FORBIDDEN_CONTROLS]
        if forbidden:
            raise SpecificationError(f"{what} may not control for {forbidden}")
        margin = DEFAULT_MARGINS[self.family] if self.margin is None else self.margin
        if (isinstance(margin, bool) or not isinstance(margin, (int, float))
                or not math.isfinite(margin) or margin <= 0):
            raise SpecificationError(f"{what}: margin must be a positive number, got {margin!r}")
        object.__setattr__(self, "margin", float(margin))
        if not isinstance(self.tracking, bool):
            raise SpecificationError(f"{what}: tracking must be True or False")
        if not isinstance(self.description, str):
            raise SpecificationError(f"{what}: description must be a string")


@dataclass(frozen=True)
class GroupPredicate:
    """Membership test for one comparison or baseline group.

    A row belongs to the group when its ``tier`` is one of ``tiers`` and it
    meets every ``(column, operator, value)`` condition, where the column is
    ``prior_makes`` or ``prior_make_streak``. Missing values never qualify, so
    a row with an undefined tier (fewer than 3 prior shots or a zero variance
    denominator) belongs to no group.

    Called on a single row mapping the predicate returns a bool. Called on a
    mapping of columns (a DataFrame or a dict of arrays) it returns a boolean
    numpy array, so membership can be rebuilt on every permutation draw.
    ``suffix`` reads suffixed anomaly columns (``tier_q`` for ``"_q"``), as
    written by ``scenarios.anomaly.attach_anomaly(..., suffix=...)``.
    """

    label: str
    tiers: tuple[str, ...]
    conditions: tuple[tuple[str, str, int], ...] = ()

    def __post_init__(self):
        _require_identifier(self.label, "group label")
        what = f"group {self.label!r}"
        tiers = _name_tuple(self.tiers, f"{what} tiers")
        if not tiers or len(set(tiers)) != len(tiers):
            raise SpecificationError(f"{what} needs one or more distinct tiers, got {tiers}")
        for tier in tiers:
            _require_choice(tier, TIERS, f"{what} tier")
        if isinstance(self.conditions, str) or not isinstance(self.conditions, (tuple, list)):
            raise SpecificationError(f"{what} conditions must be a tuple of triples")
        conditions = []
        for condition in self.conditions:
            if not isinstance(condition, (tuple, list)) or len(condition) != 3:
                raise SpecificationError(
                    f"{what}: condition {condition!r} is not (column, operator, value)"
                )
            column, op, value = condition
            _require_choice(column, COUNT_COLUMNS, f"{what} condition column")
            _require_choice(op, _OPERATORS, f"{what} condition operator")
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise SpecificationError(
                    f"{what}: condition value must be an integer, got {value!r}"
                )
            conditions.append((column, op, int(value)))
        object.__setattr__(self, "tiers", tiers)
        object.__setattr__(self, "conditions", tuple(conditions))
        for column, (lo, hi) in self._count_bounds().items():
            if lo > hi:
                raise SpecificationError(f"{what} is empty: no {column} value meets its conditions")

    @property
    def columns(self) -> tuple[str, ...]:
        """Anomaly columns the predicate reads."""
        return ("tier",) + tuple(dict.fromkeys(column for column, _, _ in self.conditions))

    def __call__(self, rows: Mapping[str, Any], suffix: str = "") -> bool | np.ndarray:
        tier = _label_values(rows["tier" + suffix])
        member = np.zeros(tier.shape, dtype=bool)
        for label in self.tiers:
            member |= tier == label
        for column, op, value in self.conditions:
            member = member & _OPERATORS[op](_count_values(rows[column + suffix]), value)
        if np.ndim(member) == 0:
            return bool(member)
        return np.asarray(member, dtype=bool)

    def describe(self) -> str:
        if len(self.tiers) == 1:
            parts = [f"tier == {self.tiers[0]}"]
        else:
            parts = ["tier in {" + ", ".join(self.tiers) + "}"]
        parts += [f"{column} {op} {value}" for column, op, value in self.conditions]
        return " and ".join(parts)

    def overlaps(self, other: GroupPredicate) -> bool:
        """True when some row could belong to both groups."""
        if not set(self.tiers) & set(other.tiers):
            return False
        mine, theirs = self._count_bounds(), other._count_bounds()
        for column in COUNT_COLUMNS:
            lo1, hi1 = mine.get(column, (0, math.inf))
            lo2, hi2 = theirs.get(column, (0, math.inf))
            if max(lo1, lo2) > min(hi1, hi2):
                return False
        return True

    def _count_bounds(self) -> dict[str, tuple[float, float]]:
        """Inclusive integer bounds per count column (counts are never negative)."""
        bounds: dict[str, tuple[float, float]] = {}
        for column, op, value in self.conditions:
            lo, hi = bounds.get(column, (0, math.inf))
            if op == ">=":
                lo = max(lo, value)
            elif op == ">":
                lo = max(lo, value + 1)
            elif op == "<=":
                hi = min(hi, value)
            else:
                hi = min(hi, value - 1)
            bounds[column] = (lo, hi)
        return bounds


@dataclass(frozen=True)
class Component:
    """One pre-registered contrast: a measure compared between two disjoint groups.

    ``comparison`` and ``baseline`` are :data:`GROUP_PREDICATES` labels, and
    ``direction`` is the predicted change of the comparison group relative to
    the baseline. Primary components decide their scenario's verdict;
    secondary components are reported as exploratory only.
    """

    scenario: str
    role: Role
    primary: bool
    measure: str
    comparison: str
    baseline: str = "reference"
    direction: Direction = "no_change"

    def __post_init__(self):
        _require_identifier(self.scenario, "component scenario")
        what = f"component {self.id}"
        _require_choice(self.role, ROLES, f"{what} role")
        if not isinstance(self.primary, bool):
            raise SpecificationError(f"{what}: primary must be True or False, got {self.primary!r}")
        _require_choice(self.measure, MEASURE_REGISTRY, f"{what} measure")
        _require_choice(self.comparison, GROUP_PREDICATES, f"{what} comparison group")
        _require_choice(self.baseline, GROUP_PREDICATES, f"{what} baseline group")
        _require_choice(self.direction, DIRECTIONS, f"{what} direction")
        if GROUP_PREDICATES[self.comparison].overlaps(GROUP_PREDICATES[self.baseline]):
            raise SpecificationError(f"{what}: comparison and baseline groups overlap")

    @property
    def id(self) -> str:
        return f"{self.scenario}.{self.measure}.{self.comparison}_vs_{self.baseline}"


@dataclass(frozen=True)
class Scenario:
    """A hypothesised hot-streak scenario and its pre-registered components."""

    id: str
    name: str
    tier_condition: str            # human description of the group conditions
    components: tuple[Component, ...]

    def __post_init__(self):
        _require_identifier(self.id, "scenario id")
        what = f"scenario {self.id}"
        if not (isinstance(self.name, str) and self.name):
            raise SpecificationError(f"{what} needs a name")
        if not (isinstance(self.tier_condition, str) and self.tier_condition):
            raise SpecificationError(f"{what} needs a tier condition")
        if not isinstance(self.components, (tuple, list)) or not self.components:
            raise SpecificationError(f"{what} needs a tuple of components")
        components = tuple(self.components)
        for component in components:
            if not isinstance(component, Component) or component.scenario != self.id:
                raise SpecificationError(f"{what}: {component!r} is not one of its components")
        ids = [component.id for component in components]
        if len(set(ids)) != len(ids):
            raise SpecificationError(f"{what} repeats a component: {ids}")
        if not any(component.primary for component in components):
            raise SpecificationError(f"{what} has no primary component")
        object.__setattr__(self, "components", components)

    @property
    def primary_components(self) -> tuple[Component, ...]:
        return tuple(c for c in self.components if c.primary)

    @property
    def secondary_components(self) -> tuple[Component, ...]:
        return tuple(c for c in self.components if not c.primary)


@dataclass(frozen=True)
class MechanismSignature:
    """Predicted pattern of the four diagnostic columns under one access mechanism.

    ``access_after_lineup`` is "shrinks_half" when the access contrast with the
    teammate-usage control is at most half the magnitude of the contrast
    without it, and "stays" otherwise.
    """

    mechanism: str
    access: Direction
    off_ball_pressure: Direction
    passes_per_open_second: Direction
    access_after_lineup: LineupResponse

    def __post_init__(self):
        _require_choice(self.mechanism, MECHANISM_NAMES, "mechanism")
        what = f"mechanism {self.mechanism!r}"
        for column in ("access", "off_ball_pressure", "passes_per_open_second"):
            _require_choice(getattr(self, column), SIGNATURE_DIRECTIONS, f"{what} {column}")
        _require_choice(self.access_after_lineup, LINEUP_RESPONSES, f"{what} access_after_lineup")


MECHANISM_COLUMNS: tuple[str, ...] = tuple(
    f.name for f in fields(MechanismSignature) if f.name != "mechanism"
)


def check_primary_counts(scenarios: Sequence[Scenario]) -> None:
    """Raise unless the scenarios are A-F with 4, 4, 4, 2, 3, 4 primary components (21)."""
    if sum(PRIMARY_COUNTS.values()) != N_PRIMARY_COMPONENTS:
        raise SpecificationError(
            f"PRIMARY_COUNTS sums to {sum(PRIMARY_COUNTS.values())}, not {N_PRIMARY_COMPONENTS}"
        )
    ids = tuple(scenario.id for scenario in scenarios)
    if ids != tuple(PRIMARY_COUNTS):
        raise SpecificationError(
            f"scenarios are {ids}; the pre-registration has {tuple(PRIMARY_COUNTS)}"
        )
    wrong = [
        f"{s.id} has {len(s.primary_components)} (expected {PRIMARY_COUNTS[s.id]})"
        for s in scenarios if len(s.primary_components) != PRIMARY_COUNTS[s.id]
    ]
    if wrong:
        raise SpecificationError(
            "primary component counts differ from the pre-registration: " + "; ".join(wrong)
        )


def validate_specification(
    scenarios: Sequence[Scenario], mechanisms: Sequence[MechanismSignature]
) -> None:
    """Registry-level checks, run at import before any data is loaded."""
    unread = [c for c in ("tier",) + COUNT_COLUMNS if c not in ANOMALY_COLUMNS]
    if unread:
        raise SpecificationError(f"scenarios.anomaly does not produce predicate columns {unread}")
    check_primary_counts(scenarios)
    ids = [component.id for scenario in scenarios for component in scenario.components]
    if len(set(ids)) != len(ids):
        raise SpecificationError("component ids repeat across scenarios")
    for measure in MEASURE_REGISTRY.values():
        if LINEUP_CONTROL in measure.controls + measure.factors:
            raise SpecificationError(
                f"measure {measure.name!r} uses {LINEUP_CONTROL!r}, which only the "
                "mechanism diagnostic may use"
            )
    names = tuple(signature.mechanism for signature in mechanisms)
    if names != MECHANISM_NAMES:
        raise SpecificationError(f"mechanisms are {names}; expected {MECHANISM_NAMES}")
    patterns = {tuple(getattr(s, column) for column in MECHANISM_COLUMNS) for s in mechanisms}
    if len(patterns) != len(mechanisms):
        raise SpecificationError("two mechanism signatures are identical")
    for name in MECHANISM_TRIGGER_MEASURES:
        _require_choice(name, MEASURE_REGISTRY, "mechanism trigger measure")
    for tier in MECHANISM_TRIGGER_TIERS:
        _require_choice(tier, GROUP_PREDICATES, "mechanism trigger tier")
    if tuple(MECHANISM_COLUMN_PVALUES) != SIGNATURE_DIRECTIONS:
        raise SpecificationError(
            f"MECHANISM_COLUMN_PVALUES reads {tuple(MECHANISM_COLUMN_PVALUES)}; "
            f"expected {SIGNATURE_DIRECTIONS}"
        )


# --------------------------------------------------------------------------
# Measure registry (design "Measure registry (every pre-registered outcome)")
# --------------------------------------------------------------------------
MEASURE_REGISTRY: Mapping[str, Measure] = _index((
    # shot panel: one row per field-goal attempt in the hotness dataset
    Measure(
        "p_primary", "shot", "gaussian", SHOT_CONTROLS, SHOT_FACTORS,
        description="Expected-make probability of the shot (frozen Stage 3 model, "
                    "vendor shotQuality / 100).",
    ),
    Measure(
        "self_created", "shot", "binomial", SHOT_CONTROLS, SHOT_FACTORS,
        description="1 if the shot is not catch-and-shoot and its complexShotType is "
                    "dribblePullUp, stepback, shakeAndRaise or offMove, or its touch "
                    "includes an isolation or a drive with category iso.",
    ),
    Measure(
        "catch_and_shoot", "shot", "binomial", SHOT_CONTROLS, SHOT_FACTORS,
        description="1 if the shot is catch-and-shoot (shots.catchAndShoot).",
    ),
    Measure(
        "contested", "shot", "binomial", SHOT_CONTROLS, SHOT_FACTORS,
        description="1 if the contest level is average or plus (shots.contested); "
                    "blocked shots are missing because a block is always a miss.",
    ),
    Measure(
        "shot_defender_distance", "shot", "gaussian",
        SHOT_CONTROLS + SHOT_CONTEXT_CONTROLS, SHOT_FACTORS, tracking=True,
        description="Tracked distance (ft) from the shooter to the nearest defender at "
                    "the shot start (Stage 4.5 tracking_defender_distance_start), "
                    "controlling for shot distance and shot clock.",
    ),
    Measure(
        "current_residual", "shot", "gaussian", SHOT_CONTROLS, SHOT_FACTORS,
        description="Y_raw - p_primary of the shot itself (Stage 4 residual_primary); "
                    "a shot attribute that moves with its shot under permutation.",
    ),
    # touch panel: one row per touch
    Measure(
        "catch_dist_to_hoop", "touch", "gaussian", TOUCH_CONTROLS, TOUCH_FACTORS,
        description="Distance (ft) from the touch start location to the fitted "
                    "offensive hoop, on frontcourt touches only: a touch is in the "
                    "frontcourt when its event-table start location has "
                    f"x < {FRONTCOURT_X_MAX:g} (the offensive half; the fitted hoop is at "
                    "about (-40.75, 0)). Touches that start in the backcourt "
                    f"(x >= {FRONTCOURT_X_MAX:g}) or have no location are missing and "
                    "drop out of the model.",
    ),
    Measure(
        "touch_defender_distance", "touch", "gaussian", TOUCH_CONTROLS, TOUCH_FACTORS,
        tracking=True,
        description="Tracked distance (ft) from the player to the nearest defender at "
                    "the touch start.",
    ),
    Measure(
        "n_def_within_6ft_start", "touch", "poisson", TOUCH_CONTROLS, TOUCH_FACTORS,
        tracking=True,
        description="Number of defenders within 6 ft of the player at the touch start.",
    ),
    Measure(
        "aggressive_pick_coverage", "touch", "binomial", TOUCH_CONTROLS, TOUCH_FACTORS,
        description="1 if a pick on the touch has the player as ball handler and "
                    "bhrDefType is blitz or scrDefType is blitz or show.",
    ),
    Measure(
        "passed_out", "touch", "binomial", TOUCH_CONTROLS, TOUCH_FACTORS,
        description="1 if the touch outcomes include a pass and no shot.",
    ),
    Measure(
        "release_time", "touch", "gaussian", TOUCH_CONTROLS, TOUCH_FACTORS,
        description="Seconds from the touch start to the release of the shot taken on "
                    "the touch (shots.releaseTime); touches carry no release-time field, "
                    "so touches without a shot are missing.",
    ),
    # opportunity population: every offensive player on court, touches or not
    Measure(
        "any_touch", "opportunity", "binomial", OPPORTUNITY_CONTROLS, OPPORTUNITY_FACTORS,
        description="1 if the player touched the ball during the chance; zero-touch "
                    "player-chances are kept.",
    ),
    Measure(
        "touch_count", "opportunity", "poisson", OPPORTUNITY_CONTROLS, OPPORTUNITY_FACTORS,
        description="Number of the player's touches during the chance.",
    ),
    Measure(
        "touches_per_100_poss", "player_possession", "poisson",
        POSSESSION_CONTROLS, POSSESSION_FACTORS,
        description="The player's touches in the possession, summed over its chances "
                    "(a count per on-court possession; reported per 100 possessions).",
    ),
    Measure(
        "first_touch_hazard", "person_second", "binomial",
        PERSON_SECOND_CONTROLS, PERSON_SECOND_FACTORS,
        description="1 in the 1-second bin that contains the player's first touch of "
                    "the chance, else 0; touchless chances are censored at the chance end. "
                    f"The time factor time_bin is the bin index capped at "
                    f"{HAZARD_TIME_BIN_CAP} (FIBA shot clock): levels 0 to "
                    f"{HAZARD_TIME_BIN_CAP - 1} are single seconds and level "
                    f"{HAZARD_TIME_BIN_CAP} pools seconds {HAZARD_TIME_BIN_CAP}+.",
    ),
    Measure(
        "passes_received", "opportunity", "poisson", OPPORTUNITY_CONTROLS, OPPORTUNITY_FACTORS,
        description="Completed passes whose receiverId is the player, self-passes "
                    "excluded.",
    ),
    Measure(
        "denial_share", "opportunity", "gaussian", OPPORTUNITY_CONTROLS, OPPORTUNITY_FACTORS,
        tracking=True,
        description="Share of once-per-second samples, while a teammate holds the ball, "
                    "in which a defender within 6 ft is between the player and the ball "
                    "holder.",
    ),
    Measure(
        "passes_per_open_second", "opportunity", "poisson",
        OPPORTUNITY_CONTROLS, OPPORTUNITY_FACTORS, offset=OPEN_SECONDS, tracking=True,
        description="Completed passes received during open seconds (a count, the "
                    "design's passes_while_open), modelled as a rate with offset "
                    "log(open_seconds); rows with open_seconds = 0 are excluded.",
    ),
), "name", "measure")


# --------------------------------------------------------------------------
# Group predicates (comparison and baseline groups)
# --------------------------------------------------------------------------
GROUP_PREDICATES: Mapping[str, GroupPredicate] = _index((
    *(GroupPredicate(tier, (tier,)) for tier in TIERS),
    # Scenario C: moderate/far rows split by every prior make in the game.
    # Moderate/far rows with fewer than PRIOR_MAKES_EARLY[0] prior makes are
    # in neither group.
    GroupPredicate("early", ("moderate", "far"), (
        ("prior_makes", ">=", PRIOR_MAKES_EARLY[0]),
        ("prior_makes", "<=", PRIOR_MAKES_EARLY[-1]),
    )),
    GroupPredicate("late", ("moderate", "far"), (
        ("prior_makes", ">=", PRIOR_MAKES_LATE_MIN),
    )),
    # Scenario E: complementary streak conditions keep the two groups disjoint.
    GroupPredicate("streak_low_z", ("reference", "ordinary"), (
        ("prior_make_streak", ">=", PRIOR_MAKE_STREAK_MIN),
    )),
    GroupPredicate("reference_no_streak", ("reference",), (
        ("prior_make_streak", "<", PRIOR_MAKE_STREAK_MIN),
    )),
), "label", "group")


def _z_range(tier: str) -> str:
    lo, hi = HOT_THRESHOLDS[tier]
    if lo is None:
        return f"z < {hi:g}"
    if hi is None:
        return f"z >= {lo:g}"
    return f"{lo:g} <= z < {hi:g}"


def _tier_vs_reference(tier: str) -> str:
    return f"{tier} tier ({_z_range(tier)}) vs reference tier ({_z_range('reference')})"


# --------------------------------------------------------------------------
# Scenarios (design "Pre-registered components per scenario")
# Component fields: scenario, role, primary, measure, comparison, baseline, direction
# --------------------------------------------------------------------------
SCENARIOS: tuple[Scenario, ...] = (
    Scenario("A", "Ordinary hot streak", _tier_vs_reference("ordinary"), (
        Component("A", "defense", True, "touch_defender_distance", "ordinary", "reference", "no_change"),
        Component("A", "defense", True, "aggressive_pick_coverage", "ordinary", "reference", "no_change"),
        Component("A", "offense", True, "p_primary", "ordinary", "reference", "no_change"),
        Component("A", "offense", True, "self_created", "ordinary", "reference", "no_change"),
    )),
    Scenario("B", "Unexpected breakout", _tier_vs_reference("far"), (
        Component("B", "defense", True, "touch_defender_distance", "far", "reference", "no_change"),
        Component("B", "defense", True, "n_def_within_6ft_start", "far", "reference", "no_change"),
        Component("B", "offense", True, "self_created", "far", "reference", "increase"),
        Component("B", "offense", True, "p_primary", "far", "reference", "decrease"),
    )),
    Scenario(
        "C", "Delayed defensive recognition",
        f"early = moderate or far tier with {PRIOR_MAKES_EARLY[0]}-{PRIOR_MAKES_EARLY[-1]} "
        f"prior makes, vs reference tier ({_z_range('reference')}); late = moderate or far "
        f"tier with at least {PRIOR_MAKES_LATE_MIN} prior makes, vs early. Moderate- or "
        f"far-tier rows with fewer than {PRIOR_MAKES_EARLY[0]} prior makes are in neither "
        "group.",
        (
            Component("C", "defense", True, "shot_defender_distance", "early", "reference", "not_lower"),
            Component("C", "defense", True, "shot_defender_distance", "late", "early", "decrease"),
            Component("C", "offense", True, "p_primary", "early", "reference", "not_lower"),
            Component("C", "offense", True, "contested", "late", "early", "increase"),
        ),
    ),
    Scenario("D", "Defensive overreaction", _tier_vs_reference("moderate"), (
        Component("D", "defense", True, "denial_share", "moderate", "reference", "increase"),
        Component("D", "offense", True, "any_touch", "moderate", "reference", "decrease"),
        # Secondary (exploratory): the four other access measures, release time
        # and the pass-out rate.
        Component("D", "offense", False, "touch_count", "moderate", "reference", "decrease"),
        Component("D", "offense", False, "touches_per_100_poss", "moderate", "reference", "decrease"),
        Component("D", "offense", False, "first_touch_hazard", "moderate", "reference", "decrease"),
        Component("D", "offense", False, "passes_received", "moderate", "reference", "decrease"),
        Component("D", "offense", False, "release_time", "moderate", "reference", "decrease"),
        Component("D", "offense", False, "passed_out", "moderate", "reference", "increase"),
    )),
    Scenario(
        "E", "Confidence without improved efficiency",
        f"streak_low_z = reference or ordinary tier (z < {HOT_THRESHOLDS['ordinary'][1]:g}) "
        f"with a prior make streak of at least {PRIOR_MAKE_STREAK_MIN}, vs "
        f"reference_no_streak = reference tier ({_z_range('reference')}) with a prior make "
        f"streak below {PRIOR_MAKE_STREAK_MIN}. The groups are disjoint.",
        (
            Component("E", "defense", True, "touch_defender_distance",
                      "streak_low_z", "reference_no_streak", "no_change"),
            Component("E", "offense", True, "self_created",
                      "streak_low_z", "reference_no_streak", "increase"),
            Component("E", "offense", True, "p_primary",
                      "streak_low_z", "reference_no_streak", "decrease"),
            # Secondary (exploratory): efficiency not above the baseline.
            Component("E", "offense", False, "current_residual",
                      "streak_low_z", "reference_no_streak", "not_higher"),
        ),
    ),
    Scenario("F", "Successful defensive adaptation", _tier_vs_reference("far"), (
        Component("F", "defense", True, "touch_defender_distance", "far", "reference", "decrease"),
        Component("F", "offense", True, "catch_and_shoot", "far", "reference", "increase"),
        Component("F", "offense", True, "self_created", "far", "reference", "decrease"),
        Component("F", "offense", True, "catch_dist_to_hoop", "far", "reference", "increase"),
    )),
)


# --------------------------------------------------------------------------
# Access-mechanism signatures (design "Access-mechanism signatures")
# Fields: mechanism, access, off_ball_pressure, passes_per_open_second, access_after_lineup
# --------------------------------------------------------------------------
MECHANISMS: tuple[MechanismSignature, ...] = (
    MechanismSignature("restriction", "decrease", "increase", "no_change", "stays"),
    MechanismSignature("teammate_choice", "decrease", "no_change", "decrease", "stays"),
    MechanismSignature("fewer_opportunities", "decrease", "no_change", "no_change", "shrinks_half"),
)

validate_specification(SCENARIOS, MECHANISMS)

COMPONENTS: tuple[Component, ...] = tuple(c for s in SCENARIOS for c in s.components)


def _panel_columns() -> Mapping[str, tuple[str, ...]]:
    columns: dict[str, list[str]] = {panel: [] for panel in PANELS}
    for m in MEASURE_REGISTRY.values():
        for name in (m.name, *m.controls, *m.factors, *((m.offset,) if m.offset else ())):
            if name not in columns[m.panel]:
                columns[m.panel].append(name)
    return MappingProxyType({panel: tuple(names) for panel, names in columns.items()})


# Model columns each panel must carry: outcomes, controls, factors and offsets.
PANEL_COLUMNS: Mapping[str, tuple[str, ...]] = _panel_columns()


# --------------------------------------------------------------------------
# SCENARIO_SPEC.md and its SHA-256
# --------------------------------------------------------------------------
# The document is rendered from the frozen objects above and nothing else: no
# data, clock, path or environment value enters it, and rendering opens no
# file. Rows follow frozen tuple order, and mapping contents are sorted by keys
# taken from those tuples. Margins are written exactly (the shortest decimal
# that round-trips, so changing a margin changes the hash); other numbers use
# fixed formats. Lines end in "\n" and the UTF-8 bytes are written in binary
# mode, so no platform converts line endings and every render is
# byte-identical.

_PRIMARY_ANOMALY = "q"  # z_q is primary; the other definitions are sensitivity runs
_MARGIN_UNITS: Mapping[str, str] = MappingProxyType(
    {"gaussian": "outcome SD", "binomial": "log-odds", "poisson": "log-rate"}
)
_RATIO_NAMES: Mapping[str, str] = MappingProxyType({"binomial": "OR", "poisson": "IRR"})
_DIRECTION_MEANINGS: Mapping[str, str] = MappingProxyType({
    "increase": "the comparison group is higher than the baseline",
    "decrease": "the comparison group is lower than the baseline",
    "no_change": "equivalence: the difference lies inside (-m, m)",
    "not_lower": "non-inferiority: the comparison group is not lower than the baseline by "
                 "m or more",
    "not_higher": "non-superiority: the comparison group is not higher than the baseline by "
                  "m or more",
})
_MECHANISM_MEANINGS: Mapping[str, str] = MappingProxyType({
    "restriction": "defenders restrict the player's access",
    "teammate_choice": "teammates choose not to pass",
    "fewer_opportunities": "fewer opportunities from lineup or role changes",
})


def _number(value: float) -> str:
    """Exact text of a frozen float: the shortest decimal that round-trips."""
    return repr(float(value))


def _code(name: Any) -> str:
    return f"`{name}`"


def _names(names: Sequence[str]) -> str:
    return ", ".join(_code(name) for name in names) or "-"


def _text(value: Any) -> str:
    """``value`` on one line: each run of whitespace, line breaks included, becomes a space."""
    return " ".join(str(value).split())


def _unique(values: Any) -> list[str]:
    return list(dict.fromkeys(values))


def _table(header: Sequence[Any], rows: Sequence[Sequence[Any]]) -> list[str]:
    """Markdown table lines; each cell is put on one line with ``|`` escaped."""
    def line(cells: Sequence[Any]) -> str:
        return "| " + " | ".join(_text(cell).replace("|", "\\|") for cell in cells) + " |"

    return [line(header), "|" + "|".join("---" for _ in header) + "|", *(line(r) for r in rows)]


def _scale(family: str, margin: float) -> str:
    """Unit of a margin; for binary and count outcomes also the ratio band exp(-m) to exp(m)."""
    unit = _MARGIN_UNITS[family]
    if family not in _RATIO_NAMES:
        return unit
    return f"{unit} ({_RATIO_NAMES[family]} {math.exp(-margin):.2f} to {math.exp(margin):.2f})"


def _group_order(predicate: GroupPredicate) -> tuple[int, int, str]:
    """Single-tier groups in tier order, then the other groups by label."""
    if predicate.label in TIERS:
        return (0, TIERS.index(predicate.label), predicate.label)
    return (1, 0, predicate.label)


def _anomaly_section() -> list[str]:
    if _PRIMARY_ANOMALY not in ANOMALY_DEFINITIONS:
        raise SpecificationError(f"no anomaly definition {_PRIMARY_ANOMALY!r} to mark primary")
    definitions = [
        (_code(f"z_{key}"), _code(ANOMALY_DEFINITIONS[key]),
         "primary" if key == _PRIMARY_ANOMALY else "sensitivity")
        for key in sorted(ANOMALY_DEFINITIONS)
    ]
    tiers = [(_code(tier), _code(_z_range(tier))) for tier in TIERS]
    return [
        "## Performance anomaly and tiers",
        "",
        "A row's anomaly uses only the player's shots in the game strictly before the row's "
        "reference point:",
        "",
        "```text",
        "z = sum(y - p) / sqrt(sum(p * (1 - p)))",
        "```",
        "",
        "where y is the 0/1 make indicator and p the shot's expected-make probability.",
        "",
        *_table(("Anomaly", "Expected-make probability p", "Run"), definitions),
        "",
        *_table(("Tier", "z range"), tiers),
        "",
        f"A row has a tier only when it has at least {MIN_PRIOR_SHOTS_FOR_TIER} prior shots in "
        "the player-game and a positive variance sum; otherwise its tier is undefined and the "
        f"row is in no group. A z within {_number(Z_SNAP_TOLERANCE)} of a threshold counts as "
        "on it, and a threshold belongs to the tier above it.",
        "",
        "`prior_makes` counts every make among the prior shots in the game, from the player's "
        "first shot with no run start. `prior_make_streak` counts the consecutive makes "
        "immediately before the reference point and is reset to 0 by a miss.",
        "",
    ]


def _group_section() -> list[str]:
    rows = []
    for predicate in sorted(GROUP_PREDICATES.values(), key=_group_order):
        label = predicate.label
        comparison = _unique(c.scenario for c in COMPONENTS if c.comparison == label)
        baseline = _unique(c.scenario for c in COMPONENTS if c.baseline == label)
        rows.append((_code(label), _code(predicate.describe()),
                     ", ".join(comparison) or "-", ", ".join(baseline) or "-"))
    return [
        "## Groups",
        "",
        "Each component compares a comparison group with a baseline group. Membership is read "
        f"from each row's anomaly columns {_names(('tier',) + COUNT_COLUMNS)}; a row with a "
        "missing value is in no group.",
        "",
        *_table(("Group", "Definition", "Comparison in", "Baseline in"), rows),
        "",
        "Every component's comparison and baseline groups are disjoint (checked at import).",
        "",
    ]


def _scenario_section() -> list[str]:
    rows: list[tuple[Any, ...]] = [
        (s.id, s.name, s.tier_condition, len(s.primary_components), len(s.secondary_components))
        for s in SCENARIOS
    ]
    rows.append(("Total", "", "",
                 sum(len(s.primary_components) for s in SCENARIOS),
                 sum(len(s.secondary_components) for s in SCENARIOS)))
    counts = ", ".join(f"{s.id} {PRIMARY_COUNTS[s.id]}" for s in SCENARIOS)
    return [
        "## Scenarios",
        "",
        *_table(("Scenario", "Name", "Group condition", "Primary", "Secondary"), rows),
        "",
        f"Pre-registered primary components: {counts} ({N_PRIMARY_COMPONENTS} in total), "
        "checked at import. Primary components decide their scenario's verdict. Secondary "
        "components are exploratory: they are reported with their estimates and unadjusted "
        "p-values and take no part in the verdicts or in either Holm family.",
        "",
    ]


def _component_section() -> list[str]:
    rows = []
    for c in COMPONENTS:
        measure = MEASURE_REGISTRY[c.measure]
        rows.append((
            _code(c.id), c.scenario, c.role, "primary" if c.primary else "secondary",
            _code(c.measure), _code(c.comparison), _code(c.baseline), c.direction,
            _number(measure.margin), _scale(measure.family, measure.margin),
        ))
    return [
        "## Components",
        "",
        "A component id is `scenario.measure.comparison_vs_baseline`. The direction is the "
        "predicted change of the comparison group relative to the baseline, and m is the "
        "measure's margin.",
        "",
        *_table(("Component", "Scenario", "Role", "Primary/secondary", "Measure",
                 "Comparison", "Baseline", "Direction", "Margin m", "Scale"), rows),
        "",
    ]


def _direction_section() -> list[str]:
    rows = [(direction, _DIRECTION_MEANINGS[direction]) for direction in DIRECTIONS]
    defaults = "; ".join(
        f"{family} {_number(DEFAULT_MARGINS[family])} {_scale(family, DEFAULT_MARGINS[family])}"
        for family in FAMILIES
    )
    return [
        "## Directions and margins",
        "",
        *_table(("Direction", "Prediction"), rows),
        "",
        "The margin m applies to no_change, not_lower and not_higher. It is in outcome-SD "
        "units for gaussian measures and on the log-odds (binomial) or log-rate (poisson) "
        "scale for binary and count measures, where it bounds the odds or rate ratio between "
        f"exp(-m) and exp(m). Family defaults: {defaults}. A measure may set its own margin.",
        "",
    ]


def _measure_section() -> list[str]:
    measures = sorted(MEASURE_REGISTRY.values(), key=lambda m: (PANELS.index(m.panel), m.name))
    rows = [
        (_code(m.name), m.panel, m.family, _names(m.controls), _names(m.factors),
         _number(m.margin), _scale(m.family, m.margin),
         _code(f"log({m.offset})") if m.offset else "-", "yes" if m.tracking else "no")
        for m in measures
    ]
    return [
        "## Measure registry",
        "",
        "A measure's name is its outcome column on its panel. Controls are continuous columns "
        "and factors categorical columns of the same panel, and the player effect is absorbed "
        "in every model.",
        "",
        *_table(("Measure", "Panel", "Family", "Controls", "Factors", "Margin m", "Scale",
                 "Offset", "Tracking"), rows),
        "",
        "Tracking measures are computed from tracking frames. They are fit on usable chances "
        "(qualityIndex >= 3) in the primary run and on all chances in the all-chances "
        "sensitivity run; event-derived measures always use all chances.",
        "",
        f"No measure controls for {_names(FORBIDDEN_CONTROLS)}. {_code(LINEUP_CONTROL)} "
        "(summed season usage of the other four on-court offensive players) is reserved for "
        "the mechanism diagnostic.",
        "",
        "### Measure definitions",
        "",
        *(f"- {_code(m.name)} ({m.panel}): {_text(m.description)}" for m in measures),
        "",
    ]


def _mechanism_section() -> list[str]:
    rows = [
        (f"{_code(s.mechanism)}: {_MECHANISM_MEANINGS[s.mechanism]}",
         *(getattr(s, column) for column in MECHANISM_COLUMNS))
        for s in MECHANISMS
    ]
    measures = " or ".join(_code(name) for name in MECHANISM_TRIGGER_MEASURES)
    tiers = " or ".join(_code(tier) for tier in MECHANISM_TRIGGER_TIERS)
    alpha = _number(MECHANISM_ALPHA)
    if MECHANISM_UNCHANGED_RULE != "not_significant":  # pragma: no cover - guards the wording
        raise SpecificationError(f"no wording for mechanism rule {MECHANISM_UNCHANGED_RULE!r}")
    p = {direction: _code(MECHANISM_COLUMN_PVALUES[direction]) for direction in SIGNATURE_DIRECTIONS}
    columns = ", ".join(_code(column) for column in MECHANISM_COLUMNS[:3])
    return [
        "## Access-mechanism diagnostic",
        "",
        f"The diagnostic runs when {measures} shows a change, a two-sided permutation p "
        f"({p['no_change']}) <= {alpha}, for the {tiers} tier vs the reference tier. It is "
        "reported beside the scenario verdicts and is not part of them; its contrasts are in "
        "neither Holm family.",
        "",
        *_table(("Mechanism",) + MECHANISM_COLUMNS, rows),
        "",
        f"The columns {columns} are tier-vs-reference contrasts of `any_touch`, "
        "`denial_share` and `passes_per_open_second`. A column reads `increase` when the "
        f"one-sided permutation p {p['increase']} <= {alpha}, `decrease` when the one-sided "
        f"permutation p {p['decrease']} <= {alpha}, and `no_change` when it is not significant: "
        f"the two-sided permutation p {p['no_change']} > {alpha}. `no_change` is not an "
        "equivalence test and uses no margin. A column that reads none of these, or whose "
        "contrast is insufficient, is unresolved and matches no signature.",
        "",
        f"`shrinks_half` means the access contrast with the {_code(LINEUP_CONTROL)} control is "
        "at most half the magnitude of the access contrast without it (bias-corrected "
        "estimates); `stays` means it is not. A mechanism is attributed only when every column "
        "matches its signature; otherwise the result is mixed or unresolved.",
        "",
    ]


def render_scenario_spec() -> str:
    """SCENARIO_SPEC.md rendered from the frozen specification objects.

    Uses only this module's frozen objects: it opens no file, imports nothing
    and loads no data. Nothing environment-dependent enters the text, lines
    end in ``"\\n"``, and every call returns the same string.
    """
    lines = [
        "# Stage 4.6 pre-registered scenario specification",
        "",
        # Keep the original module name: this text is hashed, and the hash was recorded
        # before the package was renamed from stage46 to scenarios.
        "Rendered by `stage46.spec.render_scenario_spec()` from the frozen objects in "
        "`stage46.spec`, without loading any data. The SHA-256 of this file is the "
        "specification hash recorded in `stage46_status.json` and "
        "`STAGE46_SCENARIO_REPORT.md`; changing any anomaly definition, group, scenario, "
        "component, direction, margin, measure or mechanism signature changes it.",
        "",
        *_anomaly_section(),
        *_group_section(),
        *_scenario_section(),
        *_component_section(),
        *_direction_section(),
        *_measure_section(),
        *_mechanism_section(),
    ]
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + "\n"


def _spec_bytes() -> bytes:
    return render_scenario_spec().encode("utf-8")


def spec_hash() -> str:
    """SHA-256 hex digest of the bytes :func:`write_scenario_spec` writes; writes nothing."""
    return hashlib.sha256(_spec_bytes()).hexdigest()


def write_scenario_spec(path: str | os.PathLike[str]) -> str:
    """Write SCENARIO_SPEC.md to ``path`` and return its SHA-256 hex digest.

    The file holds the UTF-8 bytes of :func:`render_scenario_spec`, written in
    binary mode so no platform converts the ``"\\n"`` line endings; the parent
    directory is created if missing. No other file is opened and no data is
    loaded. The digest equals :func:`spec_hash` and the SHA-256 of the file.
    """
    data = _spec_bytes()
    target = os.fspath(path)
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    with open(target, "wb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()

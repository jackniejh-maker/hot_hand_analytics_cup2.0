"""Component tests, the two Holm families and the scenario verdicts.

Every pre-registered component's prediction (``scenarios.spec`` directions)
maps to a *support* p-value, its own test of the prediction, and a
*contradiction* p-value, the evidence against it:

============  ===================  ====================  ==========================
direction     support p            contradiction p       contradicts also needs
============  ===================  ====================  ==========================
increase      ``p_increase``       ``p_decrease``        -
decrease      ``p_decrease``       ``p_increase``        -
no_change     ``p_equivalence``    ``p_two_sided``       ``p_equivalence > 0.05``
not_lower     ``p_noninferiority`` ``p_decrease``        ``p_noninferiority > 0.05``
not_higher    ``p_nonsuperiority`` ``p_increase``        ``p_nonsuperiority > 0.05``
============  ===================  ====================  ==========================

* A component passes exactly when its support p is at most :data:`ALPHA`
 .
* A component whose ``ContrastResult.status`` is anything other than
  ``"ok"`` is insufficient: support p = contradiction p = 1 and it does not
  pass. Primary insufficient components stay in both Holm
  families, so the families always hold 6 and 21 members.
* Secondary components are exploratory: their unadjusted support and
  contradiction p-values are reported, they never enter a Holm family and
  they change no verdict.

Contradiction family: one Holm adjustment over the
contradiction p-values of all 21 primary components. A primary component
contradicts when its Holm-adjusted contradiction p is at most ALPHA and, for
no_change / not_lower / not_higher, its support p is above ALPHA.

Scenario family: the scenario p is the
largest support p among the scenario's primary components (intersection-union
test); one Holm adjustment over the six scenario p-values. A scenario is
supported when its Holm-adjusted scenario p is at most ALPHA, contradicted
when any of its primary components contradicts, and inconclusive otherwise.
The design proves that supported and contradicted cannot both hold; if they
ever do, :class:`VerdictError` is raised rather than a verdict picked.

Every comparison is the literal ``p <= ALPHA`` on the computed floats, with no
tolerance, so the tables reproduce exactly from the reported p-values.

Inputs are either ``scenarios.contrasts.ContrastResult`` objects or rows of
``scenarios.contrasts.results_table`` (a DataFrame, for example read back from
CSV). The pre-registered :class:`scenarios.spec.Component` is authoritative for
a component's scenario, primary flag and direction; a result whose own
descriptors disagree with it raises.

The access-mechanism diagnostic is in the last
section: :func:`mechanism_components` / :func:`run_mechanism_contrasts`
build its tier-vs-reference contrasts, :func:`mechanism_trigger` decides
whether a tier runs (two-sided p <= ALPHA on any_touch or
touches_per_100_poss), :func:`classify_direction` and :func:`classify_lineup`
read the four columns ("unchanged" = two-sided p > ALPHA, not an equivalence
test), :func:`attribute_mechanism` matches them against the signatures and
:func:`mechanism_diagnostic_table` writes one row per tier. It is separate
from the verdicts and enters neither Holm family.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .contrasts import OK, RESULT_COLUMNS, ContrastResult
from .spec import DIRECTIONS, N_PRIMARY_COMPONENTS, SCENARIOS, Component, Scenario

ALPHA = 0.05
N_SCENARIOS = 6

# The spec's direction names (scenarios.spec.Direction), in its order.
INCREASE, DECREASE, NO_CHANGE, NOT_LOWER, NOT_HIGHER = DIRECTIONS
if DIRECTIONS != ("increase", "decrease", "no_change", "not_lower", "not_higher"):  # pragma: no cover
    raise ImportError(f"scenarios.spec.DIRECTIONS changed order: {DIRECTIONS}")

SUPPORT_P: Mapping[str, str] = MappingProxyType({
    INCREASE: "p_increase",
    DECREASE: "p_decrease",
    NO_CHANGE: "p_equivalence",
    NOT_LOWER: "p_noninferiority",
    NOT_HIGHER: "p_nonsuperiority",
})
CONTRADICTION_P: Mapping[str, str] = MappingProxyType({
    INCREASE: "p_decrease",
    DECREASE: "p_increase",
    NO_CHANGE: "p_two_sided",
    NOT_LOWER: "p_decrease",
    NOT_HIGHER: "p_increase",
})
# Directions whose contradiction also needs the support test to fail.
SUPPORT_MUST_FAIL: frozenset = frozenset({NO_CHANGE, NOT_LOWER, NOT_HIGHER})

SUPPORTED = "supported"
CONTRADICTED = "contradicted"
INCONCLUSIVE = "inconclusive"
VERDICTS: Tuple[str, ...] = (SUPPORTED, CONTRADICTED, INCONCLUSIVE)

# Columns that component_verdict_table adds to the results_table rows.
COMPONENT_VERDICT_COLUMNS: Tuple[str, ...] = (
    "support_p", "contradiction_p", "contradiction_p_holm",
    "passes", "contradicts", "exploratory", "insufficient",
)
SCENARIO_VERDICT_COLUMNS: Tuple[str, ...] = (
    "scenario_id", "name", "scenario_p", "scenario_p_holm", "supported", "contradicted",
    "verdict", "n_primary", "n_passing", "n_contradicting", "n_insufficient",
    "contradicting_components",
)

ResultLike = Union[ContrastResult, Mapping[str, Any], pd.Series]
ResultsLike = Union[pd.DataFrame, Iterable[ResultLike]]

_COMPONENT_INDEX: Mapping[str, Component] = MappingProxyType(
    {c.id: c for s in SCENARIOS for c in s.components}
)


class VerdictError(RuntimeError):
    """An internal inconsistency of the decision layer (for example a scenario
    both supported and contradicted, which the design rules out)."""


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ComponentDecision:
    """Support and contradiction p-values of one component, before any Holm step."""

    component: str
    scenario: str
    direction: str
    primary: bool
    exploratory: bool          # True for secondary components
    insufficient: bool         # status other than "ok"
    status: str
    support_p: float
    contradiction_p: float
    passes: bool               # support_p <= ALPHA (unadjusted)


@dataclass(frozen=True)
class ContradictionDecision:
    """One primary component's place in the contradiction Holm family."""

    component: str
    contradiction_p: float
    contradiction_p_holm: float
    contradicts: bool


@dataclass(frozen=True)
class ScenarioVerdict:
    """One scenario's intersection-union p, its Holm adjustment and its verdict."""

    scenario_id: str
    name: str
    scenario_p: float
    scenario_p_holm: float
    supported: bool
    contradicted: bool
    verdict: str
    n_primary: int
    n_passing: int
    n_contradicting: int
    n_insufficient: int
    contradicting_components: str   # comma-joined component ids


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _field(result: ResultLike, name: str, default: Any = None) -> Any:
    if isinstance(result, ContrastResult):
        return getattr(result, name, default)
    try:
        return result[name]
    except (KeyError, IndexError):
        return default


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1"):
            return True
        if text in ("false", "0"):
            return False
        raise ValueError(f"not a boolean: {value!r}")
    return bool(value)


def _rows(results: ResultsLike) -> List[ResultLike]:
    if isinstance(results, pd.DataFrame):
        return [row for _, row in results.iterrows()]
    return list(results)


def _component_for(result: ResultLike, lookup: Mapping[str, Component]) -> Component:
    cid = _field(result, "component")
    if _missing(cid) or str(cid) not in lookup:
        raise KeyError(f"result {cid!r} is not a component of the scenarios")
    return lookup[str(cid)]


def _check_descriptors(result: ResultLike, component: Component) -> None:
    """Raise when the result's own descriptors disagree with the pre-registration."""
    cid = _field(result, "component")
    if not _missing(cid) and str(cid) != component.id:
        raise ValueError(f"result {cid!r} is not component {component.id!r}")
    for name in ("scenario", "direction"):
        value = _field(result, name)
        if not _missing(value) and str(value) != "" and str(value) != getattr(component, name):
            raise ValueError(
                f"{component.id}: result {name} {value!r} differs from the "
                f"pre-registered {getattr(component, name)!r}"
            )
    primary = _field(result, "primary")
    # results carry primary=False by default, so only a non-default value can
    # be checked when the descriptors were never filled in.
    if not _missing(primary) and str(_field(result, "direction", "")) != "":
        if _as_bool(primary) != component.primary:
            raise ValueError(
                f"{component.id}: result primary {primary!r} differs from the "
                f"pre-registered {component.primary!r}"
            )


def _pvalue(result: ResultLike, name: str, component: Component) -> float:
    value = _field(result, name)
    p = math.nan if _missing(value) else float(value)
    if not (0.0 <= p <= 1.0):
        raise ValueError(
            f"{component.id}: status 'ok' but {name} = {value!r} is not a p-value in [0, 1]"
        )
    return p


def _decision_map(decisions: Union[Mapping[str, ComponentDecision], Iterable[ComponentDecision]]
                  ) -> Dict[str, ComponentDecision]:
    if isinstance(decisions, Mapping):
        items = list(decisions.values())
    else:
        items = list(decisions)
    out: Dict[str, ComponentDecision] = {}
    for decision in items:
        if decision.component in out:
            raise ValueError(f"component {decision.component!r} appears twice")
        out[decision.component] = decision
    return out


# --------------------------------------------------------------------------
# Component decisions
# --------------------------------------------------------------------------
def decide_component(result: ResultLike, component: Optional[Component] = None) -> ComponentDecision:
    """Support p, contradiction p and the unadjusted pass of one component.

    ``result`` is a ``ContrastResult`` or a ``results_table`` row.
    ``component`` defaults to the pre-registered component with the result's
    id. Status other than ``"ok"``: both p-values are 1 and the component does
    not pass. Otherwise the p-values are read through :data:`SUPPORT_P` and
    :data:`CONTRADICTION_P`; a missing or out-of-range p-value on an ``"ok"``
    result raises. Secondary components come back with ``exploratory=True``
    and their unadjusted p-values.
    """
    if component is None:
        component = _component_for(result, _COMPONENT_INDEX)
    _check_descriptors(result, component)
    status = _field(result, "status")
    status = "" if _missing(status) else str(status)
    insufficient = status != OK
    if insufficient:
        support_p = contradiction_p = 1.0
    else:
        support_p = _pvalue(result, SUPPORT_P[component.direction], component)
        contradiction_p = _pvalue(result, CONTRADICTION_P[component.direction], component)
    return ComponentDecision(
        component=component.id,
        scenario=component.scenario,
        direction=component.direction,
        primary=component.primary,
        exploratory=not component.primary,
        insufficient=insufficient,
        status=status,
        support_p=support_p,
        contradiction_p=contradiction_p,
        passes=(not insufficient) and support_p <= ALPHA,
    )


# --------------------------------------------------------------------------
# Holm
# --------------------------------------------------------------------------
def holm(pvalues: Union[Mapping[str, float], Sequence[float], np.ndarray]
         ) -> Union[Dict[str, float], np.ndarray]:
    """Holm step-down adjusted p-values.

    Sort ascending; the i-th smallest (1-based) of m is multiplied by
    ``m - i + 1``; a running maximum keeps the adjusted values monotone and
    they are capped at 1. Ties keep their input order. A mapping returns a
    dict with the same keys (in input order), a sequence an array. NaN or a
    value outside [0, 1] raises.
    """
    keys: Optional[List[str]] = None
    if isinstance(pvalues, Mapping):
        keys = list(pvalues.keys())
        values = np.array([pvalues[k] for k in keys], dtype=float)
    else:
        values = np.asarray(pvalues, dtype=float).ravel()
    if np.any(~np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError(f"holm needs p-values in [0, 1] with no NaN, got {values.tolist()}")
    m = values.size
    adjusted = np.empty(m)
    if m:
        order = np.argsort(values, kind="stable")
        scaled = (m - np.arange(m)) * values[order]
        adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    if keys is None:
        return adjusted
    return {k: float(a) for k, a in zip(keys, adjusted)}


# --------------------------------------------------------------------------
# Contradiction family
# --------------------------------------------------------------------------
def contradiction_decisions(
    decisions: Union[Mapping[str, ComponentDecision], Iterable[ComponentDecision]],
    *,
    family_size: int = N_PRIMARY_COMPONENTS,
) -> Dict[str, ContradictionDecision]:
    """Holm over the contradiction p-values of every primary component.

    Secondary decisions are ignored. The family must have exactly
    ``family_size`` members (21 for the pre-registration; insufficient
    components are in it at p = 1), else ``ValueError``. A component
    contradicts when its adjusted p is at most ALPHA and, for no_change /
    not_lower / not_higher, its support p is above ALPHA.
    """
    primary = {cid: d for cid, d in _decision_map(decisions).items() if d.primary}
    if len(primary) != family_size:
        raise ValueError(
            f"the contradiction family has {len(primary)} primary components; "
            f"expected {family_size}"
        )
    adjusted = holm({cid: d.contradiction_p for cid, d in primary.items()})
    out: Dict[str, ContradictionDecision] = {}
    for cid, d in primary.items():
        contradicts = adjusted[cid] <= ALPHA
        if d.direction in SUPPORT_MUST_FAIL:
            contradicts = contradicts and d.support_p > ALPHA
        if contradicts and d.passes:  # pragma: no cover - ruled out by the design
            raise VerdictError(f"{cid} both passes and contradicts")
        out[cid] = ContradictionDecision(cid, d.contradiction_p, adjusted[cid], bool(contradicts))
    return out


# --------------------------------------------------------------------------
# Scenario family
# --------------------------------------------------------------------------
def scenario_verdicts(
    decisions: Union[Mapping[str, ComponentDecision], Iterable[ComponentDecision]],
    contradictions: Mapping[str, ContradictionDecision],
    scenarios: Sequence[Scenario] = SCENARIOS,
    *,
    family_size: int = N_SCENARIOS,
) -> Dict[str, ScenarioVerdict]:
    """Intersection-union scenario p, Holm over the scenarios, and the verdicts.

    ``decisions`` must hold a decision for every primary component of
    ``scenarios`` and no other primary component; ``contradictions`` (from
    :func:`contradiction_decisions`) must cover the same set. Secondary
    decisions are ignored. ``scenarios`` must number ``family_size`` (6).
    """
    if len(scenarios) != family_size:
        raise ValueError(f"the scenario family has {len(scenarios)} scenarios; expected {family_size}")
    decided = _decision_map(decisions)
    expected = {c.id for s in scenarios for c in s.primary_components}
    given = {cid for cid, d in decided.items() if d.primary}
    if given != expected:
        raise ValueError(
            "primary decisions do not match the scenarios' primary components: "
            f"missing {sorted(expected - given)}, unexpected {sorted(given - expected)}"
        )
    if set(contradictions) != expected:
        raise ValueError(
            "contradiction decisions do not match the primary components: "
            f"missing {sorted(expected - set(contradictions))}, "
            f"unexpected {sorted(set(contradictions) - expected)}"
        )

    scenario_p = {s.id: max(decided[c.id].support_p for c in s.primary_components) for s in scenarios}
    adjusted = holm(scenario_p)
    out: Dict[str, ScenarioVerdict] = {}
    for s in scenarios:
        primary = [decided[c.id] for c in s.primary_components]
        contradicting = [d.component for d in primary if contradictions[d.component].contradicts]
        supported = adjusted[s.id] <= ALPHA
        contradicted = bool(contradicting)
        if supported and contradicted:
            raise VerdictError(
                f"scenario {s.id} is both supported and contradicted ({', '.join(contradicting)})"
            )
        if supported and not all(d.passes for d in primary):  # pragma: no cover - IUT
            raise VerdictError(f"scenario {s.id} is supported with a failing primary component")
        verdict = SUPPORTED if supported else CONTRADICTED if contradicted else INCONCLUSIVE
        out[s.id] = ScenarioVerdict(
            scenario_id=s.id,
            name=s.name,
            scenario_p=float(scenario_p[s.id]),
            scenario_p_holm=float(adjusted[s.id]),
            supported=bool(supported),
            contradicted=contradicted,
            verdict=verdict,
            n_primary=len(primary),
            n_passing=sum(d.passes for d in primary),
            n_contradicting=len(contradicting),
            n_insufficient=sum(d.insufficient for d in primary),
            contradicting_components=",".join(contradicting),
        )
    return out


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
@dataclass
class VerdictResult:
    """Everything :func:`evaluate` decides, plus the two output tables."""

    decisions: Dict[str, ComponentDecision]
    contradictions: Dict[str, ContradictionDecision]
    verdicts: Dict[str, ScenarioVerdict]
    component_table: pd.DataFrame
    scenario_table: pd.DataFrame


def evaluate(
    results: ResultsLike,
    scenarios: Sequence[Scenario] = SCENARIOS,
    *,
    n_primary: int = N_PRIMARY_COMPONENTS,
    n_scenarios: int = N_SCENARIOS,
) -> VerdictResult:
    """Decide every component, both Holm families and every scenario verdict.

    ``results`` is a list of ``ContrastResult`` (their ``passes`` is set in
    place) or a ``results_table`` DataFrame; each component of ``scenarios``
    may appear at most once, and results for components outside
    ``scenarios`` raise. ``n_primary`` and ``n_scenarios`` are the family
    sizes (21 and 6 for the pre-registration; smaller only for reduced
    simulation scenarios).
    """
    rows = _rows(results)
    lookup = {c.id: c for s in scenarios for c in s.components}
    decisions: Dict[str, ComponentDecision] = {}
    ordered: List[Tuple[ResultLike, ComponentDecision]] = []
    for row in rows:
        decision = decide_component(row, _component_for(row, lookup))
        if decision.component in decisions:
            raise ValueError(f"component {decision.component!r} appears twice in the results")
        decisions[decision.component] = decision
        ordered.append((row, decision))
    contradictions = contradiction_decisions(decisions, family_size=n_primary)
    verdicts = scenario_verdicts(decisions, contradictions, scenarios, family_size=n_scenarios)

    records = []
    for row, decision in ordered:
        if isinstance(row, ContrastResult):
            row.passes = decision.passes
            record = asdict(row)
        else:
            record = dict(row)
        c = contradictions.get(decision.component)
        record.update({
            "support_p": decision.support_p,
            "contradiction_p": decision.contradiction_p,
            "contradiction_p_holm": c.contradiction_p_holm if c else math.nan,
            "passes": decision.passes,
            "contradicts": c.contradicts if c else pd.NA,
            "exploratory": decision.exploratory,
            "insufficient": decision.insufficient,
        })
        records.append(record)
    base = list(RESULT_COLUMNS)
    extra = [col for col in COMPONENT_VERDICT_COLUMNS if col not in base]
    others = [col for col in (records[0] if records else {}) if col not in base and col not in extra]
    component_table = pd.DataFrame(records, columns=base + extra + others)
    component_table["contradicts"] = component_table["contradicts"].astype("boolean")
    for col in ("passes", "exploratory", "insufficient"):
        component_table[col] = component_table[col].astype(bool)
    return VerdictResult(decisions, contradictions, verdicts, component_table,
                         scenario_verdict_table(verdicts))


def component_verdict_table(results: ResultsLike, scenarios: Sequence[Scenario] = SCENARIOS,
                            **family_sizes: int) -> pd.DataFrame:
    """The ``results_table`` rows plus :data:`COMPONENT_VERDICT_COLUMNS`.

    ``contradiction_p_holm`` is NaN and ``contradicts`` is NA for secondary
    (exploratory) components, which are outside both families.
    """
    return evaluate(results, scenarios, **family_sizes).component_table


def scenario_verdict_table(verdicts: Mapping[str, ScenarioVerdict]) -> pd.DataFrame:
    """One row per scenario with :data:`SCENARIO_VERDICT_COLUMNS`, in scenario order."""
    return pd.DataFrame([asdict(v) for v in verdicts.values()], columns=list(SCENARIO_VERDICT_COLUMNS))


def apply_verdicts(results: ResultsLike, scenarios: Sequence[Scenario] = SCENARIOS,
                   **family_sizes: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``(component_table, scenario_table)`` for a set of contrast results.

    Sets ``ContrastResult.passes`` when given ``ContrastResult`` objects.
    """
    out = evaluate(results, scenarios, **family_sizes)
    return out.component_table, out.scenario_table


# --------------------------------------------------------------------------
# Access-mechanism diagnostic
# --------------------------------------------------------------------------
# The diagnostic is separate from the verdicts: its
# contrasts are built by mechanism_components, are not scenario components,
# and never enter decide_component / evaluate or either Holm family.
#
# Trigger (10.1). A tier is triggered when a contrast of any_touch or
# touches_per_100_poss, that tier vs the reference tier and without the
# teammate_usage control, has status "ok" and p_two_sided <= ALPHA. "Shows a
# change" is non-directional, so the two-sided p is used: taking the smaller
# one-sided p at 0.05 would be a two-sided test at 0.10. The rank-based
# p_two_sided is (1 + 2 min(#T* <= T, #T* >= T)) / (1 + B), never below the
# smaller one-sided p, so a triggered access contrast has a one-sided p <= ALPHA
# in some direction.
#
# Columns (10.2, the approved "unchanged = not significant" rule). access,
# off_ball_pressure and passes_per_open_second are read from a ContrastResult:
# decrease when p_decrease <= ALPHA, increase when p_increase <= ALPHA,
# no_change when p_two_sided > ALPHA, else unresolved (rank-based p-values can
# give p_two_sided <= ALPHA with neither one-sided p <= ALPHA only for injected
# values; both one-sided p <= ALPHA is also unresolved). The directional tests
# are checked first, so p_decrease = 0.03 with p_two_sided = 0.06 reads
# decrease. A contrast whose status is not "ok" is unresolved.
#
# access_after_lineup (10.3): shrinks_half when |estimate with teammate_usage|
# <= 0.5 |estimate without| (bias-corrected estimates, so exactly half
# shrinks), stays otherwise, unresolved when either contrast is not "ok".
#
# Attribution (10.4, 10.5): a mechanism is attributed when all four readings
# equal its signature; otherwise "mixed_or_unresolved". An unresolved reading
# matches no signature. The pre-registered signatures are distinct (checked at
# import in scenarios.spec) and each column has one reading, so at most one can
# match; signatures for which two match raise VerdictError instead of picking.
from .contrasts import DEFAULT_SEED, run_component  # noqa: E402
from .spec import (  # noqa: E402
    LINEUP_CONTROL,
    LINEUP_RESPONSES,
    MECHANISM_ALPHA,
    MECHANISM_COLUMN_PVALUES,
    MECHANISM_COLUMNS,
    MECHANISM_TRIGGER_MEASURES,
    MECHANISM_TRIGGER_TIERS,
    MECHANISM_UNCHANGED_RULE,
    MECHANISMS,
    SIGNATURE_DIRECTIONS,
    MechanismSignature,
)

if MECHANISM_UNCHANGED_RULE != "not_significant" or MECHANISM_ALPHA != ALPHA:  # pragma: no cover
    raise ImportError(
        f"scenarios.verdict implements the 'not_significant' rule at {ALPHA}; the spec has "
        f"{MECHANISM_UNCHANGED_RULE!r} at {MECHANISM_ALPHA}"
    )
if dict(MECHANISM_COLUMN_PVALUES) != {INCREASE: "p_increase", DECREASE: "p_decrease",
                                      NO_CHANGE: "p_two_sided"}:  # pragma: no cover
    raise ImportError(f"scenarios.spec.MECHANISM_COLUMN_PVALUES changed: {dict(MECHANISM_COLUMN_PVALUES)}")

STAYS, SHRINKS_HALF = LINEUP_RESPONSES
if LINEUP_RESPONSES != ("stays", "shrinks_half"):  # pragma: no cover
    raise ImportError(f"scenarios.spec.LINEUP_RESPONSES changed order: {LINEUP_RESPONSES}")
UNRESOLVED = "unresolved"
MIXED_OR_UNRESOLVED = "mixed_or_unresolved"
NOT_TRIGGERED = "not_triggered"
SHRINK_FRACTION = 0.5
REFERENCE = "reference"

# The four diagnostic columns, in signature order.
ACCESS, OFF_BALL_PRESSURE, PASSES_PER_OPEN_SECOND, ACCESS_AFTER_LINEUP = MECHANISM_COLUMNS
if MECHANISM_COLUMNS != ("access", "off_ball_pressure", "passes_per_open_second",
                         "access_after_lineup"):  # pragma: no cover
    raise ImportError(f"scenarios.spec.MECHANISM_COLUMNS changed: {MECHANISM_COLUMNS}")
DIRECTION_COLUMNS: Tuple[str, ...] = (ACCESS, OFF_BALL_PRESSURE, PASSES_PER_OPEN_SECOND)
COLUMN_READINGS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    **{c: SIGNATURE_DIRECTIONS + (UNRESOLVED,) for c in DIRECTION_COLUMNS},
    ACCESS_AFTER_LINEUP: LINEUP_RESPONSES + (UNRESOLVED,),
})

# Pseudo-scenario ids of the diagnostic contrasts. The lineup-control access
# contrast gets its own id so it never collides with the plain access contrast.
MECHANISM_SCENARIO = "mechanism"
MECHANISM_LINEUP_SCENARIO = "mechanism_lineup"
TRIGGER_TOUCHES = "touches_per_100_poss"
MECHANISM_CONTRAST_KEYS: Tuple[str, ...] = MECHANISM_COLUMNS + (TRIGGER_TOUCHES,)

_DIRECTION_FIELDS = ("component", "status", "estimate", "p_increase", "p_decrease",
                     "p_two_sided", "reading")
_LINEUP_FIELDS = ("component", "status", "estimate", "estimate_without_control", "ratio", "reading")
MECHANISM_TABLE_COLUMNS: Tuple[str, ...] = (
    ("tier", "triggered", "trigger_components")
    + tuple(f"{c}_{f}" for c in DIRECTION_COLUMNS for f in _DIRECTION_FIELDS)
    + tuple(f"{ACCESS_AFTER_LINEUP}_{f}" for f in _LINEUP_FIELDS)
    + ("mechanism",)
)


@dataclass(frozen=True)
class MechanismContrast:
    """One diagnostic contrast: a constructed (non-scenario) component and its extra controls."""

    key: str
    component: Component
    extra_controls: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MechanismColumn:
    """One diagnostic column's numbers and reading.

    For the three direction columns ``estimate`` and the p-values are those
    of the column's contrast. For ``access_after_lineup`` ``estimate`` is the
    access contrast with the ``teammate_usage`` control,
    ``estimate_without_control`` the one without, ``ratio`` |with| / |without|,
    and the p-values are those of the controlled contrast.
    """

    column: str
    component: str
    status: str
    estimate: float
    p_increase: float
    p_decrease: float
    p_two_sided: float
    reading: str
    estimate_without_control: float = math.nan
    ratio: float = math.nan


@dataclass(frozen=True)
class MechanismDiagnosis:
    """The diagnostic for one tier: trigger, the four columns and the attribution.

    ``mechanism`` is a mechanism name, ``"mixed_or_unresolved"``, or
    ``"not_triggered"`` when the tier did not trigger (its columns are still
    filled from whatever contrasts were given, for display).
    """

    tier: str
    triggered: bool
    trigger_components: Tuple[str, ...]
    columns: Mapping[str, MechanismColumn]
    mechanism: str


def _check_tier(tier: str) -> None:
    if tier not in MECHANISM_TRIGGER_TIERS:
        raise ValueError(f"unknown diagnostic tier {tier!r}; expected one of {MECHANISM_TRIGGER_TIERS}")


def mechanism_components(tier: str) -> Dict[str, MechanismContrast]:
    """The diagnostic contrasts of ``tier`` vs the reference tier, keyed by :data:`MECHANISM_CONTRAST_KEYS`.

    ``access`` = ``any_touch``, ``off_ball_pressure`` = ``denial_share``,
    ``passes_per_open_second``, ``access_after_lineup`` = ``any_touch`` with
    ``extra_controls=("teammate_usage",)``, and ``touches_per_100_poss`` (a
    trigger measure only). They are ordinary :class:`Component` objects with
    pseudo-scenario ``"mechanism"`` (``"mechanism_lineup"`` for the
    lineup-controlled contrast, so its id differs) and ``primary=False``;
    they are not registered in ``SCENARIOS`` and belong to neither Holm
    family. The diagnostic has no predicted direction: ``direction`` is the
    placeholder ``"no_change"`` that ``Component`` requires, and
    :func:`run_mechanism_contrasts` blanks it on the results.
    """
    _check_tier(tier)

    def make(key: str, scenario: str, role: str, measure: str, extra: Tuple[str, ...] = ()):
        component = Component(scenario, role, False, measure, tier, REFERENCE, NO_CHANGE)
        return MechanismContrast(key, component, extra)

    contrasts = (
        make(ACCESS, MECHANISM_SCENARIO, "offense", "any_touch"),
        make(OFF_BALL_PRESSURE, MECHANISM_SCENARIO, "defense", "denial_share"),
        make(PASSES_PER_OPEN_SECOND, MECHANISM_SCENARIO, "offense", "passes_per_open_second"),
        make(ACCESS_AFTER_LINEUP, MECHANISM_LINEUP_SCENARIO, "offense", "any_touch", (LINEUP_CONTROL,)),
        make(TRIGGER_TOUCHES, MECHANISM_SCENARIO, "offense", "touches_per_100_poss"),
    )
    return {c.key: c for c in contrasts}


def run_mechanism_contrasts(
    inputs: Any,
    tier: str,
    n_permutations: int = 1000,
    seed: int = DEFAULT_SEED,
    progress: Optional[Any] = None,
    *,
    keys: Sequence[str] = MECHANISM_CONTRAST_KEYS,
) -> Tuple[List[ContrastResult], Dict[str, np.ndarray]]:
    """Run the diagnostic contrasts of ``tier`` with ``scenarios.contrasts.run_component``.

    ``inputs`` is a ``ComponentInputs`` (real or simulated). Every contrast
    uses the same ``seed``, so its draws line up with the scenario
    components'. ``keys`` selects a subset of :data:`MECHANISM_CONTRAST_KEYS`.
    ``progress(component_id, done, total)`` is optional. Returns the results
    (``direction`` blanked) and the draws per component id.
    """
    contrasts = mechanism_components(tier)
    unknown = [k for k in keys if k not in contrasts]
    if unknown:
        raise ValueError(f"unknown diagnostic contrasts {unknown}; expected {MECHANISM_CONTRAST_KEYS}")
    results: List[ContrastResult] = []
    draws: Dict[str, np.ndarray] = {}
    for key in keys:
        c = contrasts[key]
        cid = c.component.id
        hook = (lambda done, total, _id=cid: progress(_id, done, total)) if progress else None
        result, d = run_component(c.component, inputs, None, None, n_permutations, seed, hook,
                                  extra_controls=c.extra_controls)
        result.direction = ""
        results.append(result)
        draws[cid] = d
    return results, draws


def _status(result: ResultLike) -> str:
    status = _field(result, "status")
    return "" if _missing(status) else str(status)


def _float(result: ResultLike, name: str) -> float:
    value = _field(result, name)
    return math.nan if _missing(value) else float(value)


def _ok_pvalue(result: ResultLike, name: str) -> float:
    p = _float(result, name)
    if not (0.0 <= p <= 1.0):
        raise ValueError(
            f"{_field(result, 'component')}: status 'ok' but {name} = {p!r} is not a p-value in [0, 1]"
        )
    return p


def classify_direction(result: ResultLike) -> str:
    """Reading of a direction column: increase, decrease, no_change or unresolved."""
    if _status(result) != OK:
        return UNRESOLVED
    p_inc = _ok_pvalue(result, MECHANISM_COLUMN_PVALUES[INCREASE])
    p_dec = _ok_pvalue(result, MECHANISM_COLUMN_PVALUES[DECREASE])
    p_two = _ok_pvalue(result, MECHANISM_COLUMN_PVALUES[NO_CHANGE])
    up, down = p_inc <= ALPHA, p_dec <= ALPHA
    if up and down:
        return UNRESOLVED
    if down:
        return DECREASE
    if up:
        return INCREASE
    if p_two > ALPHA:
        return NO_CHANGE
    return UNRESOLVED


def _ok_estimate(result: ResultLike) -> float:
    value = _float(result, "estimate")
    if not math.isfinite(value):
        raise ValueError(f"{_field(result, 'component')}: status 'ok' but estimate = {value!r}")
    return value


def classify_lineup(without_control: ResultLike, with_control: ResultLike) -> str:
    """Reading of access after lineup control: shrinks_half, stays or unresolved.

    shrinks_half when |estimate with control| <= 0.5 |estimate without|
   ; unresolved when either contrast is not "ok".
    """
    if _status(without_control) != OK or _status(with_control) != OK:
        return UNRESOLVED
    without, with_ = _ok_estimate(without_control), _ok_estimate(with_control)
    return SHRINKS_HALF if abs(with_) <= SHRINK_FRACTION * abs(without) else STAYS


def _direction_column(column: str, result: Optional[ResultLike]) -> MechanismColumn:
    if result is None:
        return MechanismColumn(column, "", "", math.nan, math.nan, math.nan, math.nan, "")
    return MechanismColumn(
        column=column,
        component=str(_field(result, "component", "")),
        status=_status(result),
        estimate=_float(result, "estimate"),
        p_increase=_float(result, "p_increase"),
        p_decrease=_float(result, "p_decrease"),
        p_two_sided=_float(result, "p_two_sided"),
        reading=classify_direction(result),
    )


def _lineup_column(access: Optional[ResultLike], controlled: Optional[ResultLike]) -> MechanismColumn:
    if controlled is None or access is None:
        base = _direction_column(ACCESS_AFTER_LINEUP, controlled)
        return MechanismColumn(**{**asdict(base), "reading": "",
                                  "estimate_without_control": math.nan if access is None
                                  else _float(access, "estimate")})
    without, with_ = _float(access, "estimate"), _float(controlled, "estimate")
    ratio = abs(with_) / abs(without) if math.isfinite(without) and without != 0 else math.nan
    return MechanismColumn(
        column=ACCESS_AFTER_LINEUP,
        component=str(_field(controlled, "component", "")),
        status=_status(controlled),
        estimate=with_,
        p_increase=_float(controlled, "p_increase"),
        p_decrease=_float(controlled, "p_decrease"),
        p_two_sided=_float(controlled, "p_two_sided"),
        reading=classify_lineup(access, controlled),
        estimate_without_control=without,
        ratio=ratio,
    )


def mechanism_columns(
    access: ResultLike,
    off_ball_pressure: ResultLike,
    passes_per_open_second: ResultLike,
    access_with_control: ResultLike,
) -> Dict[str, MechanismColumn]:
    """The four diagnostic columns from their contrast results, keyed by :data:`MECHANISM_COLUMNS`."""
    return {
        ACCESS: _direction_column(ACCESS, access),
        OFF_BALL_PRESSURE: _direction_column(OFF_BALL_PRESSURE, off_ball_pressure),
        PASSES_PER_OPEN_SECOND: _direction_column(PASSES_PER_OPEN_SECOND, passes_per_open_second),
        ACCESS_AFTER_LINEUP: _lineup_column(access, access_with_control),
    }


def _reading(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, MechanismColumn):
        return value.reading
    if isinstance(value, Mapping):
        return str(value["reading"])
    raise TypeError(f"a column must be a reading, a MechanismColumn or a mapping, got {value!r}")


def attribute_mechanism(
    columns: Mapping[str, Any],
    signatures: Sequence[MechanismSignature] = MECHANISMS,
) -> str:
    """The mechanism whose signature all four columns match, else ``"mixed_or_unresolved"``.

    ``columns`` maps each of :data:`MECHANISM_COLUMNS` to its reading, given
    as a string, a :class:`MechanismColumn` or a mapping with a ``"reading"``
    key. Direction columns read increase / decrease / no_change / unresolved
    and ``access_after_lineup`` reads stays / shrinks_half / unresolved; any
    other value, or a missing column, raises. An unresolved column matches no
    signature. Two matching signatures raise
    :class:`VerdictError` (impossible for the distinct pre-registered ones).
    """
    readings: Dict[str, str] = {}
    for column in MECHANISM_COLUMNS:
        if column not in columns:
            raise KeyError(f"mechanism column {column!r} is missing")
        reading = _reading(columns[column])
        if reading not in COLUMN_READINGS[column]:
            raise ValueError(
                f"column {column!r} reading {reading!r} is not one of {COLUMN_READINGS[column]}"
            )
        readings[column] = reading
    matches = [s.mechanism for s in signatures
               if all(getattr(s, column) == readings[column] for column in MECHANISM_COLUMNS)]
    if len(matches) > 1:
        raise VerdictError(f"columns {readings} match more than one signature: {matches}")
    return matches[0] if matches else MIXED_OR_UNRESOLVED


def _descriptors(result: ResultLike) -> Tuple[str, str, str, str, str]:
    """(scenario, measure, comparison, baseline, controls), parsed from the id when not given."""
    cid = str(_field(result, "component", ""))
    parsed = ("", "", "", "")
    head, sep, groups = cid.rpartition(".")
    scenario, _, measure = head.partition(".")
    comparison, vs, baseline = groups.partition("_vs_")
    if sep and vs:
        parsed = (scenario, measure, comparison, baseline)
    out = []
    for name, fallback in zip(("scenario", "measure", "comparison", "baseline"), parsed):
        value = _field(result, name)
        out.append(fallback if _missing(value) or str(value) == "" else str(value))
    controls = _field(result, "controls")
    out.append("" if _missing(controls) else str(controls))
    return tuple(out)  # type: ignore[return-value]


def trigger_components(results: ResultsLike, tier: str) -> Tuple[str, ...]:
    """Ids of the results that trigger the diagnostic for ``tier``.

    A result triggers when its measure is in ``MECHANISM_TRIGGER_MEASURES``,
    it compares ``tier`` with the reference tier without the
    ``teammate_usage`` control, its status is "ok" and its ``p_two_sided``
    is at most ALPHA. Scenario rows (for example Scenario D's any_touch) and
    diagnostic rows both count.
    """
    _check_tier(tier)
    out = []
    for row in _rows(results):
        scenario, measure, comparison, baseline, controls = _descriptors(row)
        if (measure not in MECHANISM_TRIGGER_MEASURES or comparison != tier or baseline != REFERENCE
                or scenario == MECHANISM_LINEUP_SCENARIO or LINEUP_CONTROL in controls.split(",")):
            continue
        if _status(row) == OK and _ok_pvalue(row, MECHANISM_COLUMN_PVALUES[NO_CHANGE]) <= ALPHA:
            out.append(str(_field(row, "component", "")))
    return tuple(dict.fromkeys(out))


def mechanism_trigger(results: ResultsLike, tier: str) -> bool:
    """True when :func:`trigger_components` finds a triggering result for ``tier``."""
    return bool(trigger_components(results, tier))


def diagnose_mechanism(results: ResultsLike, tier: str) -> MechanismDiagnosis:
    """Trigger, columns and attribution of ``tier`` from contrast results.

    ``results`` (``ContrastResult`` objects or ``results_table`` rows) must
    hold the :func:`mechanism_components` contrasts of the tier under their
    component ids; it may also hold scenario results, which can trigger. A
    triggered tier with a missing column contrast raises. An untriggered
    tier reports ``"not_triggered"``.
    """
    rows = _rows(results)
    by_id: Dict[str, ResultLike] = {}
    wanted = {c.component.id: key for key, c in mechanism_components(tier).items()}
    for row in rows:
        cid = str(_field(row, "component", ""))
        if cid in wanted:
            if cid in by_id:
                raise ValueError(f"diagnostic contrast {cid!r} appears twice")
            by_id[cid] = row
    found = {wanted[cid]: row for cid, row in by_id.items()}
    triggers = trigger_components(rows, tier)
    triggered = bool(triggers)
    missing = [k for k in MECHANISM_COLUMNS if k not in found]
    if triggered and missing:
        raise ValueError(f"tier {tier!r} is triggered but diagnostic contrasts {missing} are missing")
    columns = {
        ACCESS: _direction_column(ACCESS, found.get(ACCESS)),
        OFF_BALL_PRESSURE: _direction_column(OFF_BALL_PRESSURE, found.get(OFF_BALL_PRESSURE)),
        PASSES_PER_OPEN_SECOND: _direction_column(PASSES_PER_OPEN_SECOND,
                                                  found.get(PASSES_PER_OPEN_SECOND)),
        ACCESS_AFTER_LINEUP: _lineup_column(found.get(ACCESS), found.get(ACCESS_AFTER_LINEUP)),
    }
    mechanism = attribute_mechanism(columns) if triggered else NOT_TRIGGERED
    return MechanismDiagnosis(tier, triggered, triggers, MappingProxyType(columns), mechanism)


def mechanism_diagnostic_table(results: ResultsLike,
                               tiers: Sequence[str] = MECHANISM_TRIGGER_TIERS) -> pd.DataFrame:
    """One row per tier with :data:`MECHANISM_TABLE_COLUMNS` (``mechanism_diagnostic.csv``).

    ``trigger_components`` is comma-joined. Each column's estimate, p-values
    and reading come from :func:`diagnose_mechanism`; ``mechanism`` is the
    attribution, ``"mixed_or_unresolved"`` or ``"not_triggered"``.
    """
    rows = _rows(results)
    records = []
    for tier in tiers:
        diagnosis = diagnose_mechanism(rows, tier)
        record: Dict[str, Any] = {
            "tier": tier,
            "triggered": diagnosis.triggered,
            "trigger_components": ",".join(diagnosis.trigger_components),
        }
        for column in DIRECTION_COLUMNS:
            values = asdict(diagnosis.columns[column])
            record.update({f"{column}_{f}": values[f] for f in _DIRECTION_FIELDS})
        values = asdict(diagnosis.columns[ACCESS_AFTER_LINEUP])
        record.update({f"{ACCESS_AFTER_LINEUP}_{f}": values[f] for f in _LINEUP_FIELDS})
        record["mechanism"] = diagnosis.mechanism
        records.append(record)
    table = pd.DataFrame(records, columns=list(MECHANISM_TABLE_COLUMNS))
    table["triggered"] = table["triggered"].astype(bool)
    return table

"""Scenario and access-mechanism simulator on the real slot and lineup structure.

The recovery checks, the global-null checks and the demo
need datasets in which the truth is known. This module builds them on the
structure of the 10 published games: the same player-games, shot slots,
panel rows, ``(group, k)`` lookups, controls, factors, usability flags,
chance spans, ``open_seconds`` and ``teammate_usage``. Only outcomes (and,
for the lineup mechanism, ``teammate_usage``) are redrawn.

Entry points
------------
:func:`real_structure`
    Reads the scenario stage panel CSVs (or takes frames) once and extracts the
    structure plus the baseline rates the generator is calibrated to.
:func:`simulate_null`
    A dataset with nothing planted (the global null).
:func:`plant_scenario`
    The null dataset with every directional primary component of one
    scenario planted.
:func:`plant_mechanism`
    The null dataset with one access mechanism planted for the moderate and
    far tiers.

Each returns a :class:`SimulatedInputs`, a
:class:`scenarios.contrasts.ComponentInputs` subclass that ``run_component``
and ``run_components`` accept directly. Its ``shots`` is a fresh
``ShotTable`` built from the simulated shots and its ``planted`` attribute
(:class:`Planting`) records what was planted. Everything is driven by the
``rng`` argument (a ``numpy.random.Generator`` or a seed), so the same seed
gives the same dataset.

The null dataset
----------------
Shots. Within each player-game the real shots are first put in a random
order (the shot attributes ``p_primary``, ``distance``, ``shotClock``,
``zone_ability_fg_pct``, ``chance_usable`` and the missing-value pattern of
every shot outcome move together; the slot attributes of
``scenarios.contrasts.SHOT_SLOT_COLUMNS``, ``shotId`` and the frames stay).
This makes the simulated shot sequence exchangeable within the player-game,
which is exactly the permutation null, even if the real ``p_primary`` trends
over a game. Each make is then drawn as ``Bernoulli(p_primary)``
independently of order (``player_prior_fg_pct`` when ``p_primary`` is
missing; such shots keep their slot and add nothing to ``z``, as in
``scenarios.anomaly``). The true anomaly process is therefore null: the
residuals ``y - p`` have mean zero whatever happened before.
``Y_raw``, ``residual_primary`` and ``current_residual`` (``Y_raw -
p_primary``) follow from the draws.

Outcomes. Every other outcome is drawn from its registry family with no tier
dependence, on the rows where the real outcome is present (so the fitted row
counts match the real data):

* gaussian: ``mean + sd * (0.5 u_player + sqrt(0.75) e)``, with the real mean
  and SD of the outcome, a per-player effect ``u ~ N(0, 1)`` and noise
  ``e ~ N(0, 1)``, so the outcome SD is about the real SD;
* binomial: ``Bernoulli(expit(logit(rate) + 0.4 u_player))`` with the real
  rate;
* poisson: ``Poisson(rate * exp(0.4 u_player))`` with the real rate.

Each outcome gets its own player effects. Player effects are absorbed by
the models, so they only add realism. Outcomes are drawn independently of
each other, apart from the links below.

Access, kept mutually consistent on the opportunity, player-possession and
person-second panels:

* The baseline first-touch hazard per second ``h(b)`` is the real share of
  first touches in ``time_bin`` level ``b`` (levels capped at 24). A row's
  chance spans bins ``0 .. floor((chance_endFrame - reference_frame) / 25)``
  (one bin when the chance does not end after it starts), exactly the bins
  of ``scenarios.opportunity.build_person_second_panel``.
* ``P0 = 1 - prod(1 - h(b))`` over those bins is the row's baseline touch
  probability, and ``any_touch ~ Bernoulli(expit(logit(P0) + 0.4 u_player +
  a))``, where ``a`` is the planted access shift on the log-odds scale (0
  under the null). A planted ``any_touch`` effect is therefore exactly
  ``effect_size`` on the model scale.
* A touched row's first-touch bin is drawn from the baseline conditional
  distribution ``h(b) prod_{j<b}(1 - h(j)) / P0``, and ``first_touch_frame``
  is the start frame of that bin. ``touch_count = 1 + Poisson(lambda0
  exp(0.4 u_player + a))`` on touched rows and 0 otherwise, so ``any_touch``
  is ``touch_count > 0``.
* ``passes_received ~ Binomial(touch_count, q0)``, ``q0`` the real share of
  touches that began with a received pass, so it falls with touches.
* The person-second panel is rebuilt from the simulated ``any_touch`` and
  ``first_touch_frame`` with ``build_person_second_panel`` itself, so its
  bins stop at the first touch and touchless chances are censored at the
  chance end. Its row count therefore differs from the real panel's.
* ``touches_per_100_poss`` on the player-possession panel is the sum of the
  player's simulated ``touch_count`` over the chances of the possession, and
  the possession's ``teammate_usage`` is that of the player's first chance.
* ``passes_per_open_second`` (the count of passes received while open) is
  ``Poisson(open_seconds * r0 * exp(0.4 u_player + c))`` with the real
  ``open_seconds`` as exposure, ``r0`` the real passes per open second and
  ``c`` the planted teammate-choice shift (0 otherwise). Rows with
  ``open_seconds = 0`` get 0 and are excluded by the engine as in the real
  data. This count is drawn independently of ``passes_received`` so that
  the mechanism columns can be planted separately; the simulator does not
  enforce ``passes_while_open <= passes_received``.

The touch panel keeps its real rows (one per real touch); its outcomes are
not linked to the simulated touch counts.

Planting
--------
Group membership depends on the tiers, which depend on the simulated makes.
A row is planted according to the anomaly computed from the simulated shot
sequence at its ``(group, k)``, the same lookup ``run_component`` uses for the
observed order. Outcomes of fixed-slot panels do not move under
permutation, and a shot outcome moves with its shot while the permuted tiers
are recomputed, so the observed tiers carry the planted effect and permuted
tiers do not.

``p_primary`` is both an outcome (Scenarios A, B, C, E) and the anomaly's
expected probability. It is planted shot by shot in slot order: the tier at
slot ``t`` is computed from the already simulated shots ``< t``, the shot's
``p_primary`` is shifted when the shot is in the comparison group (clipped to
``[0.01, 0.99]``), and its make is drawn from the shifted value. The planted
values feed the anomaly of later shots exactly as real data would, and the
residuals stay mean zero. The final tiers are recomputed with
``scenarios.anomaly.flat_anomaly`` and checked against the ones used.

Shifts are on the model scale: ``effect_size`` outcome SDs (real SD) for
gaussian measures and ``effect_size`` on the log-odds / log-rate scale for
binomial / poisson ones. Only comparison-group rows are shifted; baseline
rows are untouched. ``no_change``, ``not_lower`` and ``not_higher``
components plant nothing. After planting, :func:`plant_scenario` computes
for every primary component of the scenario the planted shift of its
comparison group minus its baseline group and raises
:class:`SimulationError` when that sign contradicts the component's
prediction (for example a shift on one component's comparison rows landing
in another component's baseline on the same measure).

Recovery at the real structure (ad-hoc runs, B = 100)
---------------------------------------------------------------
The bias-corrected estimate is attenuated relative to the planted shift,
because a player-game that is hot in any shot order keeps much of its tier
under permutation (planted any_touch -1.5 gives d of about -0.5 to -1.1).
At ``effect_size = 2`` the directional primary components of Scenarios C,
D and E were recovered in 5 of 5 datasets. Far-tier components (Scenarios
B and F) were recovered in only 20-80% of datasets even at 3, and were
sometimes ``contrast_not_identified``: players who reach the far tier
rarely also have reference-tier rows in the same game, and the absorbed
player effect is almost a player-game effect. At the moderate tier every
planted mechanism column moved in its direction at ``effect_size = 1.5``
(denial up, any_touch down, passes per open second down; the
fewer_opportunities access contrast kept 8-41% of its size after the
``teammate_usage`` control). Unplanted columns did not pass equivalence:
null SDs were about 0.09-0.19 outcome SD for denial_share (margin 0.10) and
0.22-0.39 log-rate for passes_per_open_second (margin 0.223).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from permutation.permutation import ShotTable

from .anomaly import (
    ANOMALY_COLUMNS,
    ANOMALY_DEFINITIONS,
    _tier_labels,
    anomaly_at,
    flat_anomaly,
)
from .contrasts import (
    SHOT_PANEL,
    SHOT_SLOT_COLUMNS,
    ComponentInputs,
    _as_float,
    _panel_read_columns,
)
from .coverage import OUTPUT_DIR
from .opportunity import (
    FRAMES_PER_SECOND,
    OPPORTUNITY_KEYS,
    PERSON_SECOND_PARENT_COLUMNS,
    TIME_BIN_CAP,
    build_person_second_panel,
)
from .registry_check import PANEL_FILES
from .spec import (
    LINEUP_CONTROL,
    MEASURE_REGISTRY,
    MECHANISM_NAMES,
    MECHANISM_TRIGGER_TIERS,
    MECHANISMS,
    OPEN_SECONDS,
    PANELS,
    SCENARIOS,
    GROUP_PREDICATES,
    Component,
    MechanismSignature,
)

RngLike = Union[np.random.Generator, int, None]

ANOMALY = "q"                          # planting uses the primary anomaly z_q
P_COLUMN = ANOMALY_DEFINITIONS[ANOMALY]  # "p_primary"
P_BOUNDS = (0.01, 0.99)                # planted p_primary stays a probability
GAUSSIAN_PLAYER_SHARE = 0.5            # player-effect SD in outcome-SD units
LOG_SCALE_PLAYER_SD = 0.4              # player-effect SD on the log-odds / log-rate scale
USAGE_SHIFT_SD = 2.0                   # fewer_opportunities: usage shift of tier rows, in usage SDs
DIRECTION_SIGNS: Mapping[str, float] = {"increase": 1.0, "decrease": -1.0}

# Opportunity outcomes produced by the access model rather than drawn alone.
ACCESS_MEASURES = ("any_touch", "touch_count", "passes_received")
# Measures a plan may shift directly. Every shot and touch measure except the
# derived current_residual; on the opportunity panel any_touch (the access
# shift, which the other access measures follow), denial_share and
# passes_per_open_second.
PLANTABLE_MEASURES: Tuple[str, ...] = tuple(
    m.name for m in MEASURE_REGISTRY.values()
    if (m.panel in ("shot", "touch") and m.name != "current_residual")
    or m.name in ("any_touch", "denial_share", "passes_per_open_second")
)
# Shot columns that stay at their slot when the real shots are re-ordered.
SHOT_FIXED_COLUMNS = tuple(SHOT_SLOT_COLUMNS) + (
    "shotId", "startFrame", "reference_frame", "canonical_player_id", "group", "k",
)
# Shot columns redrawn from the simulated makes.
SHOT_DERIVED_COLUMNS = ("Y_raw", "residual_primary", "current_residual")
# Extra columns the simulator reads beside the model columns.
EXTRA_COLUMNS: Mapping[str, Tuple[str, ...]] = {
    "shot": (),
    "touch": (),
    "opportunity": tuple(dict.fromkeys(
        (*OPPORTUNITY_KEYS, *PERSON_SECOND_PARENT_COLUMNS, "possessionId", "follow_up_same_possession")
    )),
    "player_possession": ("possessionId", "playerId", "first_chanceId", "touch_count"),
    "person_second": (),
}
# Panels the simulator builds; the person-second panel is rebuilt from the opportunity panel.
SOURCE_PANELS = ("shot", "touch", "opportunity", "player_possession")


class SimulationError(RuntimeError):
    """A simulated dataset would contradict its own plan."""


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PlantedShift:
    """One planted shift: rows of ``group`` on ``panel`` moved by ``shift`` for ``measure``.

    ``shift`` is on the model scale (outcome SDs for gaussian, log-odds /
    log-rate otherwise; for ``teammate_usage`` in usage SDs). ``n_rows`` is
    the number of rows shifted in the observed (simulated) order. ``source``
    is the component id or ``"mechanism:<name>"``.
    """

    measure: str
    panel: str
    group: str
    shift: float
    n_rows: int
    source: str


@dataclass(frozen=True)
class Planting:
    """What a simulated dataset carries.

    ``kind`` is ``"null"``, ``"scenario"`` or ``"mechanism"`` and ``target``
    the scenario id or mechanism name. ``components`` lists the primary
    components whose direction was planted (directional ones only).
    ``implied`` maps every primary component id of the scenario to its
    planted comparison-minus-baseline shift on the model scale (0 for
    components that plant nothing). ``signature`` is the mechanism's
    pre-registered signature. ``details`` holds the generator settings.
    """

    kind: str
    target: Optional[str]
    effect_size: float
    shifts: Tuple[PlantedShift, ...] = ()
    components: Tuple[str, ...] = ()
    implied: Mapping[str, float] = field(default_factory=dict)
    signature: Optional[MechanismSignature] = None
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class SimulatedInputs(ComponentInputs):
    """``ComponentInputs`` of a simulated dataset, with the :class:`Planting` record."""

    planted: Optional[Planting] = None


@dataclass
class RealStructure:
    """The real slot and lineup structure plus the generator's calibration.

    ``frames`` hold the real panels (shot panel in ``ShotTable`` order) with
    their real outcomes, used only for calibration and missing-value masks.
    ``flat_index`` is ``offsets[group] + k`` per row of each panel (-1 when
    the player has no shot in the game), the lookup ``run_component`` uses.
    """

    frames: Dict[str, pd.DataFrame]
    shots: ShotTable
    flat_index: Dict[str, np.ndarray]
    player_codes: Dict[str, np.ndarray]
    calibration: Dict[str, Dict[str, float]]
    hazard: np.ndarray                 # baseline first-touch hazard per time_bin level
    last_bin: np.ndarray               # per opportunity row
    first_touch_rate: float            # extra touches per touched row (lambda0)
    pass_share: float                  # q0
    open_pass_rate: float              # r0, passes per open second
    usage_mean: float
    usage_sd: float
    opportunity_index: pd.Series       # (gameId, chanceId, playerId) -> opportunity row
    possession_rows: np.ndarray        # opportunity row -> player-possession row
    possession_first_row: np.ndarray   # player-possession row -> opportunity row of its first chance
    real_row_counts: Dict[str, int]

    @property
    def n_player_games(self) -> int:
        return len(self.shots.groups)


# --------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------
def _rng(rng: RngLike) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _read_panels(output_dir: Union[str, os.PathLike]) -> Dict[str, pd.DataFrame]:
    frames = {}
    for name in PANELS:
        path = os.path.join(os.fspath(output_dir), PANEL_FILES[name])
        if not os.path.exists(path):
            raise FileNotFoundError(f"Panel file {path} is missing; write the scenario stage panels first.")
        wanted = set(_panel_read_columns(name, ANOMALY)) | set(EXTRA_COLUMNS[name])
        if name == "person_second":
            wanted = {"time_bin", "first_touch_hazard"}
        frames[name] = pd.read_csv(path, usecols=lambda c, w=wanted: c in w, low_memory=False)
    return frames


def _key_index(frame: pd.DataFrame, columns: Sequence[str]) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([frame[c].astype(str).to_numpy() for c in columns], names=list(columns))


def _gaussian_calibration(values: np.ndarray) -> Dict[str, float]:
    values = values[np.isfinite(values)]
    sd = float(values.std()) if values.size > 1 else 1.0
    return {"mean": float(values.mean()) if values.size else 0.0, "sd": sd if sd > 0 else 1.0}


def _rate_calibration(values: np.ndarray, family: str) -> Dict[str, float]:
    values = values[np.isfinite(values)]
    rate = float(values.mean()) if values.size else 0.0
    if family == "binomial":
        rate = min(max(rate, 1e-3), 1 - 1e-3)
    else:
        rate = max(rate, 1e-3)
    return {"rate": rate}


def real_structure(
    output_dir: Union[str, os.PathLike] = OUTPUT_DIR,
    *,
    frames: Optional[Mapping[str, pd.DataFrame]] = None,
) -> RealStructure:
    """Extract the real slot and lineup structure and the baseline rates.

    ``frames`` defaults to the panel CSVs in ``output_dir``. Given frames
    must carry the model columns of ``scenarios.spec.PANEL_COLUMNS``, ``group``
    and ``k`` and the keys in :data:`EXTRA_COLUMNS` (the opportunity panel
    needs the columns of ``build_person_second_panel``; the player-possession
    panel ``possessionId``, ``playerId`` and ``first_chanceId``). A
    person-second frame, when present, is used only to calibrate the
    first-touch hazard; otherwise the hazard is taken from the person-second
    panel rebuilt from the opportunity panel.
    """
    frames = dict(_read_panels(output_dir) if frames is None else frames)
    missing = [name for name in SOURCE_PANELS if name not in frames]
    if missing:
        raise ValueError(f"real_structure needs the panels {missing}.")

    shots = ShotTable(frames[SHOT_PANEL])
    real = {name: frames[name].reset_index(drop=True) for name in SOURCE_PANELS}
    real[SHOT_PANEL] = shots.frame.copy()
    for name in SOURCE_PANELS:
        real[name] = real[name].drop(columns=[c for c in real[name].columns
                                              if c.startswith("tier") or c in ANOMALY_COLUMNS],
                                     errors="ignore")

    flat_index, player_codes = {}, {}
    for name, frame in real.items():
        if name == SHOT_PANEL:
            group, k = shots.group_of, shots.slot
        else:
            group = frame["group"].to_numpy(dtype=np.int64)
            k = frame["k"].to_numpy(dtype=np.int64)
        valid = group >= 0
        flat_index[name] = np.where(valid, shots.offsets[np.where(valid, group, 0)] + k, -1).astype(np.int64)
        player_codes[name] = pd.factorize(frame["canonical_player_id"])[0].astype(np.int64)

    calibration: Dict[str, Dict[str, float]] = {}
    for measure in MEASURE_REGISTRY.values():
        if measure.panel not in real or measure.name not in real[measure.panel].columns:
            continue
        values = _as_float(real[measure.panel][measure.name])
        if measure.family == "gaussian":
            calibration[measure.name] = _gaussian_calibration(values)
        else:
            calibration[measure.name] = _rate_calibration(values, measure.family)

    opportunity = real["opportunity"]
    start = opportunity["reference_frame"].to_numpy(dtype=float)
    end = opportunity["chance_endFrame"].to_numpy(dtype=float)
    span = end - start
    last_bin = np.where(span > 0, np.floor(span / FRAMES_PER_SECOND), 0.0).astype(np.int64)

    person_second = frames.get("person_second")
    if person_second is None or not {"time_bin", "first_touch_hazard"} <= set(person_second.columns):
        person_second = build_person_second_panel(opportunity)
    by_bin = person_second.groupby("time_bin")["first_touch_hazard"].mean()
    hazard = by_bin.reindex(range(TIME_BIN_CAP + 1)).ffill().fillna(0.0).to_numpy(dtype=float)
    hazard = np.clip(hazard, 1e-4, 1 - 1e-4)

    touch_count = _as_float(opportunity["touch_count"])
    touched = touch_count > 0
    first_touch_rate = float(np.mean(touch_count[touched] - 1.0)) if touched.any() else 0.0
    passes = _as_float(opportunity["passes_received"])
    pass_share = float(np.clip(np.nansum(passes) / max(np.nansum(touch_count), 1.0), 0.0, 1.0))
    open_seconds = _as_float(opportunity[OPEN_SECONDS])
    open_passes = _as_float(opportunity["passes_per_open_second"])
    exposed = np.isfinite(open_seconds) & (open_seconds > 0) & np.isfinite(open_passes)
    open_pass_rate = float(open_passes[exposed].sum() / max(open_seconds[exposed].sum(), 1e-9))
    usage = _as_float(opportunity[LINEUP_CONTROL])
    usage_mean = float(np.nanmean(usage))
    usage_sd = float(np.nanstd(usage)) or 1.0

    opportunity_index = pd.Series(np.arange(len(opportunity)), index=_key_index(opportunity, OPPORTUNITY_KEYS))
    possession = real["player_possession"]
    possession_keys = ("gameId", "possessionId", "playerId")
    pp_index = pd.Series(np.arange(len(possession)), index=_key_index(possession, possession_keys))
    possession_rows = pp_index.reindex(_key_index(opportunity, possession_keys)).to_numpy()
    if np.isnan(possession_rows.astype(float)).any():
        raise ValueError("Some opportunity rows have no player-possession row.")
    first_keys = pd.MultiIndex.from_arrays(
        [possession[c].astype(str).to_numpy() for c in ("gameId", "first_chanceId", "playerId")]
    )
    possession_first_row = opportunity_index.reindex(first_keys).to_numpy()
    if np.isnan(possession_first_row.astype(float)).any():
        raise ValueError("Some player-possession rows have no opportunity row for their first chance.")

    real_row_counts = {name: len(frame) for name, frame in real.items()}
    real_row_counts["person_second"] = int(len(person_second))
    return RealStructure(
        frames=real,
        shots=shots,
        flat_index=flat_index,
        player_codes=player_codes,
        calibration=calibration,
        hazard=hazard,
        last_bin=last_bin,
        first_touch_rate=first_touch_rate,
        pass_share=pass_share,
        open_pass_rate=open_pass_rate,
        usage_mean=usage_mean,
        usage_sd=usage_sd,
        opportunity_index=opportunity_index,
        possession_rows=possession_rows.astype(np.int64),
        possession_first_row=possession_first_row.astype(np.int64),
        real_row_counts=real_row_counts,
    )


# --------------------------------------------------------------------------
# Plans: which rows of which measure are shifted
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class _Shift:
    measure: str
    groups: Tuple[str, ...]   # GROUP_PREDICATES labels, OR-ed
    shift: float              # model scale
    source: str


def _members(groups: Sequence[str], rows: Mapping[str, np.ndarray]) -> np.ndarray:
    out = np.zeros(len(rows["tier"]), dtype=bool)
    for label in groups:
        out |= np.asarray(GROUP_PREDICATES[label](rows), dtype=bool)
    return out


def _player_effect(codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n_players = int(codes.max()) + 1 if codes.size else 0
    return rng.standard_normal(n_players)[codes] if n_players else np.zeros(0)


def _draw(
    family: str,
    calibration: Mapping[str, float],
    codes: np.ndarray,
    shift: np.ndarray,
    rng: np.random.Generator,
    exposure: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Outcome values of one measure; ``shift`` on the model scale."""
    n = len(codes)
    u = _player_effect(codes, rng)
    if family == "gaussian":
        noise = GAUSSIAN_PLAYER_SHARE * u + math.sqrt(1 - GAUSSIAN_PLAYER_SHARE ** 2) * rng.standard_normal(n)
        return calibration["mean"] + calibration["sd"] * (noise + shift)
    eta = LOG_SCALE_PLAYER_SD * u + shift
    if family == "binomial":
        return (rng.random(n) < expit(logit(calibration["rate"]) + eta)).astype(float)
    mean = (calibration["rate"] if exposure is None else exposure) * np.exp(eta)
    return rng.poisson(np.where(np.isfinite(mean), mean, 0.0)).astype(float)


# --------------------------------------------------------------------------
# Shots
# --------------------------------------------------------------------------
def _shuffled_shots(structure: RealStructure, rng: np.random.Generator) -> pd.DataFrame:
    """Real shots re-ordered within each player-game; slot attributes stay put."""
    frame = structure.frames[SHOT_PANEL]
    perm = structure.shots.draw(rng)
    out = frame.copy()
    for column in frame.columns:
        if column not in SHOT_FIXED_COLUMNS:
            out[column] = frame[column].iloc[perm].reset_index(drop=True)
    return out


def _simulate_makes(
    structure: RealStructure,
    p_base: np.ndarray,
    fallback: np.ndarray,
    p_shifts: Sequence[_Shift],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Makes and (planted) p_primary, slot by slot.

    The tier at slot ``t`` uses the simulated shots ``< t`` with the same
    arithmetic as ``scenarios.anomaly`` (sequential sums), the shot's
    ``p_primary`` is shifted when it is in a planted comparison group, and
    the make is drawn from the shifted value. Returns ``(y, p, shift_sd)``
    with ``shift_sd`` the realised shift in p_primary SDs.
    """
    sd = structure.calibration[P_COLUMN]["sd"]
    groups = structure.shots.groups
    lengths = np.array([len(ix) for ix in groups], dtype=np.int64)
    width = int(lengths.max()) if len(lengths) else 0
    position = np.full((len(groups), width), -1, dtype=np.int64)
    for g, ix in enumerate(groups):
        position[g, :len(ix)] = ix
    num = np.zeros(len(groups))
    den = np.zeros(len(groups))
    makes = np.zeros(len(groups), dtype=np.int64)
    last_miss = np.zeros(len(groups), dtype=np.int64)
    y = np.zeros(len(p_base))
    p = p_base.copy()
    for t in range(width):
        active = np.flatnonzero(lengths > t)
        shot = position[active, t]
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(den[active] > 0, num[active] / np.sqrt(den[active]), np.nan)
        n_prior = np.full(len(active), t, dtype=np.int64)
        rows = {
            "tier": _tier_labels(z, n_prior),
            "prior_makes": makes[active].astype(float),
            "prior_make_streak": (t - last_miss[active]).astype(float),
        }
        delta = np.zeros(len(active))
        for plan in p_shifts:
            delta += np.where(_members(plan.groups, rows), plan.shift * sd, 0.0)
        known = np.isfinite(p_base[shot])
        p_shot = np.where(known, np.clip(p_base[shot] + delta, *P_BOUNDS), np.nan)
        # Unshifted shots keep their real value exactly.
        p_shot = np.where(known & (delta == 0), p_base[shot], p_shot)
        p[shot] = p_shot
        draw_p = np.where(known, p_shot, fallback[shot])
        y_shot = (rng.random(len(active)) < draw_p).astype(float)
        y[shot] = y_shot
        num[active] += np.where(known, y_shot - p_shot, 0.0)
        den[active] += np.where(known, p_shot * (1.0 - p_shot), 0.0)
        makes[active] += y_shot.astype(np.int64)
        last_miss[active] = np.where(y_shot == 1.0, last_miss[active], t + 1)
    with np.errstate(invalid="ignore"):
        shift_sd = np.where(np.isfinite(p_base), (p - p_base) / sd, 0.0)
    return y, p, shift_sd


# --------------------------------------------------------------------------
# Dataset builder
# --------------------------------------------------------------------------
def _realised_shift(
    plans: Sequence[_Shift],
    measure: str,
    rows: Mapping[str, np.ndarray],
) -> Tuple[np.ndarray, Dict[_Shift, int]]:
    total = np.zeros(len(rows["tier"]))
    counts = {}
    for plan in plans:
        if plan.measure != measure:
            continue
        member = _members(plan.groups, rows)
        total += np.where(member, plan.shift, 0.0)
        counts[plan] = int(member.sum())
    return total, counts


def _simulate(
    structure: RealStructure,
    rng: np.random.Generator,
    plans: Sequence[_Shift],
    *,
    usage_groups: Tuple[str, ...] = (),
    usage_shift_sd: float = 0.0,
    usage_effect: float = 0.0,
) -> Tuple[Dict[str, pd.DataFrame], ShotTable, Dict[str, Any]]:
    """One dataset: frames, shot table and per-measure realised shifts.

    ``plans`` shift measures for their groups. ``usage_groups`` rows of the
    opportunity panel get ``teammate_usage`` raised by ``usage_shift_sd``
    usage SDs, and ``usage_effect`` is the access log-odds change per usage
    SD on every opportunity row (the lineup mechanism).
    """
    unplantable = sorted({plan.measure for plan in plans} - set(PLANTABLE_MEASURES))
    if unplantable:
        raise ValueError(f"The simulator cannot plant {unplantable} directly; plantable: {PLANTABLE_MEASURES}.")
    realised: Dict[str, Any] = {"shift": {}, "counts": {}}

    # Shots.
    shots_frame = _shuffled_shots(structure, rng)
    p_base = _as_float(shots_frame[P_COLUMN])
    fallback = _as_float(shots_frame["player_prior_fg_pct"])
    fallback = np.where(np.isfinite(fallback), fallback, float(np.nanmean(structure.shots.y)))
    p_plans = [plan for plan in plans if plan.measure == P_COLUMN]
    y, p, p_shift = _simulate_makes(structure, p_base, fallback, p_plans, rng)
    shots_frame[P_COLUMN] = p
    shots_frame["Y_raw"] = y
    shots_frame["residual_primary"] = y - p
    shots_frame["current_residual"] = y - p
    shots = ShotTable(shots_frame)
    if not np.array_equal(shots.frame["shotId"].astype(str).to_numpy(), shots_frame["shotId"].astype(str).to_numpy()):
        raise SimulationError("The simulated shot table changed the shot order.")
    flat = flat_anomaly(shots, P_COLUMN)
    anomaly_rows = {name: anomaly_at(flat, structure.flat_index[name]) for name in SOURCE_PANELS}

    # The tiers used while planting p_primary must be the final ones.
    if p_plans:
        member = np.zeros(shots.n, dtype=bool)
        for plan in p_plans:
            member |= _members(plan.groups, anomaly_rows[SHOT_PANEL])
        if np.any((p_shift != 0.0) & ~member):
            raise SimulationError("p_primary was shifted on a shot outside its comparison group.")
        realised["shift"][P_COLUMN] = p_shift
        for plan in p_plans:
            realised["counts"][plan] = int(_members(plan.groups, anomaly_rows[SHOT_PANEL]).sum())

    out: Dict[str, pd.DataFrame] = {}
    # Shot outcomes other than p_primary.
    for name in (SHOT_PANEL, "touch"):
        frame = shots_frame if name == SHOT_PANEL else structure.frames[name].copy()
        rows = anomaly_rows[name]
        for measure in MEASURE_REGISTRY.values():
            if measure.panel != name or measure.name in (P_COLUMN, "current_residual"):
                continue
            mask = np.isfinite(_as_float(frame[measure.name]))
            shift, counts = _realised_shift(plans, measure.name, rows)
            realised["shift"][measure.name] = shift
            realised["counts"].update(counts)
            values = _draw(measure.family, structure.calibration[measure.name],
                           structure.player_codes[name], shift, rng)
            frame[measure.name] = np.where(mask, values, np.nan)
        out[name] = frame

    # Opportunity panel: lineup, access model, off-ball outcomes.
    opportunity = structure.frames["opportunity"].copy()
    rows = anomaly_rows["opportunity"]
    codes = structure.player_codes["opportunity"]
    n = len(opportunity)
    usage = _as_float(opportunity[LINEUP_CONTROL])
    usage_member = _members(usage_groups, rows) if usage_groups else np.zeros(n, dtype=bool)
    usage = usage + np.where(usage_member, usage_shift_sd * structure.usage_sd, 0.0)
    opportunity[LINEUP_CONTROL] = usage
    realised["shift"][LINEUP_CONTROL] = np.where(usage_member, usage_shift_sd, 0.0)
    usage_z = np.nan_to_num((usage - structure.usage_mean) / structure.usage_sd)

    access_shift, counts = _realised_shift(plans, "any_touch", rows)
    realised["counts"].update(counts)
    access = access_shift - usage_effect * usage_z
    realised["shift"]["any_touch"] = access
    realised["shift"]["access_planted"] = access_shift

    last_bin = structure.last_bin
    width = int(last_bin.max()) + 1
    bins = np.arange(width)
    at_risk = bins[np.newaxis, :] <= last_bin[:, np.newaxis]
    h = np.where(at_risk, structure.hazard[np.minimum(bins, TIME_BIN_CAP)][np.newaxis, :], 0.0)
    survive = np.cumprod(1.0 - h, axis=1)
    before = np.hstack([np.ones((n, 1)), survive[:, :-1]])
    pmf = h * before
    p0 = np.clip(pmf.sum(axis=1), 1e-6, 1 - 1e-6)
    u_touch = _player_effect(codes, rng)
    touched = rng.random(n) < expit(logit(p0) + LOG_SCALE_PLAYER_SD * u_touch + access)
    cdf = np.cumsum(pmf, axis=1) / p0[:, np.newaxis]
    first_bin = np.minimum((cdf < rng.random(n)[:, np.newaxis]).sum(axis=1), last_bin)
    u_extra = _player_effect(codes, rng)
    extra = rng.poisson(structure.first_touch_rate * np.exp(LOG_SCALE_PLAYER_SD * u_extra + access))
    touch_count = np.where(touched, 1 + extra, 0).astype(np.int64)
    opportunity["any_touch"] = touched.astype(np.int64)
    opportunity["touch_count"] = touch_count
    start = opportunity["reference_frame"].to_numpy(dtype=np.int64)
    opportunity["first_touch_frame"] = np.where(touched, start + FRAMES_PER_SECOND * first_bin, np.nan)
    opportunity["passes_received"] = rng.binomial(touch_count, structure.pass_share).astype(np.int64)

    for name in ("denial_share",):
        mask = np.isfinite(_as_float(structure.frames["opportunity"][name]))
        shift, counts = _realised_shift(plans, name, rows)
        realised["shift"][name] = shift
        realised["counts"].update(counts)
        values = _draw("gaussian", structure.calibration[name], codes, shift, rng)
        opportunity[name] = np.where(mask, values, np.nan)
    open_seconds = _as_float(opportunity[OPEN_SECONDS])
    shift, counts = _realised_shift(plans, "passes_per_open_second", rows)
    realised["shift"]["passes_per_open_second"] = shift
    realised["counts"].update(counts)
    exposure = np.where(np.isfinite(open_seconds), open_seconds * structure.open_pass_rate, np.nan)
    values = _draw("poisson", {"rate": structure.open_pass_rate}, codes, shift, rng, exposure=exposure)
    mask = np.isfinite(open_seconds) & np.isfinite(_as_float(structure.frames["opportunity"]["passes_per_open_second"]))
    opportunity["passes_per_open_second"] = np.where(mask, values, np.nan)
    out["opportunity"] = opportunity

    # Player-possession panel: touches summed over the possession's chances.
    possession = structure.frames["player_possession"].copy()
    sums = np.bincount(structure.possession_rows, weights=touch_count, minlength=len(possession))
    possession["touches_per_100_poss"] = sums
    if "touch_count" in possession.columns:
        possession["touch_count"] = sums
    possession[LINEUP_CONTROL] = usage[structure.possession_first_row]
    out["player_possession"] = possession

    # Person-second panel from the simulated first touches.
    out["person_second"] = build_person_second_panel(opportunity)

    # Stored tiers recomputed from the simulated shots (checked by ComponentInputs.verify).
    for name in SOURCE_PANELS:
        out[name] = out[name].assign(**{f"tier_{ANOMALY}": pd.Series(anomaly_rows[name]["tier"], dtype=object)})
    person_rows = anomaly_at(flat, _person_second_flat_index(out["person_second"], shots))
    out["person_second"] = out["person_second"].assign(
        **{f"tier_{ANOMALY}": pd.Series(person_rows["tier"], dtype=object)}
    )
    realised["anomaly_rows"] = anomaly_rows
    # The returned shot table carries the simulated shot outcomes too (same order and slots).
    shots = ShotTable(out[SHOT_PANEL])
    return out, shots, realised


def _person_second_flat_index(frame: pd.DataFrame, shots: ShotTable) -> np.ndarray:
    group = frame["group"].to_numpy(dtype=np.int64)
    k = frame["k"].to_numpy(dtype=np.int64)
    valid = group >= 0
    return np.where(valid, shots.offsets[np.where(valid, group, 0)] + k, -1).astype(np.int64)


def _shift_records(plans: Sequence[_Shift], realised: Mapping[str, Any]) -> Tuple[PlantedShift, ...]:
    out = []
    for plan in plans:
        panel = MEASURE_REGISTRY[plan.measure].panel if plan.measure in MEASURE_REGISTRY else "opportunity"
        out.append(PlantedShift(plan.measure, panel, "|".join(plan.groups), float(plan.shift),
                                int(realised["counts"].get(plan, 0)), plan.source))
    return tuple(out)


def _inputs(frames, shots, planting: Planting) -> SimulatedInputs:
    return SimulatedInputs(shots=shots, frames=frames, anomaly=ANOMALY, population="usable", planted=planting)


def _details(structure: RealStructure, **extra: Any) -> Dict[str, Any]:
    out = {
        "anomaly": ANOMALY,
        "p_bounds": P_BOUNDS,
        "gaussian_player_share": GAUSSIAN_PLAYER_SHARE,
        "log_scale_player_sd": LOG_SCALE_PLAYER_SD,
        "first_touch_rate": structure.first_touch_rate,
        "pass_share": structure.pass_share,
        "open_pass_rate": structure.open_pass_rate,
    }
    out.update(extra)
    return out


# --------------------------------------------------------------------------
# Public generators
# --------------------------------------------------------------------------
def simulate_null(structure: RealStructure, rng: RngLike = None) -> SimulatedInputs:
    """A dataset with nothing planted: the global null on the real structure."""
    rng = _rng(rng)
    frames, shots, realised = _simulate(structure, rng, ())
    planting = Planting("null", None, 0.0, details=_details(structure))
    return _inputs(frames, shots, planting)


def _component_shift(component: Component, realised: Mapping[str, Any]) -> float:
    """Planted mean shift of the comparison group minus the baseline group (model scale)."""
    measure = MEASURE_REGISTRY[component.measure]
    panel = measure.panel
    access_panels = ("player_possession", "person_second")
    if panel in access_panels or component.measure in ACCESS_MEASURES:
        key, panel = "any_touch", "opportunity"
    else:
        key = component.measure
    shift = realised["shift"].get(key)
    if shift is None:
        return 0.0
    rows = realised["anomaly_rows"][panel]
    comparison = np.asarray(GROUP_PREDICATES[component.comparison](rows), dtype=bool)
    baseline = np.asarray(GROUP_PREDICATES[component.baseline](rows), dtype=bool)
    if not comparison.any() or not baseline.any():
        return 0.0
    return float(shift[comparison].mean() - shift[baseline].mean())


_TOLERANCE = 1e-12


def _consistent(direction: str, value: float) -> bool:
    if direction == "increase":
        return value > _TOLERANCE
    if direction == "decrease":
        return value < -_TOLERANCE
    if direction == "no_change":
        return abs(value) <= _TOLERANCE
    if direction == "not_lower":
        return value >= -_TOLERANCE
    return value <= _TOLERANCE   # not_higher


def plant_scenario(
    structure: RealStructure,
    scenario_id: str,
    effect_size: float,
    rng: RngLike = None,
) -> SimulatedInputs:
    """The null dataset with the scenario's directional primary components planted.

    Each primary ``increase`` / ``decrease`` component shifts its measure by
    ``+/- effect_size`` on the model scale for the rows in its comparison
    group (tier from the simulated shots at the row's ``(group, k)``); the
    baseline rows are untouched. ``no_change``, ``not_lower`` and
    ``not_higher`` components plant nothing, so Scenario A is the null
    dataset. Secondary components are not planted, but the access measures
    of Scenario D's secondary components follow ``any_touch`` through the
    access model.

    Raises :class:`SimulationError` when the realised plan would push a
    primary component of the scenario against its prediction (for an
    increase / decrease component also when no comparison row was shifted,
    i.e. the comparison group is empty).
    """
    if not (isinstance(effect_size, (int, float)) and math.isfinite(effect_size) and effect_size >= 0):
        raise ValueError(f"effect_size must be a non-negative number, got {effect_size!r}.")
    scenarios = {s.id: s for s in SCENARIOS}
    if scenario_id not in scenarios:
        raise ValueError(f"Unknown scenario {scenario_id!r}; expected one of {sorted(scenarios)}.")
    scenario = scenarios[scenario_id]
    rng = _rng(rng)
    plans, planted = [], []
    for component in scenario.primary_components:
        sign = DIRECTION_SIGNS.get(component.direction)
        if sign is None or effect_size == 0:
            continue
        plans.append(_Shift(component.measure, (component.comparison,), sign * float(effect_size), component.id))
        planted.append(component.id)
    frames, shots, realised = _simulate(structure, rng, plans)
    implied = {c.id: _component_shift(c, realised) for c in scenario.primary_components}
    wrong = []
    for component in scenario.primary_components:
        value = implied[component.id]
        # A directional component left unplanted (effect_size 0) must see no shift.
        direction = component.direction if component.id in planted or component.direction not in DIRECTION_SIGNS \
            else "no_change"
        if not _consistent(direction, value):
            wrong.append(f"{component.id} ({component.direction}): planted shift {value:+.4f}")
    if wrong:
        raise SimulationError(f"Scenario {scenario_id} plan contradicts its own components: " + "; ".join(wrong))
    planting = Planting(
        kind="scenario", target=scenario_id, effect_size=float(effect_size),
        shifts=_shift_records(plans, realised), components=tuple(planted),
        implied=implied, details=_details(structure),
    )
    return _inputs(frames, shots, planting)


def plant_mechanism(
    structure: RealStructure,
    mechanism: str,
    effect_size: float,
    rng: RngLike = None,
    *,
    tiers: Sequence[str] = MECHANISM_TRIGGER_TIERS,
    usage_shift_sd: float = USAGE_SHIFT_SD,
) -> SimulatedInputs:
    """The null dataset with one access mechanism planted for the ``tiers`` rows.

    Planted rows are opportunity rows whose tier (from the simulated shots at
    the row's ``(group, k)``) is one of ``tiers`` (default moderate and far);
    the player-possession and person-second panels follow the opportunity
    panel. ``d = effect_size``:

    ``restriction``
        Defenders restrict access: ``denial_share`` +d SD and access
        (``any_touch`` log-odds and the extra-touch log-rate) -d on the tier
        rows. Passes per open second are not planted, and the access drop
        does not depend on ``teammate_usage``, so it stays after the lineup
        control.
    ``teammate_choice``
        Teammates choose not to pass: passes per open second -d (log rate)
        and access -d on the tier rows; denial is not planted. The access
        drop again stays after the lineup control.
    ``fewer_opportunities``
        A lineup or role change: when the player is in the tier, the
        player shares the court with higher-usage teammates.
        ``teammate_usage`` of the tier rows is raised by ``usage_shift_sd``
        real usage SDs (``g``, default 2), and on every opportunity row
        access falls by ``d / g`` log-odds per usage SD above the real
        mean. Access then depends on the tier only through
        ``teammate_usage``: the tier rows lose about ``d`` log-odds of
        access without the control, and with ``teammate_usage`` as a
        control (``run_component(..., extra_controls=("teammate_usage",))``)
        the tier coefficient is about 0, so the drop shrinks by half or
        more. Usage is a fixed opportunity attribute, so under permutation
        the permuted tiers lose their link to usage while the usage-access
        slope stays. Denial and passes per open second are not planted.
        The player-possession rows take the usage of the player's first
        chance in the possession.
    """
    if not (isinstance(effect_size, (int, float)) and math.isfinite(effect_size) and effect_size >= 0):
        raise ValueError(f"effect_size must be a non-negative number, got {effect_size!r}.")
    if mechanism not in MECHANISM_NAMES:
        raise ValueError(f"Unknown mechanism {mechanism!r}; expected one of {MECHANISM_NAMES}.")
    tiers = tuple(tiers)
    for tier in tiers:
        if tier not in GROUP_PREDICATES:
            raise ValueError(f"Unknown tier {tier!r}.")
    if mechanism == "fewer_opportunities" and not usage_shift_sd > 0:
        raise ValueError("usage_shift_sd must be positive for fewer_opportunities.")
    rng = _rng(rng)
    d = float(effect_size)
    source = f"mechanism:{mechanism}"
    plans: List[_Shift] = []
    usage_kwargs: Dict[str, Any] = {}
    if mechanism == "restriction":
        plans = [_Shift("denial_share", tiers, d, source), _Shift("any_touch", tiers, -d, source)]
    elif mechanism == "teammate_choice":
        plans = [_Shift("passes_per_open_second", tiers, -d, source), _Shift("any_touch", tiers, -d, source)]
    else:
        usage_kwargs = {"usage_groups": tiers, "usage_shift_sd": float(usage_shift_sd),
                        "usage_effect": d / float(usage_shift_sd)}
    frames, shots, realised = _simulate(structure, rng, plans, **usage_kwargs)
    shifts = list(_shift_records(plans, realised))
    if usage_kwargs:
        member = _members(tiers, realised["anomaly_rows"]["opportunity"])
        shifts.append(PlantedShift(LINEUP_CONTROL, "opportunity", "|".join(tiers),
                                   float(usage_shift_sd), int(member.sum()), source))
    signature = {s.mechanism: s for s in MECHANISMS}[mechanism]
    planting = Planting(
        kind="mechanism", target=mechanism, effect_size=d, shifts=tuple(shifts),
        signature=signature,
        details=_details(structure, tiers=tiers, **{k: v for k, v in usage_kwargs.items() if k != "usage_groups"}),
    )
    return _inputs(frames, shots, planting)

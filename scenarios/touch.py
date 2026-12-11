"""Touch-level measures for the scenario stage.

The touch panel has one row per touch: every ``touches`` record of the games
in the hotness dataset (6,662 touches in the 10 tracked games). Its
base columns (:data:`TOUCH_BASE_COLUMNS`, built by :func:`touch_base_panel`)
repeat the event columns of the permutation stage touch panel
(``permutation.tracking.build_tracking_panels``), and
:func:`attach_touch_measures` adds the columns below. Field meanings follow
the SkillCorner data dictionary (``opendata-basketball/docs/data_dictionary/touches.md``,
``closeouts.md``, ``picks.md``, ``drives.md``, ``isolations.md`` and
``shots.md``).

Tracking measures, in the tracking frame at the touch start
(``touches.startFrame``), over the defenders of the touch's chance
(``chances.defPlayerIds``) present in that frame:

``touch_defender_distance``
    Distance (ft) from the player to the nearest defender. This is permutation stage's
    ``tracking_defender_distance_start`` of the touch panel, computed by the
    same function (``permutation.tracking._nearest_defender_distance``) on the
    same frame.
``n_def_within_6ft_start``
    number of defenders within 6 ft of the player
    (``scenarios.shots.count_defenders_within``).
``second_def_dist_start``
    distance (ft) to the second-nearest defender; missing
    when fewer than two defenders are in the frame.

Event measures:

``catch_dist_to_hoop``
    distance (ft) from the touch start ``location`` to the
    hoop fitted from the shots by :func:`scenarios.geometry.fit_hoop`, on
    frontcourt touches only (:func:`is_frontcourt`: the event-table start
    location has ``x < 0``, ``scenarios.spec.FRONTCOURT_X_MAX``). Touches that
    start in the backcourt (``x >= 0``) are missing, so they drop out of the
    model. The touches table has no start-region or frontcourt field:
    ``regionsIn`` lists the regions the player was in during the touch, in
    an undocumented order, and ``chances.frontcourtFrame`` is per chance. In
    the 10 games ``regionsIn[0] == "backcourt"`` agrees with ``x >= 0`` on
    all 6,572 touches with a location, and the 90 touches without a
    location have an empty ``regionsIn``.
``faced_closeout``
    1 when a closeout record has this ``touchId``.
``closeout_touch_dist``
    the closeout's ``touchDistance`` (ft between the ball
    handler and the closing defender at the start of the touch); the largest
    one when the touch has several closeouts; missing without a closeout.
``aggressive_pick_coverage``
    1 when a pick on this touch has the player as ball
    handler (``ballhandlerId``) and ``bhrDefType == "blitz"`` or
    ``scrDefType`` is ``"blitz"`` or ``"show"``.
``passed_out``
    1 when the touch ``outcomes`` include a pass (``PASS`` or
    ``PASS_SCR``) and no shot. A shot is a field-goal code (``FGM``,
    ``FGM3``, ``FGX``, ``FGX3``, ``BLK``), a shooting foul (``FOU_S``), or
    ``ledToShot``. The 104 touches whose shot was fouled and missed carry
    ``FOU_S`` and no field-goal code; with ``FOU_S`` counted, the outcome
    codes agree with ``ledToShot`` on all but 6 of the 6,662 touches
    (shooting fouls without a shot record). No touch in the 10 games has
    both a pass and a shot. A pass that ends in a turnover counts as passing
    out; a touch with no outcome codes is 0.
``kickout_drive``
    1 when a drive on this touch has ``endType == "kickout"``.
``release_time``
    The touches table has no release-time field (``touches.md``). This is the
    ``releaseTime`` of the shot taken on the touch, the shot whose ``touchId``
    is this touch: seconds from the touch start to the shooter's release
    (``shots.md``). It is missing when the touch has no shot (most touches)
    or the shot has no ``releaseTime``. It is the same value as the shot
    panel's ``release_time`` for that shot. Two touches that start in dead
    time (shot clock missing) last 77.6 s and 79.2 s, and their release
    times are that long; the 99th percentile is about 15 s.

Context columns (:data:`TOUCH_CONTEXT_COLUMNS`): ``has_pick`` (a pick on the
touch with the player as ball handler), ``has_drive``, ``has_isolation``,
``chance_qualityIndex`` and ``chance_usable`` (``qualityIndex >= 3``, which
equals the vendor ``usable`` flag on all 2,055 chances of the 10 games;
tracking measures are fit on usable chances in the primary run, Requirement
5.8), ``tracking_frame_available`` (the touch start frame was loaded, as
in the permutation stage), and ``tracking_missing_reason``: why ``touch_defender_distance``
and ``n_def_within_6ft_start`` are missing, None when they are measured. The
reasons (:data:`TRACKING_MISSING_REASONS`, in the order they are checked) are
``no_frame`` (the touch start frame was not loaded), ``no_chance`` (the
touch's chance is not in ``chances``), ``player_absent`` (the player is not in
the frame), ``no_defenders_listed`` (the chance's ``defPlayerIds`` is empty)
and ``no_defender_in_frame`` (no listed defender is in the frame).
``second_def_dist_start`` is missing on the same touches, and also when the
frame holds a single listed defender. In the 10 games every touch start frame
is loaded, and 400 touches have no tracking measures: 394 whose player is
absent from the frame (344 of them on usable chances) and the 6 touches of
``chance-178442-4-150``, which lists no players.

Action joins. Closeouts, picks, drives and isolations are
matched to touches on ``touchId`` within the game and summarised per touch:
flags use "any" and ``closeout_touch_dist`` the maximum. The measures are
computed per row of the given panel, so the panel keeps exactly one row per
touch, and a check raises if the row count changes. In the 10 games 3 touches
have two closeouts (by different defenders), 164 have two to four picks and 3
have two drives. 13 picks and 1 closeout have no ``touchId`` and 1 drive
references a touch that does not exist, so they attach to no touch.
:func:`action_join_summary` reports these counts.

Missing inputs give missing values, never a fabricated 0 or 1. The flags use
three-valued logic: a pick with an unknown coverage type makes
``aggressive_pick_coverage`` missing only if no other pick on the touch is
aggressive. The tracking measures are missing when the touch start frame, the
chance, the player or every listed defender is absent from the frame;
``catch_dist_to_hoop`` is missing when the touch has no ``location`` or
starts in the backcourt.

Coordinate frames. Event-table locations are in feet from the court center,
oriented per event so that the offensive hoop is on the negative-x side
(``opendata-basketball/docs/PRIMER.md``); tracking positions are fixed to the camera. In the
10 games a touch's ``location`` equals the player's tracking position at the
touch start for one team and its 180-degree rotation ``(-x, -y)`` for the
other, with the teams swapping at half time (overtime keeps the second-half
orientation), and shot locations follow the same rule. The hoop fitted from
shot locations therefore applies to touch locations as they are. Defender
counts and distances are measured between players within one tracking frame
and do not depend on orientation.

Shot history and anomaly (:func:`attach_touch_controls`): the columns
:data:`TOUCH_HISTORY_COLUMNS` of ``permutation.tracking.attach_shot_context``,
then :data:`TOUCH_ANOMALY_COLUMNS`. The active anomaly definition fills the
unsuffixed columns ``z``, ``tier``, ``n_prior``, ``prior_makes`` and
``prior_make_streak`` that the group predicates read (z_q by default, z_season
in the season-anomaly sensitivity run), as on the opportunity panel; both
definitions follow with the suffixes ``_q`` and ``_season``.

Permutation: touch rows are fixed slots, as on the permutation stage touch panel.
Their outcomes and controls stay fixed, and only the anomaly is recomputed
from the permuted shot order through ``group`` and ``k``.

Outputs (:func:`write_touch_panel`), in ``output/scenarios/``:

``touch_panel.csv``
    :func:`touch_panel_table`: one row per touch, the columns
    :data:`TOUCH_PANEL_COLUMNS` in that order, rows sorted by ``gameId``,
    ``touch_startFrame`` and ``touchId``. Missing values and undefined tiers
    are empty fields.
``touch_coverage.csv``
    :func:`touch_coverage`: per measure, for all touches and for
    usable-chance touches, the non-null count and share, the mean, minimum
    and maximum, the count of 1s for flags, two data checks and the reasons
    for missing tracking values.
``tier_coverage.csv``
    The ``touch`` rows of the :mod:`scenarios.coverage` table for both anomaly
    definitions; the rows of other panels are kept.

The coverage summary records two data facts. The only release times above
24 s are the two dead-time touches above (both on chances that are not
usable); they are not corrected here. 2,724 touches (41%) start in the
backcourt and 90 have no location, so ``catch_dist_to_hoop`` is defined on
3,848 of the 6,662 touches (3,668 of the 6,345 on usable chances), with
mean 24.5 ft (0.2 to 49.6 ft). Its count of touches farther than 40.75 ft
from the hoop (35) is the frontcourt touches near the half-court line at the
sidelines.

To write the outputs::

    python -c "from scenarios.touch import write_touch_panel; write_touch_panel()"
"""
from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any, Optional

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ingest.canonicalize import CanonicalizationResult, build_canonicalization
from ingest.config import MATCHES_DIR, discover_paths
from ingest.loading import load_dynamic_events, load_player_id_aliases
from permutation.permutation import ShotTable
from permutation.tracking import (
    TRACKING_SUFFIX,
    _find_dynamic_events_path,
    _frame_player,
    _load_event_frames,
    _nearest_defender_distance,
    attach_shot_context,
    discover_tracking_files,
    quarter_third,
)

from .anomaly import ANOMALY_COLUMNS, ANOMALY_DEFINITIONS, attach_anomaly
from .coverage import OUTPUT_DIR, TIER_COVERAGE_CSV, tier_counts, update_tier_coverage
from .geometry import dist_to_hoop, fit_hoop
from .shots import HOTNESS_HOTNESS_CSV, count_defenders_within, defender_distances
from .spec import FRONTCOURT_X_MAX, MEASURE_REGISTRY, PANEL_COLUMNS
from ._shared import check_canonical_ids, is_missing as _is_missing

PASS_OUTCOMES = frozenset({"PASS", "PASS_SCR"})
SHOT_OUTCOMES = frozenset({"FGM", "FGM3", "FGX", "FGX3", "BLK", "FOU_S"})
AGGRESSIVE_BHR_DEF_TYPES = frozenset({"blitz"})
AGGRESSIVE_SCR_DEF_TYPES = frozenset({"blitz", "show"})
KICKOUT_END_TYPE = "kickout"
# Usable chance: qualityIndex >= 3.
USABLE_QUALITY_INDEX_MIN = 3
JOINED_ACTION_TABLES: tuple[str, ...] = ("closeouts", "picks", "drives", "isolations")

# Event columns of the permutation stage touch panel, under its names.
TOUCH_BASE_COLUMNS: tuple[str, ...] = (
    "gameId", "touchId", "chanceId", "possessionId", "period", "touch_startFrame",
    "reference_frame", "chance_startType", "quarter_third", "playerId",
    "canonical_player_id", "touch_seconds", "num_dribbles", "led_to_shot",
    "shooter_minutesPlayedBefore",
)
TOUCH_MEASURE_COLUMNS: tuple[str, ...] = (
    "touch_defender_distance",
    "n_def_within_6ft_start",
    "second_def_dist_start",
    "catch_dist_to_hoop",
    "faced_closeout",
    "closeout_touch_dist",
    "aggressive_pick_coverage",
    "passed_out",
    "kickout_drive",
    "release_time",
)
TOUCH_CONTEXT_COLUMNS: tuple[str, ...] = (
    "has_pick", "has_drive", "has_isolation",
    "chance_qualityIndex", "chance_usable", "tracking_frame_available",
    "tracking_missing_reason",
)
# Values of tracking_missing_reason, in the order they are checked.
TRACKING_MISSING_REASONS: tuple[str, ...] = (
    "no_frame", "no_chance", "player_absent", "no_defenders_listed", "no_defender_in_frame",
)
# second_def_dist_start is also missing when only one listed defender is in the frame.
ONE_DEFENDER_REASON = "one_defender_in_frame"
# Measures read from the tracking frame at the touch start; the others come
# from the event tables.
TOUCH_TRACKING_MEASURES: tuple[str, ...] = (
    "touch_defender_distance", "n_def_within_6ft_start", "second_def_dist_start",
)
TOUCH_FLAG_MEASURES: tuple[str, ...] = (
    "faced_closeout", "aggressive_pick_coverage", "passed_out", "kickout_drive",
)
TOUCH_COUNT_MEASURES: tuple[str, ...] = ("n_def_within_6ft_start",)
# Columns added by permutation.tracking.attach_shot_context (attach_touch_controls).
TOUCH_HISTORY_COLUMNS: tuple[str, ...] = (
    "group", "k", "prior_shots", "follow_up_same_possession", "player_prior_fg_pct",
)
# The active anomaly definition without a suffix, then every definition with one.
TOUCH_ANOMALY_COLUMNS: tuple[str, ...] = ANOMALY_COLUMNS + tuple(
    f"{name}_{definition}" for definition in ANOMALY_DEFINITIONS for name in ANOMALY_COLUMNS
)
# Columns of touch_panel.csv, in order, and its row order.
TOUCH_PANEL_COLUMNS: tuple[str, ...] = (
    TOUCH_BASE_COLUMNS + TOUCH_MEASURE_COLUMNS + TOUCH_CONTEXT_COLUMNS
    + TOUCH_HISTORY_COLUMNS + TOUCH_ANOMALY_COLUMNS
)
TOUCH_SORT_COLUMNS: tuple[str, ...] = ("gameId", "touch_startFrame", "touchId")
REQUIRED_TOUCH_COLUMNS: tuple[str, ...] = (
    "gameId", "touchId", "chanceId", "playerId", "canonical_player_id", "touch_startFrame",
)
# The permutation stage's name for touch_defender_distance; checked when the input has it.
PERMUTATION_DISTANCE_COLUMN = "tracking_defender_distance_start"
_DISTANCE_TOLERANCE = 1e-9

# Outputs of write_touch_panel.
TOUCH_PANEL = "touch"  # the panel's name in tier_coverage.csv
TOUCH_PANEL_FILE = "touch_panel.csv"
TOUCH_COVERAGE_FILE = "touch_coverage.csv"
TOUCH_PANEL_CSV = os.path.join(OUTPUT_DIR, TOUCH_PANEL_FILE)
TOUCH_COVERAGE_CSV = os.path.join(OUTPUT_DIR, TOUCH_COVERAGE_FILE)
TOUCH_COVERAGE_COLUMNS: tuple[str, ...] = (
    "measure", "source", "kind", "registered", "population", "primary",
    "n_touches", "n_nonnull", "share_nonnull", "mean", "min", "max", "n_ones",
    "threshold", "n_above_threshold", "missing_reasons",
)
COVERAGE_POPULATIONS: tuple[str, ...] = ("all", "usable")
# Data checks of touch_coverage.csv: the values above these are counted.
SHOT_CLOCK_SECONDS = 24.0   # a longer release time means the touch started in dead time
HALF_COURT_DIST_FT = 40.75  # from the fitted hoop (-40.75, 0) to the half-court line x = 0
COVERAGE_THRESHOLDS: Mapping[str, float] = MappingProxyType({
    "catch_dist_to_hoop": HALF_COURT_DIST_FT,
    "release_time": SHOT_CLOCK_SECONDS,
})


def is_frontcourt(location: tuple[float, float]) -> bool:
    """Whether an event-table ``(x, y)`` is in the offense's frontcourt.

    Event-table locations put the offensive hoop on the negative-x side, so
    the frontcourt is ``x < scenarios.spec.FRONTCOURT_X_MAX`` (0, the half-court
    line); a location on the line or beyond it is in the backcourt.
    """
    return float(location[0]) < FRONTCOURT_X_MAX


def passed_out_flag(outcomes: Any, led_to_shot: Any = None) -> float:
    """For one touch: 1.0, 0.0, or NaN when ``outcomes`` is missing.

    1.0 when ``outcomes`` (the touch's list of outcome codes) holds a code in
    :data:`PASS_OUTCOMES` and none in :data:`SHOT_OUTCOMES`, and
    ``led_to_shot`` is not true. A missing ``led_to_shot`` leaves the decision
    to the outcome codes.
    """
    if _is_missing(outcomes) or isinstance(outcomes, str) or not isinstance(outcomes, Iterable):
        return np.nan
    codes = {str(code) for code in outcomes}
    took_shot = bool(codes & SHOT_OUTCOMES) or _is_true(led_to_shot)
    return float(bool(codes & PASS_OUTCOMES) and not took_shot)


def aggressive_pick_flag(pick: Mapping[str, Any], player_id: int) -> Optional[bool]:
    """For one pick record: True, False, or None when unknown.

    True when the pick's ``ballhandlerId`` is ``player_id`` and its coverage
    is aggressive (``bhrDefType`` in :data:`AGGRESSIVE_BHR_DEF_TYPES` or
    ``scrDefType`` in :data:`AGGRESSIVE_SCR_DEF_TYPES`). Evaluated with
    three-valued logic, so a missing ball handler or coverage type gives None
    only when the known fields do not settle the answer.
    """
    bhr, scr = pick.get("bhrDefType"), pick.get("scrDefType")
    if (not _is_missing(bhr) and bhr in AGGRESSIVE_BHR_DEF_TYPES) or (
        not _is_missing(scr) and scr in AGGRESSIVE_SCR_DEF_TYPES
    ):
        aggressive: Optional[bool] = True
    elif _is_missing(bhr) or _is_missing(scr):
        aggressive = None
    else:
        aggressive = False
    return _and3(_same_player(pick.get("ballhandlerId"), player_id), aggressive)


def kickout_flag(drive: Mapping[str, Any]) -> Optional[bool]:
    """True when the drive ended in a kick-out (``endType == "kickout"``).

    None when ``endType`` is missing.
    """
    end_type = drive.get("endType")
    return None if _is_missing(end_type) else end_type == KICKOUT_END_TYPE


def touch_base_panel(
    events: Mapping[int, Mapping[str, list]],
    canonical: CanonicalizationResult | None = None,
) -> pd.DataFrame:
    """One row per touch of every game in ``events``, with :data:`TOUCH_BASE_COLUMNS`.

    The rows and values are those of the permutation stage touch panel without its
    tracking columns: games in ascending ``gameId`` order and touches in event
    order; ``reference_frame`` is the touch start frame; ``chance_startType``
    comes from the touch's chance; ``quarter_third`` from the touch's period
    and start game clock; ``shooter_minutesPlayedBefore`` is the
    ``chance_players.minutesPlayedBefore`` of the player in the touch's
    chance (NaN without that record). ``canonical_player_id`` is the
    canonicalized ``playerId`` (the raw id when ``canonical`` is None).
    """
    rows: list[dict[str, Any]] = []
    for game_id in sorted(int(g) for g in events):
        game_events = events[game_id]
        chances = {c["id"]: c for c in game_events["chances"]}
        minutes = {
            (cp["chanceId"], int(cp["playerId"])): cp.get("minutesPlayedBefore")
            for cp in game_events["chance_players"]
        }
        for touch in game_events["touches"]:
            player_id = int(touch["playerId"])
            chance = chances.get(touch["chanceId"])
            played = minutes.get((touch["chanceId"], player_id))
            rows.append({
                "gameId": game_id,
                "touchId": touch["id"],
                "chanceId": touch["chanceId"],
                "possessionId": touch["possessionId"],
                "period": touch["period"],
                "touch_startFrame": int(touch["startFrame"]),
                "reference_frame": int(touch["startFrame"]),
                "chance_startType": chance.get("startType") if chance else None,
                "quarter_third": quarter_third(touch["period"], touch["startGameClock"]),
                "playerId": player_id,
                "canonical_player_id": (
                    int(canonical.canonicalize(player_id)) if canonical is not None else player_id
                ),
                "touch_seconds": float(touch["touchTime"]),
                "num_dribbles": int(touch["numDribbles"]),
                "led_to_shot": float(bool(touch["ledToShot"])),
                "shooter_minutesPlayedBefore": np.nan if _is_missing(played) else float(played),
            })
    return pd.DataFrame(rows, columns=list(TOUCH_BASE_COLUMNS))


def attach_touch_measures(
    touch_panel: pd.DataFrame,
    events: Mapping[int, Mapping[str, list]],
    frames_by_game: Mapping[int, Mapping[int, dict]],
    hoop_xy: ArrayLike,
    canonical: CanonicalizationResult | None = None,
) -> pd.DataFrame:
    """Return a copy of ``touch_panel`` with the scenario stage touch measures added.

    ``touch_panel`` has one row per touch and at least
    :data:`REQUIRED_TOUCH_COLUMNS`: the output of :func:`touch_base_panel`,
    or the permutation stage touch panel (``build_tracking_panels()["touch_panel"]``
    or its saved CSV). ``playerId`` must be the raw (tracking) player id.
    ``events`` maps each ``gameId`` to that game's dynamic events
    (``ingest.loading.load_dynamic_events``); ``touches``, ``chances``,
    ``shots``, ``closeouts``, ``picks``, ``drives`` and ``isolations`` are
    read. ``frames_by_game`` maps each ``gameId`` to ``{frameIdx: tracking
    frame}`` (``permutation.tracking._load_event_frames``) and must hold each
    touch's start frame for the tracking measures; a game without frames gets
    missing tracking measures. ``hoop_xy`` is the event-table hoop from
    :func:`scenarios.geometry.fit_hoop` (see :func:`fit_event_hoop`). When
    ``canonical`` is given, every ``playerId`` must canonicalize to the row's
    ``canonical_player_id``.

    Rows, their order and the index are unchanged; the module docstring
    defines the added columns :data:`TOUCH_MEASURE_COLUMNS` and
    :data:`TOUCH_CONTEXT_COLUMNS`. ``reference_frame`` is added when absent.
    When the panel has permutation stage's ``tracking_defender_distance_start``, it
    must equal ``touch_defender_distance`` (same missing values, differences
    of at most 1e-9 ft).

    Raises ``ValueError`` on missing columns, a repeated touch, a game absent
    from ``events``, a touch absent from its game's ``touches`` or whose
    ``chanceId``, ``playerId`` or start frame disagrees with that record, a
    ``reference_frame`` other than the touch start, a player id that
    disagrees with ``canonical_player_id``, a touch with more than one shot or
    a shot by another player, or a permutation stage distance that disagrees.
    """
    missing = [c for c in REQUIRED_TOUCH_COLUMNS if c not in touch_panel.columns]
    if missing:
        raise ValueError(f"attach_touch_measures needs touch panel columns {missing}.")
    n_rows = len(touch_panel)
    games = touch_panel["gameId"].to_numpy(dtype=np.int64)
    touch_ids = [str(t) for t in touch_panel["touchId"].tolist()]
    chance_ids = [str(c) for c in touch_panel["chanceId"].tolist()]
    players = touch_panel["playerId"].to_numpy(dtype=np.int64)
    starts = touch_panel["touch_startFrame"].to_numpy(dtype=np.int64)

    keys = pd.Series([f"{g}::{t}" for g, t in zip(games.tolist(), touch_ids)])
    if keys.duplicated().any():
        raise ValueError(
            f"Touches repeat in the touch panel: {sorted(keys[keys.duplicated()].unique())[:5]}"
        )
    absent = sorted(set(games.tolist()) - {int(g) for g in events})
    if absent:
        raise ValueError(f"No dynamic events were given for games {absent}.")
    if "reference_frame" in touch_panel.columns:
        reference = touch_panel["reference_frame"].to_numpy(dtype=np.int64)
        if not np.array_equal(reference, starts):
            raise ValueError("reference_frame differs from touch_startFrame on the touch panel.")
    if canonical is not None:
        check_canonical_ids(
            touch_panel, players, canonical,
            entity="touches", id_column="touchId", raw_id="playerId",
        )
    hoop = np.asarray(hoop_xy, dtype=float)

    lookups = {g: _GameLookup(events[g]) for g in set(games.tolist())}
    numeric = TOUCH_MEASURE_COLUMNS + tuple(
        c for c in TOUCH_CONTEXT_COLUMNS
        if c not in ("tracking_frame_available", "tracking_missing_reason")
    )
    values = {name: np.full(n_rows, np.nan) for name in numeric}
    frame_available = np.zeros(n_rows, dtype=bool)
    missing_reason = np.full(n_rows, None, dtype=object)
    disagreements: list[str] = []

    for i in range(n_rows):
        game, touch_id, player = int(games[i]), touch_ids[i], int(players[i])
        lookup = lookups[game]
        touch = lookup.touches.get(touch_id)
        if touch is None:
            raise ValueError(f"Touch {touch_id} is not in the touches of game {game}.")
        if (
            str(touch["chanceId"]) != chance_ids[i]
            or int(touch["playerId"]) != player
            or int(touch["startFrame"]) != int(starts[i])
        ):
            disagreements.append(touch_id)
            continue
        chance = lookup.chances.get(touch["chanceId"])

        frame = frames_by_game.get(game, {}).get(int(starts[i]))
        frame_available[i] = bool(frame)
        if not frame:
            missing_reason[i] = "no_frame"
        elif not chance:
            missing_reason[i] = "no_chance"
        else:
            defenders = chance["defPlayerIds"]
            nearest, _ = _nearest_defender_distance(frame, player, defenders)
            if nearest is not None:
                values["touch_defender_distance"][i] = nearest
            values["n_def_within_6ft_start"][i] = count_defenders_within(frame, player, defenders)
            distances = defender_distances(frame, player, defenders)
            if distances is None:
                missing_reason[i] = _unmeasured_reason(frame, player, defenders)
            elif len(distances) >= 2:
                values["second_def_dist_start"][i] = float(np.sort(distances)[1])

        location = _location(touch.get("location"))
        if location is not None and is_frontcourt(location):
            values["catch_dist_to_hoop"][i] = float(dist_to_hoop(location, hoop))

        closeouts = lookup.closeouts.get(touch_id, [])
        values["faced_closeout"][i] = float(bool(closeouts))
        closeout_distances = [
            float(c["touchDistance"]) for c in closeouts if _is_finite(c.get("touchDistance"))
        ]
        if closeout_distances:
            values["closeout_touch_dist"][i] = max(closeout_distances)

        picks = lookup.picks.get(touch_id, [])
        values["has_pick"][i] = _any3(_same_player(p.get("ballhandlerId"), player) for p in picks)
        values["aggressive_pick_coverage"][i] = _any3(aggressive_pick_flag(p, player) for p in picks)

        drives = lookup.drives.get(touch_id, [])
        values["has_drive"][i] = float(bool(drives))
        values["kickout_drive"][i] = _any3(kickout_flag(d) for d in drives)
        values["has_isolation"][i] = float(bool(lookup.isolations.get(touch_id)))

        values["passed_out"][i] = passed_out_flag(touch.get("outcomes"), touch.get("ledToShot"))

        shot = lookup.shots.get(touch_id)
        if shot is not None:
            if not _same_player(shot.get("shooterId"), player):
                raise ValueError(
                    f"Shot {shot.get('id')} on touch {touch_id} has shooter "
                    f"{shot.get('shooterId')}, not the touch's player {player}."
                )
            if _is_finite(shot.get("releaseTime")):
                values["release_time"][i] = float(shot["releaseTime"])

        if chance is not None and _is_finite(chance.get("qualityIndex")):
            quality = float(chance["qualityIndex"])
            values["chance_qualityIndex"][i] = quality
            values["chance_usable"][i] = float(quality >= USABLE_QUALITY_INDEX_MIN)

    if disagreements:
        raise ValueError(
            f"{len(disagreements)} touch panel rows disagree with their touches record on "
            f"chanceId, playerId or startFrame (first: {disagreements[:5]})."
        )
    _check_missing_reasons(values, missing_reason)

    out = touch_panel.copy()
    if "reference_frame" not in out.columns:
        out["reference_frame"] = starts
    for name in TOUCH_MEASURE_COLUMNS:
        out[name] = values[name]
    for name in TOUCH_CONTEXT_COLUMNS:
        if name == "tracking_frame_available":
            out[name] = frame_available
        elif name == "tracking_missing_reason":
            out[name] = pd.Series(missing_reason, index=out.index, dtype=object)
        else:
            out[name] = values[name]
    if PERMUTATION_DISTANCE_COLUMN in touch_panel.columns:
        _check_permutation_distance(values["touch_defender_distance"], touch_panel[PERMUTATION_DISTANCE_COLUMN])
    # the joins must never add or drop a touch.
    if len(out) != n_rows or not out.index.equals(touch_panel.index):
        raise RuntimeError(f"The touch joins changed the panel from {n_rows} rows to {len(out)}.")
    return out


def action_join_summary(events: Mapping[int, Mapping[str, list]]) -> pd.DataFrame:
    """How the action tables join to touches, summed over the games in ``events``.

    One row per table in :data:`JOINED_ACTION_TABLES` with the columns
    ``records``; ``linked`` (records whose ``touchId`` is a touch of the
    game); ``no_touch_id``; ``unknown_touch_id`` (a ``touchId`` that is not a
    touch of the game); ``touches_linked`` (distinct touches with a record);
    ``touches_with_several`` (touches with two or more records, which the
    per-touch summary collapses); and ``handler_not_touch_player`` (linked
    records whose ``ballhandlerId`` is not the touch's player).
    """
    rows = []
    for table in JOINED_ACTION_TABLES:
        counts = Counter({"records": 0, "linked": 0, "no_touch_id": 0, "unknown_touch_id": 0,
                          "touches_linked": 0, "touches_with_several": 0,
                          "handler_not_touch_player": 0})
        for game_id in sorted(int(g) for g in events):
            touches = {t["id"]: t for t in events[game_id]["touches"]}
            per_touch: Counter = Counter()
            for record in events[game_id][table]:
                counts["records"] += 1
                touch_id = record.get("touchId")
                if _is_missing(touch_id):
                    counts["no_touch_id"] += 1
                    continue
                touch = touches.get(touch_id)
                if touch is None:
                    counts["unknown_touch_id"] += 1
                    continue
                counts["linked"] += 1
                per_touch[touch_id] += 1
                if _same_player(record.get("ballhandlerId"), touch["playerId"]) is not True:
                    counts["handler_not_touch_player"] += 1
            counts["touches_linked"] += len(per_touch)
            counts["touches_with_several"] += sum(1 for n in per_touch.values() if n > 1)
        rows.append({"table": table, **counts})
    return pd.DataFrame(rows)


def fit_event_hoop(events: Mapping[int, Mapping[str, list]]) -> tuple[np.ndarray, float]:
    """:func:`scenarios.geometry.fit_hoop` on the shots of every game in ``events``.

    Uses each shot's event-table ``location`` and ``distance``; a shot without
    either enters as NaN and is skipped by the fit. Returns
    ``(hoop_xy, median_abs_residual)``.
    """
    locations, distances = [], []
    for game_id in sorted(int(g) for g in events):
        for shot in events[game_id]["shots"]:
            location = _location(shot.get("location"))
            locations.append(location if location is not None else (np.nan, np.nan))
            distance = shot.get("distance")
            distances.append(float(distance) if _is_finite(distance) else np.nan)
    return fit_hoop(
        np.asarray(locations, dtype=float).reshape(-1, 2), np.asarray(distances, dtype=float)
    )


def load_touch_inputs(
    game_ids: Iterable[int],
    tracking_dir: str | None = None,
    events_dir: str | None = None,
) -> tuple[dict[int, dict], dict[int, dict[int, dict]], CanonicalizationResult]:
    """Dynamic events, touch start frames and the player-id canonicalization for ``game_ids``.

    Dynamic events are found beside each tracking payload or under
    ``events_dir`` (default ``Data/data/matches``), as in
    ``permutation.tracking.build_tracking_panels``. Only the touches' start frames
    are parsed from each payload; a game without a payload gets no frames.
    Returns ``(events, frames_by_game, canonical)``.
    """
    events_root = events_dir or MATCHES_DIR
    tracking_files = discover_tracking_files(tracking_dir)
    events: dict[int, dict] = {}
    frames_by_game: dict[int, dict[int, dict]] = {}
    for game_id in sorted({int(g) for g in game_ids}):
        tracking_path = tracking_files.get(game_id)
        # Without a tracking payload, look for the events in the game's own folder.
        anchor = tracking_path or os.path.join(events_root, str(game_id), f"{game_id}{TRACKING_SUFFIX}")
        events[game_id] = load_dynamic_events(_find_dynamic_events_path(game_id, anchor, events_root))
        start_frames = {int(t["startFrame"]) for t in events[game_id]["touches"]}
        frames_by_game[game_id] = _load_event_frames(tracking_path, start_frames) if tracking_path else {}
    aliases_path = discover_paths([events_root]).reference_files.get("player_id_aliases")
    canonical = build_canonicalization(load_player_id_aliases(aliases_path))
    return events, frames_by_game, canonical


def attach_touch_controls(
    touch_panel: pd.DataFrame, shots: ShotTable, anomaly: str = "q"
) -> pd.DataFrame:
    """Add the shot-history controls and both anomaly definitions to touch rows.

    ``touch_panel`` needs ``gameId``, ``canonical_player_id``,
    ``reference_frame`` and ``possessionId``; ``shots`` is a
    ``permutation.permutation.ShotTable`` of the hotness dataset.
    ``permutation.tracking.attach_shot_context`` adds ``group``, ``k``,
    ``prior_shots``, ``follow_up_same_possession`` and the control
    ``player_prior_fg_pct`` (missing for a player without a shot in the game,
    whose rows also have no tier). ``scenarios.anomaly.attach_anomaly`` then
    adds each definition in ``ANOMALY_DEFINITIONS`` with the suffix
    ``"_<definition>"`` (``z_q``, ``tier_q``, ... and ``z_season``,
    ``tier_season``, ...), the naming of ``scenarios.coverage``. Each row sees
    only the player's shots released before its touch start, so the shot
    taken on a touch is never part of that touch's anomaly.

    ``anomaly`` names the active definition, which is also copied into the
    unsuffixed columns ``z``, ``tier``, ``n_prior``, ``prior_makes`` and
    ``prior_make_streak`` that the group predicates of :mod:`scenarios.spec`
    read: ``"q"`` (z_q, primary) or ``"season"`` (z_season, the Requirement
    12.1 sensitivity run), as in ``scenarios.opportunity.load_opportunity_panel``.

    The other columns come first, in their order, followed by
    :data:`TOUCH_HISTORY_COLUMNS` and :data:`TOUCH_ANOMALY_COLUMNS` (the
    active definition unsuffixed, then each definition with its suffix).
    Raises ``ValueError`` for an unknown ``anomaly``.
    """
    _check_anomaly(anomaly)
    out = attach_shot_context(touch_panel, shots)
    for definition, p_expected_col in ANOMALY_DEFINITIONS.items():
        out = attach_anomaly(out, shots, p_expected_col, suffix=f"_{definition}")
    active = out.loc[:, [f"{name}_{anomaly}" for name in ANOMALY_COLUMNS]].rename(
        columns={f"{name}_{anomaly}": name for name in ANOMALY_COLUMNS}
    )
    out = pd.concat([out.drop(columns=[c for c in ANOMALY_COLUMNS if c in out.columns]), active], axis=1)
    added = set(TOUCH_HISTORY_COLUMNS) | set(TOUCH_ANOMALY_COLUMNS)
    others = [c for c in out.columns if c not in added]
    return out.loc[:, others + list(TOUCH_HISTORY_COLUMNS) + list(TOUCH_ANOMALY_COLUMNS)]


def build_touch_panel(
    hotness: pd.DataFrame | str | os.PathLike | None = None,
    tracking_dir: str | None = None,
    events_dir: str | None = None,
    anomaly: str = "q",
) -> pd.DataFrame:
    """Build the scenario stage touch panel for every game in the hotness dataset.

    ``hotness`` is the hotness dataset or a path to it (default
    :data:`scenarios.shots.STAGE4_HOTNESS_CSV`). Loads the inputs with
    :func:`load_touch_inputs`, fits the hoop from the games' shots
    (:func:`fit_event_hoop`, which raises ``HoopFitError`` on a bad fit),
    builds :func:`touch_base_panel`, adds :func:`attach_touch_measures` and
    then :func:`attach_touch_controls` with a shot table of the hotness
    dataset. ``anomaly`` names the definition of the unsuffixed anomaly
    columns: ``"q"`` (z_q, primary) or ``"season"`` (z_season, the
    season-anomaly sensitivity run); both definitions are always present
    with their suffixes. An unknown ``anomaly`` raises ``ValueError`` before
    any data is loaded.

    Returns one row per touch (6,662 in the 10 games) with the columns
    :data:`TOUCH_PANEL_COLUMNS` in that order. Nothing is written to disk;
    :func:`write_touch_panel` writes the panel and its coverage summary.
    """
    _check_anomaly(anomaly)
    if hotness is None or isinstance(hotness, (str, os.PathLike)):
        hotness = pd.read_csv(HOTNESS_HOTNESS_CSV if hotness is None else hotness, low_memory=False)
    events, frames_by_game, canonical = load_touch_inputs(
        hotness["gameId"].unique().tolist(), tracking_dir, events_dir
    )
    hoop_xy, _ = fit_event_hoop(events)
    panel = attach_touch_measures(
        touch_base_panel(events, canonical), events, frames_by_game, hoop_xy, canonical
    )
    return attach_touch_controls(panel, ShotTable(hotness), anomaly)


def touch_panel_table(panel: pd.DataFrame) -> pd.DataFrame:
    """The touch panel in the layout of ``touch_panel.csv``.

    Returns a copy of ``panel`` with the columns :data:`TOUCH_PANEL_COLUMNS`
    in that order and the rows sorted by :data:`TOUCH_SORT_COLUMNS`
    (``gameId``, ``touch_startFrame``, ``touchId``) with a fresh index, so
    the same panel always gives the same table whatever its row order. For
    :func:`build_touch_panel` output the order is unchanged: games ascending
    and touches in event order, which is chronological in the 10 games.

    Raises ``ValueError`` when ``panel`` lacks a column of
    :data:`TOUCH_PANEL_COLUMNS`, has columns outside it, or repeats a touch
    (``gameId``, ``touchId``). Raises ``RuntimeError`` if
    :data:`TOUCH_PANEL_COLUMNS` does not cover the touch columns of
    ``scenarios.spec.PANEL_COLUMNS`` and the anomaly columns
    ``scenarios.anomaly.ANOMALY_COLUMNS``.
    """
    model_columns = (*PANEL_COLUMNS[TOUCH_PANEL], *ANOMALY_COLUMNS)
    unlisted = [c for c in model_columns if c not in TOUCH_PANEL_COLUMNS]
    if unlisted:
        raise RuntimeError(f"TOUCH_PANEL_COLUMNS lacks the model columns {unlisted}.")
    missing = [c for c in TOUCH_PANEL_COLUMNS if c not in panel.columns]
    if missing:
        raise ValueError(f"The touch panel lacks columns {missing}.")
    extra = [c for c in panel.columns if c not in TOUCH_PANEL_COLUMNS]
    if extra:
        raise ValueError(f"The touch panel has columns outside TOUCH_PANEL_COLUMNS: {extra}.")
    repeated = panel.duplicated(["gameId", "touchId"])
    if repeated.any():
        raise ValueError(
            f"Touches repeat in the touch panel: {panel.loc[repeated, 'touchId'].tolist()[:5]}."
        )
    table = panel.loc[:, list(TOUCH_PANEL_COLUMNS)]
    table = table.sort_values(list(TOUCH_SORT_COLUMNS), kind="mergesort")
    return table.reset_index(drop=True)


def touch_coverage(panel: pd.DataFrame) -> pd.DataFrame:
    """Coverage summary of the touch measures: the rows of ``touch_coverage.csv``.

    ``panel`` needs :data:`TOUCH_MEASURE_COLUMNS`, ``chance_usable`` and
    ``tracking_missing_reason`` (the output of :func:`attach_touch_measures`).
    One row per measure, in :data:`TOUCH_MEASURE_COLUMNS` order, and
    population, in :data:`COVERAGE_POPULATIONS` order; columns
    :data:`TOUCH_COVERAGE_COLUMNS`:

    ``measure``
        The panel column.
    ``source``
        ``tracking`` (:data:`TOUCH_TRACKING_MEASURES`, read from the tracking
        frame at the touch start) or ``event`` (from the event tables).
    ``kind``
        ``flag`` (0/1), ``count`` or ``continuous``.
    ``registered``
        True when the column is a touch-panel outcome of
        ``scenarios.spec.MEASURE_REGISTRY``; the others are descriptive.
    ``population``
        ``all`` touches, or ``usable``: touches whose chance has
        ``qualityIndex >= 3`` (``chance_usable == 1``).
    ``primary``
        True on the population a primary-run fit uses: usable-chance touches
        for tracking measures (``Measure.tracking``) and all
        touches for event measures.
    ``n_touches``, ``n_nonnull``, ``share_nonnull``
        Touches in the population, those with a value, and their share.
    ``mean``, ``min``, ``max``
        Over the touches with a value (for a flag, ``mean`` is the share of
        1s); missing when no touch has a value.
    ``n_ones``
        Flags only: touches with value 1.
    ``threshold``, ``n_above_threshold``
        Data checks (:data:`COVERAGE_THRESHOLDS`): the number of values above
        :data:`HALF_COURT_DIST_FT` (40.75 ft, the fitted hoop's distance to
        the half-court line) for ``catch_dist_to_hoop``, and above
        :data:`SHOT_CLOCK_SECONDS` (24 s) for ``release_time``. Backcourt
        touches have no ``catch_dist_to_hoop``, so the count is the
        frontcourt touches near the half-court line at the sidelines; a
        release time longer than a full shot clock means the touch started
        in dead time. Missing for the other measures.
    ``missing_reasons``
        Tracking measures only: ``reason=count`` pairs, joined by ``"; "`` in
        :data:`TRACKING_MISSING_REASONS` order, for the touches without a
        value, from ``tracking_missing_reason``. ``second_def_dist_start``
        adds :data:`ONE_DEFENDER_REASON` for touches whose frame holds a
        single listed defender. Reasons with no touch are left out; empty
        when nothing is missing and for event measures.

    Raises ``ValueError`` for a missing column, a flag with a value other
    than 0 or 1, or a missing tracking value with no recorded reason (except
    the single-defender case). Raises ``RuntimeError`` if a registered
    measure's ``Measure.tracking`` disagrees with
    :data:`TOUCH_TRACKING_MEASURES`.
    """
    needed = (*TOUCH_MEASURE_COLUMNS, "chance_usable", "tracking_missing_reason")
    missing = [c for c in needed if c not in panel.columns]
    if missing:
        raise ValueError(f"touch_coverage needs touch panel columns {missing}.")
    usable = panel["chance_usable"].to_numpy(dtype=float, na_value=np.nan) == 1.0
    members = {"all": np.ones(len(panel), dtype=bool), "usable": usable}
    reasons = panel["tracking_missing_reason"].to_numpy(dtype=object, na_value=None)

    rows = []
    for measure in TOUCH_MEASURE_COLUMNS:
        values = panel[measure].to_numpy(dtype=float, na_value=np.nan)
        tracking = measure in TOUCH_TRACKING_MEASURES
        registered = measure in MEASURE_REGISTRY and MEASURE_REGISTRY[measure].panel == TOUCH_PANEL
        if registered and MEASURE_REGISTRY[measure].tracking != tracking:
            raise RuntimeError(
                f"scenarios.spec marks {measure!r} tracking={MEASURE_REGISTRY[measure].tracking}, "
                f"but TOUCH_TRACKING_MEASURES says {tracking}."
            )
        if measure in TOUCH_FLAG_MEASURES:
            kind = "flag"
            known = values[~np.isnan(values)]
            if not np.isin(known, (0.0, 1.0)).all():
                raise ValueError(f"Flag {measure!r} holds values other than 0 and 1.")
        else:
            kind = "count" if measure in TOUCH_COUNT_MEASURES else "continuous"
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
                "n_touches": int(member.sum()),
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
    table = pd.DataFrame(rows, columns=list(TOUCH_COVERAGE_COLUMNS))
    for column in ("n_ones", "n_above_threshold"):
        table[column] = table[column].astype("Int64")
    return table


def touch_tier_rows(panel: pd.DataFrame) -> pd.DataFrame:
    """``tier_coverage.csv`` rows of the touch panel for every anomaly definition.

    Counts the suffixed columns (``tier_q``/``n_prior_q``, ``tier_season``/
    ``n_prior_season``) that :func:`attach_touch_controls` attached, with
    ``scenarios.coverage.tier_counts`` under the panel name ``"touch"``. They
    equal ``scenarios.coverage.anomaly_tier_rows`` on the touch panel with the
    same shot table, without attaching the anomaly again.
    """
    return pd.concat(
        [
            tier_counts(
                panel, TOUCH_PANEL, definition,
                tier_col=f"tier_{definition}", n_prior_col=f"n_prior_{definition}",
            )
            for definition in ANOMALY_DEFINITIONS
        ],
        ignore_index=True,
    )


def write_touch_panel(
    output_dir: str | os.PathLike = OUTPUT_DIR,
    panel: pd.DataFrame | None = None,
) -> dict[str, str]:
    """Write the touch panel, its coverage summary and its tier coverage rows.

    ``panel`` defaults to :func:`build_touch_panel` (z_q active). Writes into
    ``output_dir`` (default ``output/scenarios/``, created when missing):

    ``touch_panel.csv``
        :func:`touch_panel_table` of the panel.
    ``touch_coverage.csv``
        :func:`touch_coverage` of the panel.
    ``tier_coverage.csv``
        The panel's :func:`touch_tier_rows`, written with
        ``scenarios.coverage.update_tier_coverage``: earlier ``touch`` rows are
        replaced and other panels' rows kept.

    The three tables are built first, and the tier coverage file, whose
    update checks the existing file, is written before the other two, so a
    failed check writes nothing. Writing the same panel again gives the same
    bytes. Returns the paths written, keyed ``"touch_panel"``,
    ``"touch_coverage"`` and ``"tier_coverage"``.
    """
    if panel is None:
        panel = build_touch_panel()
    table = touch_panel_table(panel)
    coverage = touch_coverage(table)
    tiers = touch_tier_rows(table)
    output_dir = os.fspath(output_dir)
    paths = {
        "touch_panel": os.path.join(output_dir, TOUCH_PANEL_FILE),
        "touch_coverage": os.path.join(output_dir, TOUCH_COVERAGE_FILE),
        "tier_coverage": os.path.join(output_dir, os.path.basename(TIER_COVERAGE_CSV)),
    }
    os.makedirs(output_dir, exist_ok=True)
    update_tier_coverage(paths["tier_coverage"], tiers)
    table.to_csv(paths["touch_panel"], index=False)
    coverage.to_csv(paths["touch_coverage"], index=False)
    return paths


class _GameLookup:
    """One game's touches, chances, shots and action records keyed for the touch joins."""

    def __init__(self, game_events: Mapping[str, list]):
        self.touches = {t["id"]: t for t in game_events["touches"]}
        self.chances = {c["id"]: c for c in game_events["chances"]}
        self.closeouts = _by_touch(game_events["closeouts"])
        self.picks = _by_touch(game_events["picks"])
        self.drives = _by_touch(game_events["drives"])
        self.isolations = _by_touch(game_events["isolations"])
        self.shots: dict[str, dict] = {}
        for shot_touch, shots in _by_touch(game_events["shots"]).items():
            if len(shots) > 1:
                raise ValueError(
                    f"Touch {shot_touch} has {len(shots)} shots "
                    f"({[s.get('id') for s in shots]}); a touch ends with at most one shot."
                )
            self.shots[shot_touch] = shots[0]


def _by_touch(records: Iterable[Mapping[str, Any]]) -> dict[str, list]:
    """Records grouped by ``touchId``; records without one are left out."""
    grouped: dict[str, list] = {}
    for record in records:
        touch_id = record.get("touchId")
        if not _is_missing(touch_id):
            grouped.setdefault(touch_id, []).append(record)
    return grouped


def _check_anomaly(anomaly: str) -> None:
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(
            f"Unknown anomaly definition {anomaly!r}; expected one of {list(ANOMALY_DEFINITIONS)}."
        )


def _missing_reason_text(measure: str, reasons: np.ndarray) -> str:
    """``reason=count`` pairs for the touches on which tracking ``measure`` has no value.

    ``reasons`` holds their ``tracking_missing_reason`` (None when not recorded).
    """
    counts: Counter = Counter()
    for reason in reasons:
        if reason is None:
            if measure != "second_def_dist_start":
                raise ValueError(
                    f"{measure} is missing on a touch without a tracking_missing_reason."
                )
            reason = ONE_DEFENDER_REASON
        counts[reason] += 1
    order = TRACKING_MISSING_REASONS + (ONE_DEFENDER_REASON,)
    unknown = sorted(set(counts) - set(order))
    if unknown:
        raise ValueError(f"Unknown tracking_missing_reason values {unknown}; expected {list(order)}.")
    return "; ".join(f"{reason}={counts[reason]}" for reason in order if counts[reason])


def _unmeasured_reason(frame: Mapping[str, Any], player_id: int, defender_ids: Iterable[int]) -> str:
    """Why no defender distance was measured in a loaded frame of a known chance."""
    if _frame_player(frame, int(player_id)) is None:
        return "player_absent"
    if not list(defender_ids):
        return "no_defenders_listed"
    return "no_defender_in_frame"


def _check_missing_reasons(values: Mapping[str, np.ndarray], missing_reason: np.ndarray) -> None:
    """``tracking_missing_reason`` must be set exactly where the nearest-defender measures are missing."""
    recorded = np.array([reason is not None for reason in missing_reason], dtype=bool)
    for name in ("touch_defender_distance", "n_def_within_6ft_start"):
        unmeasured = np.isnan(values[name])
        if not np.array_equal(unmeasured, recorded):
            raise RuntimeError(
                f"{name} is missing on {int(unmeasured.sum())} touches but a tracking missing "
                f"reason is recorded on {int(recorded.sum())}; the two must coincide."
            )


def _check_permutation_distance(ours: np.ndarray, permutation: pd.Series) -> None:
    theirs = pd.to_numeric(permutation, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    same_missing = np.array_equal(np.isnan(ours), np.isnan(theirs))
    both = np.isfinite(ours) & np.isfinite(theirs)
    gap = float(np.abs(ours[both] - theirs[both]).max()) if both.any() else 0.0
    if not same_missing or gap > _DISTANCE_TOLERANCE:
        raise ValueError(
            f"touch_defender_distance disagrees with the panel's {PERMUTATION_DISTANCE_COLUMN} "
            f"(same missing pattern: {same_missing}; largest difference {gap:.3g} ft)."
        )


def _location(value: Any) -> Optional[tuple[float, float]]:
    """An event ``[x, y]`` as floats, or None when it is missing or malformed."""
    if _is_missing(value) or isinstance(value, str):
        return None
    try:
        x, y = value
    except (TypeError, ValueError):
        return None
    if not (_is_finite(x) and _is_finite(y)):
        return None
    return float(x), float(y)


def _same_player(value: Any, player_id: int) -> Optional[bool]:
    """Whether a record's player id is ``player_id``; None when the id is missing."""
    if _is_missing(value):
        return None
    return int(value) == int(player_id)


def _and3(a: Optional[bool], b: Optional[bool]) -> Optional[bool]:
    if a is False or b is False:
        return False
    if a is True and b is True:
        return True
    return None


def _any3(flags: Iterable[Optional[bool]]) -> float:
    """1.0 if any flag is True, 0.0 if all are False (or there are none), NaN otherwise."""
    flags = list(flags)
    if any(flag is True for flag in flags):
        return 1.0
    if all(flag is False for flag in flags):
        return 0.0
    return np.nan


def _is_true(value: Any) -> bool:
    if _is_missing(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "1.0"}
    return bool(value)


def _is_finite(value: Any) -> bool:
    if value is None or isinstance(value, (bool, np.bool_, str)):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False

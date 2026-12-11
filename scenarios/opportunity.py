"""Opportunity panel and its derived panels for the scenario stage.

The opportunity panel is the population for every ball-access and off-ball
defense outcome. The player-possession and person-second panels are derived
from it (see "Player-possession panel" and "Person-second panel" below). It has one row per (chance, offensive player) for every
``chance_players`` record with ``offense = true``, including players who never
touched the ball during the chance. The roster comes
from ``chance_players`` only; disagreements with ``chances.offPlayerIds`` are
reported by :func:`reconcile_offplayers`, never resolved.
Field meanings follow the SkillCorner data dictionary
(``opendata-basketball/docs/data_dictionary/chance_players.md``, ``chances.md``,
``touches.md`` and ``passes.md``) and ``opendata-basketball/docs/KNOWN_ISSUES.md``.

Panel columns
-------------
:func:`build_opportunity_panel` returns :data:`OPPORTUNITY_COLUMNS`:

``gameId``, ``chanceId``, ``possessionId``, ``period``
    The row's game and chance, and the chance's possession and period.
``playerId``
    The player's raw SkillCorner id from ``chance_players``. Touches, passes,
    matchups, tracking frames and ``chances.offPlayerIds`` use this id, and a
    player keeps one id within a game, so events are matched on it.
``canonical_player_id``
    Alias-aware id (``ingest.canonicalize``): 9 players have two raw ids
    across games. The anomaly and the player effect use this id.
``minutesPlayedBefore``, ``startMatchupId``, ``endMatchupId``
    From the ``chance_players`` record: minutes played entering the chance,
    and the raw id of the player's assigned matchup at the start and end of
    the chance from the rotation (NaN when the chance has no rotation).
``chance_startType``, ``transition``, ``qualityIndex``, ``frontcourtFrame``
    The chance's ``startType``, ``transition``, ``qualityIndex`` (0 lowest to
    5 highest) and ``frontcourtFrame`` (first frame with the ball possessed in
    the frontcourt; NaN when the chance has none).
``usable``
    ``qualityIndex >= 3`` (:data:`USABLE_MIN_QUALITY`), the usable-chance
    definition. The vendor ``usable`` flag has the same definition; a chance
    whose flag disagrees with its quality index raises ``ValueError``. Without
    a quality index the vendor flag is used, and a chance with neither is not
    usable.
``reference_frame``, ``chance_endFrame``
    The chance's ``startFrame`` and ``endFrame``. The anomaly is read from the
    player's shots released strictly before ``reference_frame``.
``quarter_third``
    ``permutation.tracking.quarter_third`` of the chance's period and start game
    clock, as on the permutation stage chance panel.
``touch_count``, ``any_touch``, ``first_touch_frame``
    The player's touches in the chance (``touches.chanceId`` is the chance and
    ``touches.playerId`` the player): their number, 1 when
    there is at least one and 0 otherwise, and the earliest
    touch ``startFrame`` (NaN without a touch, or when a touch has no start
    frame).
``passes_received``
    Completed passes in the chance (``passes.chanceId``) whose ``receiverId``
    is the player, with self-passes (``passerId == receiverId``) excluded.
   ``receiverId`` is
    set only on completed passes. ``toReceiverId`` holds the intercepting
    defender, not the intended receiver, and is not used.

Anomaly and follow-up columns
-----------------------------
:func:`attach_opportunity_anomaly` adds:

``follow_up_same_possession``
    The permutation stage's flag from ``permutation.tracking.attach_shot_context`` given the
    row's real ``possessionId``: 1.0 when the player's most recent shot before
    the chance start was in the chance's possession, else 0.0 (also 0.0 when
    the player has no earlier shot in the game).
``group``, ``k``, ``z``, ``tier``, ``n_prior``, ``prior_makes``, ``prior_make_streak``
    :func:`scenarios.anomaly.attach_anomaly` at ``reference_frame``
   : ``k`` counts the player's shots with
    ``startFrame < reference_frame`` (the shots table's ``startFrame`` is the
    release frame), so a shot released during the chance is not seen. A player
    with no shot in the game has ``group = -1`` and ``n_prior = 0``; a row
    with fewer than 3 prior shots has no tier. The default anomaly is z_q
    (``p_primary``); ``p_expected_col`` and ``suffix`` select z_season.

Every column is a property of the observed timeline. Under the
within-player-game permutation only the anomaly columns are recomputed (from
``group`` and ``k``); the others are slot attributes and stay fixed.

Counts in the 10 games
----------------------
10,270 rows on 2,054 of the 2,055 chances: ``chance-178442-4-150`` has no
``chance_players`` records (and an empty ``offPlayerIds``), so it has no
rows. 5,045 rows (49%) have no touch.

A touch or pass is matched to a row through its own ``chanceId`` and player
id, so a touch by, or a pass to, a player outside the chance's offensive
roster matches no row. ``touch_count`` sums to 6,634 of the 6,662 touches.
Of the 28 others, 18 are by a player on the chance's defensive roster (their
``offTeamId`` is the chance's defensive team), 6 are on the roster-less
chance and 4 are by a teammate missing from the roster. ``passes_received``
sums to 4,517 of the 4,538 completed passes that are not self-passes (4,629
completed passes less 91 self-passes). Of the 21 others, 15 go to a player on
the chance's defensive roster, 5 are on the roster-less chance and 1 goes to
a teammate missing from the roster. The permutation stage's ``complete_passes_received``
also counted the 86 self-passes made by a player on the roster.

Timing
------
A touch can start before its chance's ``startFrame``: on an inbound after a
dead ball (``DEFOB``) or a made free throw (``FTM``) the inbounder's touch,
and often the receiver's, starts before the chance does. ``first_touch_frame``
is below ``reference_frame`` on 1,125 rows of 730 chances (722 of the rows on
``DEFOB`` chances and 254 on ``FTM`` chances; median lead 1.1 s), and above
``chance_endFrame`` on 8 rows. A time-to-first-touch clock that starts at the
chance start has to place such a touch in its first bin.

Reconciliation with offPlayerIds
--------------------------------
:func:`reconcile_offplayers` compares, for every chance of the ``chances``
tables, the chance's roster (the raw ``playerId`` of its panel rows) with its
``offPlayerIds`` (the raw ids of the offensive players on court during the
chance; ``chances.md``). It returns one row per issue and changes neither the
panel nor the events. The issues (:data:`RECONCILIATION_ISSUES`):

``missing_from_offPlayerIds``
    The player has a panel row in the chance but is not in ``offPlayerIds``.
``missing_from_chance_players``
    The player is in ``offPlayerIds`` but has no panel row in the chance.
``duplicate_in_offPlayerIds``
    The player is listed more than once in ``offPlayerIds``.
``chance_without_roster``
    The chance has no panel rows (no ``offense = true`` ``chance_players``
    record).
``empty_offPlayerIds``, ``missing_offPlayerIds``
    The chance's ``offPlayerIds`` is an empty list, or is absent or null.

The first three (:data:`PLAYER_ISSUES`) concern one player. The last three
(:data:`CHANCE_ISSUES`) concern the whole chance and have no player; the
player rows they imply are listed as well, so every player in one roster but
not the other has a row.

Report columns (:data:`RECONCILIATION_COLUMNS`):

``issue``
    One of :data:`RECONCILIATION_ISSUES`.
``gameId``, ``chanceId``, ``possessionId``
    The chance, and its possession as given by the ``chances`` record.
``playerId``, ``canonical_player_id``
    The player's raw id and, where it can be resolved, canonical id. Missing
    on chance rows.
``in_chance_players``, ``in_off_player_ids``
    Whether the player has a panel row in the chance, and whether
    ``offPlayerIds`` lists the player. Missing on chance rows.
``n_chance_players``, ``n_off_player_ids``
    The chance's panel rows and ``offPlayerIds`` entries (missing when
    ``offPlayerIds`` is missing).

:func:`write_opportunity_reconciliation` writes
``output/scenarios/opportunity_reconciliation.csv`` with the columns
:data:`RECONCILIATION_CSV_COLUMNS`: the report columns plus ``row_type`` and
``count``. The file starts with ``summary`` rows whose ``issue`` and ``count``
give the chances checked (``chances_checked``), the chances with at least one
issue (``chances_with_issues``) and the rows of each issue, zeros included
(:func:`reconciliation_summary`). One ``detail`` row per report row follows,
with ``count`` blank; on summary rows the other columns are blank. The
summary rows are always written, so the file keeps its layout when nothing
disagrees.

In the 10 games all 2,055 chances are checked and the two rosters agree on
every player: the 10,270 panel rows match the 10,270 ``offPlayerIds`` entries.
The one chance reported is ``chance-178442-4-150``, with
``chance_without_roster`` and ``empty_offPlayerIds``.

Player-possession panel
-----------------------
:func:`build_player_possession_panel` gives one row per (possession, player)
for every player with an opportunity row in at least one of the possession's
chances, identified by :data:`PLAYER_POSSESSION_KEYS`. Its
columns are :data:`PLAYER_POSSESSION_COLUMNS`:

``gameId``, ``possessionId``, ``playerId``, ``canonical_player_id``
    The possession and the player, as on the opportunity panel.
``period``, ``quarter_third``, ``chance_startType``, ``transition``, ``minutesPlayedBefore``
    Controls from the player's first chance of the possession, the one that
    starts first (ties keep the opportunity panel's order).
``reference_frame``
    The possession's ``startFrame`` from the ``possessions`` table
    (``possessions.md``). The anomaly is read from the player's shots
    released before it.
``first_chanceId``, ``first_chance_startFrame``
    The player's first chance of the possession and its start frame.
``n_chances``, ``n_possession_chances``
    The possession's chances the player has an opportunity row in, and all
    of the possession's chances in the ``chances`` table.
``touch_count``, ``touches_per_100_poss``
    The sum of the player's ``touch_count`` over those chances. Both columns
    hold the same count: ``touches_per_100_poss`` is the outcome column of
    the measure of that name, a count per on-court
    possession, and the factor 100 is applied only when reporting
    (``scenarios.spec``).
``teammate_usage``, ``n_usage_teammates``, ``n_teammates`` (:data:`POSSESSION_LINEUP_COLUMNS`)
    Only when the opportunity panel has them (the off-ball panel of
    ``scenarios.offball``): the values of the player's first chance of the
    possession, the rule of the other controls. ``teammate_usage`` is the
    lineup control of the mechanism diagnostic's after-lineup-control column
    for the ``touches_per_100_poss`` access measure.

The panel has no ``follow_up_same_possession``: at a possession start the
player's previous shot is always in an earlier possession, so the flag would
always be 0. ``scenarios.anomaly.attach_anomaly`` adds ``group``, ``k`` and the
anomaly (:func:`load_player_possession_panel`).

In the 10 games the panel has 7,928 rows on 1,563 of the 1,564 possessions:
the possession of the roster-less ``chance-178442-4-150`` has no other chance
and so no rows. 380 possessions have more than one chance (295 two, 65 three,
14 four, 6 five), and 1,820 rows sum over two or more chances.
``touch_count`` sums to 6,634, the opportunity panel's total. Every
possession starts on its first chance's ``startFrame``. A player's first
chance starts after the possession start on 113 rows, the players who came
on during the possession (24.8 to 151 s later, median 44.6 s), and 226 rows
miss at least one of the possession's chances. 1,485 possessions have 5
players, 48 have 6, 25 have 7 and 5 have 8. The player's shots before the
possession start are those before the player's first chance of it on every
row, so the possession anomaly equals that chance's.

Person-second panel
-------------------
:func:`build_person_second_panel` turns each opportunity row (a
player-chance) into 1-second bins, the discrete-time panel of the
time-to-first-touch hazard. Event frames count
at 25 per second (:data:`FRAMES_PER_SECOND`; ``opendata-basketball/docs/PRIMER.md``). With
the clock starting at frame ``c``, bin ``b`` holds frames ``c + 25 b`` to
``c + 25 b + 24``.

* A player with a touch (``any_touch = 1``) is at risk up to and including
  the bin of the first touch, ``floor((first_touch_frame - c) / 25)``.
  ``first_touch_hazard`` is 1 in that bin and 0 in the bins before it.
* A player without a touch is censored at the chance end: bins 0 to
  ``floor((chance_endFrame - c) / 25)``, the bin holding the end frame, all 0.
  The player-chance is kept.
* A first touch before the clock start falls in bin 0, and one after the
  chance end falls in the last bin, ``floor((chance_endFrame - c) / 25)``. So
  every player-chance with ``any_touch = 1`` has exactly one event bin, every
  other one has none, and the events add up to the ``any_touch`` total.
* A chance that ends at or before the clock start gives each of its
  player-chances a single bin, bin 0, holding the event when the player
  touched the ball. These player-chances are kept and counted
  (:func:`person_second_summary`).
* ``time_bin`` is ``bin_index`` capped at :data:`TIME_BIN_CAP` (24): levels
  0 to 23 are single seconds and level 24 pools every second from 24 s on.
  The cap is the 24-second FIBA shot clock, a fixed value rather than one
  read from the data; few player-chances are still at risk past it. It is
  pre-registered as ``scenarios.spec.HAZARD_TIME_BIN_CAP``, rendered in
  SCENARIO_SPEC.md and covered by the spec hash; :data:`TIME_BIN_CAP` is an
  alias of it.

A bin row is identified by :data:`PERSON_SECOND_KEYS` (the player-chance and
``bin_index``). It repeats its player-chance's
:data:`PERSON_SECOND_PARENT_COLUMNS` and whichever
:data:`PERSON_SECOND_OPTIONAL_COLUMNS` the opportunity panel has
(``follow_up_same_possession``, ``group``, ``k`` and the anomaly at the chance
start), followed by :data:`PERSON_SECOND_BIN_COLUMNS`:

``clock_start_frame``
    The clock start ``c``: the chance ``startFrame``, or its
    ``frontcourtFrame`` on the frontcourt clock.
``bin_index``
    The bin ``b``, 0 to the last bin, uncapped.
``time_bin``
    ``min(bin_index, time_bin_cap)``, the hazard's time factor.
``first_touch_hazard``
    1 in the bin holding the player's first touch of the chance, else 0.

The bins of a player-chance therefore share its anomaly, ``group`` and ``k``,
and ``reference_frame`` stays the chance start on either clock. Under
permutation the anomaly is rebuilt from ``group`` and ``k``, as on the
opportunity panel.

The frontcourt clock (``clock="frontcourt"``, the frontcourt-clock
sensitivity) starts at the chance's ``frontcourtFrame`` and leaves out the
player-chances of chances without one. The first touch is the same touch as
on the chance-start clock, so a first touch before the frontcourt frame (for
example by the player who brought the ball up) falls in bin 0.

Counts in the 10 games, chance-start clock: 78,388 rows from the 10,270
player-chances, with 5,225 events, one per ``any_touch = 1`` row, and 5,045
censored player-chances. 1,125 first touches before the chance start fall in
bin 0 and 8 after the chance end in the last bin. 40 player-chances on 8
chances end at or before their start (25 on 5 chances that end on their start
frame, 15 on 3 that end before it, by up to 92.5 s) and have one bin each.
``time_bin`` 0 has 10,270 rows and 2,171 events, ``time_bin`` 23 has 225 rows
and 5 events, and the pooled level 24 has 1,598 rows (1,423 of them from
seconds 25 to 140) and 17 events. On the frontcourt clock 145 chances (725
player-chances) have no ``frontcourtFrame``. The panel has 46,265 rows and
5,015 events, and 3,004 of these first touches come before the frontcourt
frame.
"""
from __future__ import annotations

import os
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from ingest.canonicalize import CanonicalizationResult, build_canonicalization
from ingest.config import MATCHES_DIR, discover_paths
from ingest.loading import load_dynamic_events, load_player_id_aliases
from permutation.analysis import prepare_permutation_data
from permutation.permutation import ShotTable
from permutation.tracking import (
    TRACKING_SUFFIX,
    _find_dynamic_events_path,
    attach_shot_context,
    quarter_third,
)

from ._shared import check_canonical_ids, is_missing
from .anomaly import ANOMALY_COLUMNS, ANOMALY_DEFINITIONS, PANEL_KEYS, attach_anomaly
from .coverage import OUTPUT_DIR
from .shots import HOTNESS_HOTNESS_CSV
from .spec import HAZARD_TIME_BIN_CAP, LINEUP_CONTROL

# Usable chance: qualityIndex >= 3 (chances.md).
USABLE_MIN_QUALITY = 3
# A row is identified by its game, chance and raw player id.
OPPORTUNITY_KEYS: tuple[str, ...] = ("gameId", "chanceId", "playerId")
FOLLOW_UP_COLUMN = "follow_up_same_possession"

OPPORTUNITY_COLUMNS: tuple[str, ...] = (
    "gameId", "chanceId", "possessionId", "period", "playerId", "canonical_player_id",
    "minutesPlayedBefore", "startMatchupId", "endMatchupId",
    "chance_startType", "transition", "qualityIndex", "usable", "frontcourtFrame",
    "reference_frame", "chance_endFrame", "quarter_third",
    "touch_count", "any_touch", "first_touch_frame", "passes_received",
)
# Event tables read per game.
REQUIRED_TABLES: tuple[str, ...] = ("chances", "chance_players", "touches", "passes")

# Reconciliation of the roster with chances.offPlayerIds.
OPPORTUNITY_RECONCILIATION_CSV = os.path.join(OUTPUT_DIR, "opportunity_reconciliation.csv")
# Issues of one player in one chance.
PLAYER_ISSUES: tuple[str, ...] = (
    "missing_from_offPlayerIds", "missing_from_chance_players", "duplicate_in_offPlayerIds",
)
# Issues of a whole chance; their report rows have no player.
CHANCE_ISSUES: tuple[str, ...] = ("chance_without_roster", "empty_offPlayerIds", "missing_offPlayerIds")
RECONCILIATION_ISSUES: tuple[str, ...] = PLAYER_ISSUES + CHANCE_ISSUES
RECONCILIATION_COLUMNS: tuple[str, ...] = (
    "issue", "gameId", "chanceId", "possessionId", "playerId", "canonical_player_id",
    "in_chance_players", "in_off_player_ids", "n_chance_players", "n_off_player_ids",
)
# Summary entries before the per-issue counts.
RECONCILIATION_TOTALS: tuple[str, ...] = ("chances_checked", "chances_with_issues")
SUMMARY_ROW = "summary"
DETAIL_ROW = "detail"
RECONCILIATION_CSV_COLUMNS: tuple[str, ...] = (
    "row_type", "issue", "count", "gameId", "chanceId", "possessionId", "playerId",
    "canonical_player_id", "in_chance_players", "in_off_player_ids", "n_chance_players",
    "n_off_player_ids",
)

# Player-possession panel: one row per (possession, player).
PLAYER_POSSESSION_KEYS: tuple[str, ...] = ("gameId", "possessionId", "playerId")
# Controls taken from the player's first chance of the possession.
POSSESSION_FIRST_CHANCE_COLUMNS: tuple[str, ...] = (
    "period", "quarter_third", "chance_startType", "transition", "minutesPlayedBefore",
)
PLAYER_POSSESSION_COLUMNS: tuple[str, ...] = (
    "gameId", "possessionId", "playerId", "canonical_player_id",
    *POSSESSION_FIRST_CHANCE_COLUMNS,
    "reference_frame", "first_chanceId", "first_chance_startFrame",
    "n_chances", "n_possession_chances", "touch_count", "touches_per_100_poss",
)
# Lineup columns of scenarios.offball, carried from the player's first chance of
# the possession when the opportunity panel has them, after
# PLAYER_POSSESSION_COLUMNS. The mechanism diagnostic adds teammate_usage to the
# touches_per_100_poss access contrast.
POSSESSION_LINEUP_COLUMNS: tuple[str, ...] = (
    LINEUP_CONTROL, "n_usage_teammates", "n_teammates",
)

# Person-second panel: one row per (player-chance, 1-second bin).
# Event frames count at 25 per second (opendata-basketball/docs/PRIMER.md, "Frame rate").
FRAMES_PER_SECOND = 25
# time_bin pools every second from this one on: the 24-second FIBA shot clock.
# Pre-registered in scenarios.spec (HAZARD_TIME_BIN_CAP) so the spec hash covers
# it; TIME_BIN_CAP is the alias the rest of the scenario stage reads.
TIME_BIN_CAP = HAZARD_TIME_BIN_CAP
# Clock starts: the chance start (primary) or its frontcourtFrame.
CHANCE_START_CLOCK = "chance_start"
FRONTCOURT_CLOCK = "frontcourt"
PERSON_SECOND_CLOCKS: tuple[str, ...] = (CHANCE_START_CLOCK, FRONTCOURT_CLOCK)
# A bin row is identified by its player-chance and bin.
PERSON_SECOND_KEYS: tuple[str, ...] = (*OPPORTUNITY_KEYS, "bin_index")
# Opportunity columns every bin row repeats from its player-chance.
PERSON_SECOND_PARENT_COLUMNS: tuple[str, ...] = (
    "gameId", "chanceId", "possessionId", "period", "playerId", "canonical_player_id",
    "minutesPlayedBefore", "chance_startType", "transition", "qualityIndex", "usable",
    "frontcourtFrame", "reference_frame", "chance_endFrame", "quarter_third",
    "any_touch", "first_touch_frame",
)
# Suffixes of the anomaly columns: unsuffixed (load_opportunity_panel) and the
# per-definition suffixes of scenarios.coverage.anomaly_tier_rows.
ANOMALY_SUFFIXES: tuple[str, ...] = ("",) + tuple(f"_{name}" for name in ANOMALY_DEFINITIONS)
# Opportunity columns repeated on the bin rows when the opportunity panel has them.
PERSON_SECOND_OPTIONAL_COLUMNS: tuple[str, ...] = (FOLLOW_UP_COLUMN, "group", "k") + tuple(
    f"{name}{suffix}" for suffix in ANOMALY_SUFFIXES for name in ANOMALY_COLUMNS
)
# Columns added after the repeated opportunity columns.
PERSON_SECOND_BIN_COLUMNS: tuple[str, ...] = (
    "clock_start_frame", "bin_index", "time_bin", "first_touch_hazard",
)
# Keys of person_second_summary, in order.
PERSON_SECOND_SUMMARY_KEYS: tuple[str, ...] = (
    "opportunity_rows", "player_chances", "dropped_player_chances", "dropped_chances",
    "rows", "events", "touched_player_chances", "censored_player_chances",
    "first_touch_before_clock", "first_touch_after_end", "end_not_after_clock",
    "end_before_clock", "rows_at_cap", "rows_beyond_cap", "events_at_cap",
)

_INT_COLUMNS = (
    "gameId", "period", "playerId", "canonical_player_id", "reference_frame",
    "chance_endFrame", "touch_count", "any_touch", "passes_received",
)
_FLOAT_COLUMNS = (
    "minutesPlayedBefore", "startMatchupId", "endMatchupId", "frontcourtFrame",
    "first_touch_frame",
)
_TRUE_TEXT = frozenset({"true", "1", "1.0"})
_FALSE_TEXT = frozenset({"false", "0", "0.0"})
_EXAMPLES = 5

# Panel columns read by the reconciliation, and the dtypes of its report and CSV.
_RECONCILE_COLUMNS = ("gameId", "chanceId", "playerId", "canonical_player_id")
_REPORT_DTYPES = {
    "gameId": "int64", "playerId": "Int64", "canonical_player_id": "Int64",
    "in_chance_players": "boolean", "in_off_player_ids": "boolean",
    "n_chance_players": "int64", "n_off_player_ids": "Int64",
}
# Summary rows leave the chance columns blank, so they are nullable in the CSV.
_CSV_DTYPES = {**_REPORT_DTYPES, "count": "Int64", "gameId": "Int64", "n_chance_players": "Int64"}


def completed_pass_receiver(pass_record: Mapping[str, Any]) -> int | None:
    """Raw id of the player credited with receiving a pass, or None.

    A pass counts when it is complete (``complete`` true) and has a
    ``receiverId`` that differs from its ``passerId``. A pass whose passer
    equals its receiver is marking noise (KNOWN_ISSUES.md: 91 in the 10 games)
    and is not counted. ``toReceiverId`` is never read: it holds the
    intercepting defender of a turned-over pass.
    """
    if _flag(pass_record.get("complete"), "passes.complete") is not True:
        return None
    receiver = pass_record.get("receiverId")
    if _missing(receiver):
        return None
    receiver = int(receiver)
    passer = pass_record.get("passerId")
    if not _missing(passer) and int(passer) == receiver:
        return None
    return receiver


def build_opportunity_panel(
    events: Mapping[int, Mapping[str, list]],
    canonical: CanonicalizationResult | None = None,
) -> pd.DataFrame:
    """One row per (chance, offensive player) for every ``offense = true`` record.

    ``events`` maps each ``gameId`` to that game's dynamic events
    (``ingest.loading.load_dynamic_events``); the ``chances``,
    ``chance_players``, ``touches`` and ``passes`` tables are read.
    ``canonical`` maps raw player ids to canonical ids; None keeps the raw id.

    Every ``chance_players`` record with ``offense`` true gives exactly one
    row, whether or not the player touched the ball;
    no other source adds or removes rows. Rows follow ``gameId`` and then the
    order of the game's ``chance_players`` records, with a fresh index. The
    columns are :data:`OPPORTUNITY_COLUMNS`, described in the module
    docstring; the anomaly is added by :func:`attach_opportunity_anomaly`.

    Required fields: ``chanceId``, ``playerId`` and ``offense`` on
    ``chance_players``; ``id``, ``possessionId``, ``period``, ``startFrame``
    and ``endFrame`` on ``chances``; ``chanceId`` and ``playerId`` on
    ``touches``; ``chanceId`` on completed passes. Other fields may be absent
    and then give missing values.

    Raises ``ValueError`` when a game lacks one of the tables, an offensive
    record, a touch, a completed pass or a chance with offensive records lacks
    a required field, an offensive record names a chance the game does not
    have, the same (chance, player) has two offensive records, a flag cannot
    be read as a boolean, or a chance's ``usable`` flag disagrees with its
    quality index.
    """
    rows: list[dict[str, Any]] = []
    for game_id, game in sorted(events.items(), key=lambda item: int(item[0])):
        rows.extend(_game_rows(int(game_id), game, canonical))
    panel = pd.DataFrame(rows, columns=list(OPPORTUNITY_COLUMNS))
    for column in _INT_COLUMNS:
        panel[column] = panel[column].astype(np.int64)
    for column in _FLOAT_COLUMNS:
        panel[column] = panel[column].astype(float)
    panel["usable"] = panel["usable"].astype(bool)
    panel["qualityIndex"] = pd.to_numeric(panel["qualityIndex"])
    return panel


def attach_opportunity_anomaly(
    panel: pd.DataFrame,
    shots: ShotTable,
    p_expected_col: str = "p_primary",
    suffix: str = "",
) -> pd.DataFrame:
    """Add the follow-up flag and the anomaly from the player's shots before the chance start.

    ``panel`` needs ``gameId``, ``canonical_player_id``, ``reference_frame``
    and ``possessionId``, as built by :func:`build_opportunity_panel`.
    ``shots`` is the hotness stage shot table (:func:`load_shot_table`).

    Adds ``follow_up_same_possession`` (The permutation stage's definition, computed by
    ``permutation.tracking.attach_shot_context`` with the row's ``possessionId``)
    and then the output of ``scenarios.anomaly.attach_anomaly(panel, shots,
    p_expected_col, suffix)``: ``group``, ``k`` and ``z``, ``tier``,
    ``n_prior``, ``prior_makes``, ``prior_make_streak`` with ``suffix``
    appended. ``p_expected_col="p_primary"`` gives z_q (the
    primary definition) and ``"zone_ability_fg_pct"`` z_season; see
    ``scenarios.anomaly.ANOMALY_DEFINITIONS``. Calling it again with another
    definition and a suffix adds that definition beside the first.

    Returns a copy; rows, their order and the index are unchanged.
    """
    needed = [*PANEL_KEYS, "possessionId"]
    missing = [column for column in needed if column not in panel.columns]
    if missing:
        raise ValueError(f"attach_opportunity_anomaly needs panel columns {missing}.")
    context = attach_shot_context(panel.loc[:, needed], shots)
    out = panel.copy()
    out[FOLLOW_UP_COLUMN] = context[FOLLOW_UP_COLUMN].to_numpy(dtype=float)
    return attach_anomaly(out, shots, p_expected_col, suffix)


def load_game_events(
    game_ids: Iterable[int], events_dir: str | None = None
) -> dict[int, dict]:
    """Dynamic events of each game, keyed by ``gameId`` in ascending order.

    Each game's ``{gameId}_dynamic_events.json`` is looked for in
    ``events_dir/{gameId}/`` and then directly in ``events_dir`` (default
    ``Data/data/matches``), as ``scenarios.shots.build_shot_panel`` does for a
    game without a tracking payload.
    """
    root = events_dir or MATCHES_DIR
    events: dict[int, dict] = {}
    for game_id in sorted({int(g) for g in game_ids}):
        anchor = os.path.join(root, str(game_id), f"{game_id}{TRACKING_SUFFIX}")
        events[game_id] = load_dynamic_events(_find_dynamic_events_path(game_id, anchor, root))
    return events


def load_canonicalization(events_dir: str | None = None) -> CanonicalizationResult:
    """Player-id canonicalization from ``player_id_aliases.csv``, found as ``build_shot_panel`` finds it."""
    root = events_dir or MATCHES_DIR
    aliases_path = discover_paths([root]).reference_files.get("player_id_aliases")
    return build_canonicalization(load_player_id_aliases(aliases_path))


def load_shot_table(
    hotness: pd.DataFrame | str | os.PathLike | None = None,
) -> ShotTable:
    """Hotness stage shot table as the permutation stage inference builds it.

    ``hotness`` is the hotness dataset or a path to it (default
    ``scenarios.shots.STAGE4_HOTNESS_CSV``). Returns
    ``ShotTable(prepare_permutation_data(hotness))``, as in
    ``permutation.tracking.run_tracking_inference``.
    """
    hotness = _read_hotness(hotness)
    # The dataset has 241 columns, many of them strings that pandas stores one
    # block per column, so every column prepare_stage45_data adds triggers
    # pandas' fragmentation warning. The warning concerns speed only.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        return ShotTable(prepare_permutation_data(hotness))


def load_opportunity_panel(
    hotness: pd.DataFrame | str | os.PathLike | None = None,
    events_dir: str | None = None,
    anomaly: str = "q",
) -> pd.DataFrame:
    """Build the opportunity panel of every game in the hotness dataset, anomaly attached.

    Loads each game's dynamic events (:func:`load_game_events`) and the
    player-id canonicalization (:func:`load_canonicalization`), builds the
    panel with :func:`build_opportunity_panel` and adds the follow-up flag and
    the anomaly with :func:`attach_opportunity_anomaly`. ``anomaly`` names the
    definition of the unsuffixed anomaly columns: ``"q"`` (z_q from
    ``p_primary``, primary) or ``"season"`` (z_season from
    ``zone_ability_fg_pct``, the season-anomaly sensitivity run). Nothing is
    written to disk.
    """
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(
            f"Unknown anomaly definition {anomaly!r}; expected one of {list(ANOMALY_DEFINITIONS)}."
        )
    hotness = _read_hotness(hotness)
    events = load_game_events(hotness["gameId"].unique().tolist(), events_dir)
    panel = build_opportunity_panel(events, load_canonicalization(events_dir))
    return attach_opportunity_anomaly(panel, load_shot_table(hotness), ANOMALY_DEFINITIONS[anomaly])


def reconcile_offplayers(
    opportunity: pd.DataFrame,
    events: Mapping[int, Mapping[str, list]],
    *,
    canonical: CanonicalizationResult | None = None,
) -> pd.DataFrame:
    """Players in a chance's roster or in its ``offPlayerIds`` but not in both.

    ``opportunity`` is the panel of :func:`build_opportunity_panel`; only its
    ``gameId``, ``chanceId``, ``playerId`` and ``canonical_player_id`` columns
    are read. ``events`` holds the dynamic events the panel was built from,
    keyed by ``gameId``; only their ``chances`` tables are read. Every chance
    of every game in ``events`` is checked: the raw ``playerId`` of its panel
    rows (its ``offense = true`` ``chance_players`` records) against the raw
    ids in its ``offPlayerIds``. Pass the whole panel: a chance whose rows
    were filtered out is reported as ``chance_without_roster``.

    Returns one row per issue with the columns :data:`RECONCILIATION_COLUMNS`
    (see "Reconciliation with offPlayerIds" in the module docstring). Rows are
    sorted by ``gameId`` and ``chanceId``, then chance rows before player
    rows, then ``playerId`` and the order of :data:`RECONCILIATION_ISSUES`,
    with a fresh index. The frame is empty when every chance has panel rows
    and an ``offPlayerIds`` that lists exactly its players, each once.
    Mismatches are reported, never resolved:
    ``opportunity`` and ``events`` are not modified.

    ``canonical`` gives the canonical id of every reported player and must
    agree with the panel's ``canonical_player_id``. Without it, a player with
    a panel row in the chance gets that row's canonical id, and a player
    listed only in ``offPlayerIds`` gets the one the panel gives the same raw
    id elsewhere, or a missing value when the panel gives none or several.

    Raises ``ValueError`` when a panel column is missing; a panel row lacks
    its game, chance or player, repeats a (game, chance, player), or names a
    game or chance that ``events`` lacks; a game has no ``chances`` table; a
    chance has no ``id`` or appears twice; an ``offPlayerIds`` is not a list
    of integer ids; or ``canonical`` disagrees with the panel.
    """
    return _reconcile(opportunity, events, canonical)[0]


def reconciliation_summary(
    opportunity: pd.DataFrame, events: Mapping[int, Mapping[str, list]]
) -> dict[str, int]:
    """Counts of the :func:`reconcile_offplayers` report.

    Keys, in order: ``chances_checked`` (the chances of the ``chances``
    tables), ``chances_with_issues`` (chances with at least one report row),
    then each label of :data:`RECONCILIATION_ISSUES` with its number of
    report rows, zeros included. Arguments and errors are those of
    :func:`reconcile_offplayers`.
    """
    return _reconciliation_summary(*_reconcile(opportunity, events, None))


def write_opportunity_reconciliation(
    path: str | os.PathLike = OPPORTUNITY_RECONCILIATION_CSV,
    opportunity: pd.DataFrame | None = None,
    events: Mapping[int, Mapping[str, list]] | None = None,
    *,
    canonical: CanonicalizationResult | None = None,
) -> pd.DataFrame:
    """Write the reconciliation summary and report to ``path`` as CSV.

    ``path`` defaults to :data:`OPPORTUNITY_RECONCILIATION_CSV`. Pass
    ``opportunity`` and ``events`` together, as for
    :func:`reconcile_offplayers`, which also receives ``canonical``. With both
    None the 10 tracked games are reconciled: the dynamic events of the games
    in the hotness dataset (:func:`load_game_events`) and their panel,
    built with ``canonical``, by default :func:`load_canonicalization`.

    The table has the columns :data:`RECONCILIATION_CSV_COLUMNS`: the
    ``summary`` rows of :func:`reconciliation_summary`, then one ``detail``
    row per report row (see the module docstring). The summary rows are always
    written, so the file has the same layout when nothing disagrees, and the
    same inputs give the same file. Missing parent directories are created.
    Returns the table as written.

    To write ``output/scenarios/opportunity_reconciliation.csv`` for the 10 games::

        python -c "from scenarios.opportunity import write_opportunity_reconciliation; write_opportunity_reconciliation()"
    """
    if (opportunity is None) != (events is None):
        raise ValueError(
            "Pass opportunity and events together, or neither to reconcile the 10 tracked games."
        )
    if opportunity is None:
        game_ids = pd.read_csv(HOTNESS_HOTNESS_CSV, usecols=["gameId"])["gameId"].unique().tolist()
        events = load_game_events(game_ids)
        if canonical is None:
            canonical = load_canonicalization()
        opportunity = build_opportunity_panel(events, canonical)
    report, chances_checked = _reconcile(opportunity, events, canonical)
    table = _reconciliation_table(report, _reconciliation_summary(report, chances_checked))
    path = os.fspath(path)
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def build_player_possession_panel(
    opportunity: pd.DataFrame,
    events: Mapping[int, Mapping[str, list]],
) -> pd.DataFrame:
    """One row per (possession, player on court for any of its chances).

    ``opportunity`` is the panel of :func:`build_opportunity_panel`; only its
    ``gameId``, ``chanceId``, ``possessionId``, ``playerId``,
    ``canonical_player_id``, ``reference_frame``, ``touch_count`` and
    :data:`POSSESSION_FIRST_CHANCE_COLUMNS` columns are read, plus whichever
    :data:`POSSESSION_LINEUP_COLUMNS` it has (``teammate_usage``,
    ``n_usage_teammates`` and ``n_teammates`` of ``scenarios.offball``), which
    are carried from the player's first chance of the possession. Other
    columns (an attached anomaly among them) are not carried. ``events`` holds
    the dynamic events of the panel's games, keyed by ``gameId``; their
    ``possessions`` and ``chances`` tables are read.

    A player's rows in one possession (the possession's chances the player
    was on court for) give one row, so a possession with two chances still
    gives one row per player. ``touch_count`` is the sum of the player's
    ``touch_count`` over those chances and
    ``touches_per_100_poss`` holds the same per-possession count, the outcome
    of the ``touches_per_100_poss`` measure; the factor 100
    is applied only when reporting. ``reference_frame`` is the possession's
    ``startFrame`` and the controls come from the player's first chance of the
    possession. The columns are :data:`PLAYER_POSSESSION_COLUMNS`, then the
    lineup columns present, described under "Player-possession panel" in the
    module docstring. Rows are sorted
    by ``gameId``, possession start, ``possessionId`` and ``playerId``, with a
    fresh index.

    No anomaly is attached: ``scenarios.anomaly.attach_anomaly(panel, shots)``
    adds it from the player's shots before the possession start, with the
    ``group`` and ``k`` lookup, as :func:`load_player_possession_panel` does.

    Raises ``ValueError`` when a column is missing; a row lacks its game,
    chance, player, possession or chance start, or repeats a (game, chance,
    player); ``touch_count`` is not a non-negative whole number; a chance has
    two possessions or a raw player id two canonical ids; or a possession is
    missing from the ``possessions`` table, has no ``startFrame``, appears
    twice there, or starts after one of its chances.
    """
    caller = "build_player_possession_panel"
    lineup = [column for column in POSSESSION_LINEUP_COLUMNS if column in opportunity.columns]
    rows = _opportunity_columns(
        opportunity,
        (*OPPORTUNITY_KEYS, "possessionId", "canonical_player_id", "reference_frame",
         "touch_count", *POSSESSION_FIRST_CHANCE_COLUMNS, *lineup),
        caller,
    ).reset_index(drop=True)
    if rows["possessionId"].map(_missing).any():
        raise ValueError(f"{caller}: opportunity has rows without a possessionId.")
    touches = pd.to_numeric(rows["touch_count"]).to_numpy(dtype=float, na_value=np.nan)
    if np.isnan(touches).any() or (touches < 0).any() or (touches != np.floor(touches)).any():
        raise ValueError(f"{caller}: touch_count must hold non-negative whole numbers.")
    chance_start = _frame_numbers(rows["reference_frame"], f"{caller}: reference_frame")
    if np.isnan(chance_start).any():
        raise ValueError(f"{caller}: opportunity has rows without a reference_frame.")
    # Possessions are matched on their id as text, as permutation.tracking.attach_shot_context does.
    rows = rows.assign(
        gameId=rows["gameId"].astype(np.int64),
        touch_count=touches.astype(np.int64),
        reference_frame=chance_start.astype(np.int64),
        _possession=rows["possessionId"].astype(str),
    )
    split = rows.groupby(["gameId", "chanceId"], sort=False)["_possession"].transform("nunique") > 1
    if split.any():
        raise ValueError(
            f"{caller}: chances have rows in more than one possession, e.g. "
            f"{_first_example(rows, split, ['gameId', 'chanceId'])}."
        )
    aliases = rows.groupby(["gameId", "playerId"], sort=False)["canonical_player_id"].transform(
        lambda ids: ids.nunique(dropna=False)
    ) > 1
    if aliases.any():
        raise ValueError(
            f"{caller}: raw player ids have more than one canonical_player_id in a game, e.g. "
            f"{_first_example(rows, aliases, ['gameId', 'playerId'])}."
        )

    keys = ["gameId", "_possession", "playerId"]
    ordered = rows.sort_values([*keys, "reference_frame"], kind="mergesort")
    totals = ordered.groupby(keys, sort=False).agg(
        n_chances=("chanceId", "size"), touch_count=("touch_count", "sum")
    ).reset_index()
    first = ordered.drop_duplicates(keys, keep="first").drop(columns="touch_count").rename(
        columns={"chanceId": "first_chanceId", "reference_frame": "first_chance_startFrame"}
    )
    panel = first.merge(totals, on=keys, how="left", validate="one_to_one")

    starts = _possession_starts(events, rows["gameId"].unique().tolist())
    starts = starts.assign(_possession=starts["possessionId"].astype(str)).drop(columns="possessionId")
    panel = panel.merge(starts, on=["gameId", "_possession"], how="left", validate="many_to_one")
    possession = ["gameId", "possessionId"]
    unknown = panel["n_possession_chances"].isna()
    if unknown.any():
        raise ValueError(
            f"{caller}: {int(unknown.sum())} (possession, player) rows name a possession missing "
            f"from the possessions tables, e.g. {_first_example(panel, unknown, possession)}."
        )
    no_start = panel["reference_frame"].isna()
    if no_start.any():
        raise ValueError(
            f"{caller}: {int(no_start.sum())} (possession, player) rows have a possession without a "
            f"startFrame, e.g. {_first_example(panel, no_start, possession)}."
        )
    late = panel["reference_frame"].to_numpy(dtype=float) > panel["first_chance_startFrame"].to_numpy(dtype=float)
    if late.any():
        raise ValueError(
            f"{caller}: {int(late.sum())} (possession, player) rows have a possession that starts after "
            f"the player's first chance in it, e.g. {_first_example(panel, late, possession)}."
        )
    panel = panel.assign(touches_per_100_poss=panel["touch_count"])
    for column in ("gameId", "playerId", "canonical_player_id", "period", "reference_frame",
                   "first_chance_startFrame", "n_chances", "n_possession_chances",
                   "touch_count", "touches_per_100_poss"):
        panel[column] = panel[column].astype(np.int64)
    panel = panel.sort_values(["gameId", "reference_frame", "_possession", "playerId"], kind="mergesort")
    return panel.loc[:, [*PLAYER_POSSESSION_COLUMNS, *lineup]].reset_index(drop=True)


def build_person_second_panel(
    opportunity: pd.DataFrame,
    events: Mapping[int, Mapping[str, list]] | None = None,
    *,
    clock: str = CHANCE_START_CLOCK,
    time_bin_cap: int = TIME_BIN_CAP,
) -> pd.DataFrame:
    """Discrete-time first-touch hazard panel: one row per (player-chance, 1-second bin).

    ``opportunity`` is the panel of :func:`build_opportunity_panel`, usually
    with the follow-up flag and the anomaly of
    :func:`attach_opportunity_anomaly`. The columns
    :data:`PERSON_SECOND_PARENT_COLUMNS` are required; those of
    :data:`PERSON_SECOND_OPTIONAL_COLUMNS` (``follow_up_same_possession``,
    ``group``, ``k`` and the anomaly columns, unsuffixed or with a definition
    suffix) are carried when present. ``events``, when given, holds the
    dynamic events the panel was built from, keyed by ``gameId``: every row's
    ``reference_frame``, ``chance_endFrame`` and ``frontcourtFrame`` must then
    equal its chance's ``startFrame``, ``endFrame`` and ``frontcourtFrame`` in
    the ``chances`` table. The panel already carries these frames, so
    ``events`` serves only as that check.

    ``clock`` sets where each player-chance's clock starts:
    ``"chance_start"`` (the chance ``startFrame``, primary) or
    ``"frontcourt"`` (the chance ``frontcourtFrame``, the frontcourt-clock
    sensitivity; player-chances whose chance has no ``frontcourtFrame`` are
    left out, and :func:`person_second_summary` counts them).
    ``time_bin_cap`` is the last ``time_bin`` level (default
    :data:`TIME_BIN_CAP`, 24).

    Bin ``b`` of a player-chance holds frames ``clock + 25 b`` to
    ``clock + 25 b + 24`` (:data:`FRAMES_PER_SECOND`). The player is at risk
    from the clock start to the bin of the first touch, inclusive, and a
    player who never touched the ball is censored at the chance end: bins
    ``0`` to ``floor((chance_endFrame - clock) / 25)``, all with
    ``first_touch_hazard = 0``. Every
    player-chance has at least one bin, and none is dropped on the
    chance-start clock. See "Person-second panel" in the module docstring for
    the first touches outside the chance, the chances that do not end after
    they start, and the cap.

    Returns the parent columns, then the optional columns present, then
    :data:`PERSON_SECOND_BIN_COLUMNS`: ``clock_start_frame``, ``bin_index``
    (0, 1, ... uncapped), ``time_bin`` (``bin_index`` capped at
    ``time_bin_cap``, the hazard's time factor) and ``first_touch_hazard``
    (1 in the first-touch bin, else 0). Rows follow the opportunity rows'
    order and then ``bin_index``, with a fresh index. Each bin row repeats
    its player-chance's columns, so the bins of a player-chance share its
    anomaly, ``group`` and ``k``.

    Raises ``ValueError`` for an unknown ``clock``, a ``time_bin_cap`` that
    is not a non-negative integer, a missing column, a row without its game,
    chance, player or chance frames, a repeated (game, chance, player), a
    frame that is not a whole number, an ``any_touch`` other than 0 or 1, a
    touched row without a ``first_touch_frame`` (or an untouched row with
    one), or frames that disagree with ``events``.
    """
    caller = "build_person_second_panel"
    _check_clock(clock)
    cap = _check_time_bin_cap(time_bin_cap)
    optional = [column for column in PERSON_SECOND_OPTIONAL_COLUMNS if column in opportunity.columns]
    rows = _opportunity_columns(
        opportunity, (*PERSON_SECOND_PARENT_COLUMNS, *optional), caller
    ).reset_index(drop=True)

    start = _frame_numbers(rows["reference_frame"], f"{caller}: reference_frame")
    end = _frame_numbers(rows["chance_endFrame"], f"{caller}: chance_endFrame")
    if np.isnan(start).any() or np.isnan(end).any():
        raise ValueError(f"{caller}: opportunity has rows without a reference_frame or chance_endFrame.")
    frontcourt = _frame_numbers(rows["frontcourtFrame"], f"{caller}: frontcourtFrame")
    first = _frame_numbers(rows["first_touch_frame"], f"{caller}: first_touch_frame")
    any_touch = pd.to_numeric(rows["any_touch"]).to_numpy(dtype=float, na_value=np.nan)
    if not np.isin(any_touch, (0.0, 1.0)).all():
        raise ValueError(f"{caller}: any_touch must be 0 or 1 on every row.")
    touched = any_touch == 1.0
    unplaced = touched & np.isnan(first)
    if unplaced.any():
        raise ValueError(
            f"{caller}: {int(unplaced.sum())} rows with any_touch = 1 have no first_touch_frame "
            f"(a touch without a startFrame), so their first-touch bin is unknown, e.g. "
            f"{_first_example(rows, unplaced, OPPORTUNITY_KEYS)}."
        )
    stray = ~touched & ~np.isnan(first)
    if stray.any():
        raise ValueError(f"{caller}: {int(stray.sum())} rows with any_touch = 0 have a first_touch_frame.")
    if events is not None:
        _check_chance_frames(rows, start, end, frontcourt, events, caller)

    clock_start = start
    if clock == FRONTCOURT_CLOCK:
        kept = ~np.isnan(frontcourt)
        rows = rows.loc[kept].reset_index(drop=True)
        clock_start, end, first, touched = frontcourt[kept], end[kept], first[kept], touched[kept]

    # Last bin: the one holding the chance end frame; a single bin when the
    # chance does not end after the clock start.
    span = end - clock_start
    last_bin = np.where(span > 0, np.floor(span / FRAMES_PER_SECOND), 0.0).astype(np.int64)
    # The first touch's bin, moved into [0, last_bin] when the touch falls
    # before the clock start or after the chance end.
    offset = np.where(touched, first, clock_start) - clock_start
    touch_bin = np.clip(np.floor(offset / FRAMES_PER_SECOND), 0, last_bin).astype(np.int64)
    stop_bin = np.where(touched, touch_bin, last_bin)

    n_bins = stop_bin + 1
    parent = np.repeat(np.arange(len(rows), dtype=np.int64), n_bins)
    bin_index = np.arange(int(n_bins.sum()), dtype=np.int64) - np.repeat(np.cumsum(n_bins) - n_bins, n_bins)
    added = pd.DataFrame({
        "clock_start_frame": clock_start[parent].astype(np.int64),
        "bin_index": bin_index,
        "time_bin": np.minimum(bin_index, cap),
        "first_touch_hazard": (touched[parent] & (bin_index == stop_bin[parent])).astype(np.int64),
    })
    repeated_rows = rows.take(parent).reset_index(drop=True)
    return pd.concat([repeated_rows, added], axis=1)


def person_second_summary(
    opportunity: pd.DataFrame,
    person_second: pd.DataFrame,
    time_bin_cap: int = TIME_BIN_CAP,
) -> dict[str, int]:
    """Counts of a person-second panel built from ``opportunity``.

    ``person_second`` is the output of :func:`build_person_second_panel` for
    ``opportunity`` with this ``time_bin_cap``. Keys, in the order of
    :data:`PERSON_SECOND_SUMMARY_KEYS`:

    ``opportunity_rows``, ``player_chances``
        Rows of ``opportunity``, and player-chances of the panel.
    ``dropped_player_chances``, ``dropped_chances``
        Player-chances and chances of ``opportunity`` without bins: those
        without a ``frontcourtFrame`` on the frontcourt clock, else 0.
    ``rows``, ``events``
        Bin rows, and bins with ``first_touch_hazard = 1``.
    ``touched_player_chances``, ``censored_player_chances``
        Player-chances with ``any_touch`` 1 (each has exactly one event) and
        0 (censored at the chance end, no event).
    ``first_touch_before_clock``, ``first_touch_after_end``
        Touched player-chances whose first touch starts before the clock
        start (placed in bin 0) or after the chance end (placed in the last
        bin).
    ``end_not_after_clock``, ``end_before_clock``
        Player-chances whose chance ends at or before the clock start, and
        strictly before it; each has one bin.
    ``rows_at_cap``, ``rows_beyond_cap``, ``events_at_cap``
        Rows with ``time_bin == time_bin_cap`` (``bin_index >= time_bin_cap``),
        those of them with ``bin_index > time_bin_cap`` (the rows the cap pools
        into the last level), and the events among the rows at the cap.

    Raises ``ValueError`` when a column is missing or ``time_bin_cap`` is not
    a non-negative integer.
    """
    cap = _check_time_bin_cap(time_bin_cap)
    needed = (*OPPORTUNITY_KEYS, "any_touch", "first_touch_frame", "chance_endFrame",
              *PERSON_SECOND_BIN_COLUMNS)
    missing = [column for column in needed if column not in person_second.columns]
    if missing:
        raise ValueError(f"person_second_summary needs person-second columns {missing}.")
    absent = [column for column in ("gameId", "chanceId") if column not in opportunity.columns]
    if absent:
        raise ValueError(f"person_second_summary needs opportunity columns {absent}.")
    # Every player-chance has exactly one bin 0.
    heads = person_second.loc[person_second["bin_index"].to_numpy() == 0]
    touched = heads["any_touch"].to_numpy(dtype=float) == 1.0
    first = pd.to_numeric(heads["first_touch_frame"]).to_numpy(dtype=float, na_value=np.nan)
    clock = heads["clock_start_frame"].to_numpy(dtype=float)
    end = heads["chance_endFrame"].to_numpy(dtype=float)
    bin_index = person_second["bin_index"].to_numpy()
    event = person_second["first_touch_hazard"].to_numpy()
    at_cap = bin_index >= cap
    chance_keys = ["gameId", "chanceId"]
    summary = {
        "opportunity_rows": len(opportunity),
        "player_chances": len(heads),
        "dropped_player_chances": len(opportunity) - len(heads),
        "dropped_chances": len(opportunity.drop_duplicates(chance_keys))
        - len(heads.drop_duplicates(chance_keys)),
        "rows": len(person_second),
        "events": int(event.sum()),
        "touched_player_chances": int(touched.sum()),
        "censored_player_chances": int((~touched).sum()),
        "first_touch_before_clock": int((touched & (first < clock)).sum()),
        "first_touch_after_end": int((touched & (first > end)).sum()),
        "end_not_after_clock": int((end <= clock).sum()),
        "end_before_clock": int((end < clock).sum()),
        "rows_at_cap": int(at_cap.sum()),
        "rows_beyond_cap": int((bin_index > cap).sum()),
        "events_at_cap": int(event[at_cap].sum()),
    }
    return {key: int(summary[key]) for key in PERSON_SECOND_SUMMARY_KEYS}


def time_bin_counts(person_second: pd.DataFrame) -> pd.DataFrame:
    """Rows and events per ``time_bin`` level of a person-second panel.

    Columns ``time_bin``, ``rows`` (player-chances at risk in the bin) and
    ``events`` (first touches in the bin), sorted by ``time_bin``; levels
    without rows are absent.
    """
    missing = [c for c in ("time_bin", "first_touch_hazard") if c not in person_second.columns]
    if missing:
        raise ValueError(f"time_bin_counts needs person-second columns {missing}.")
    counts = person_second.groupby("time_bin", sort=True)["first_touch_hazard"].agg(["size", "sum"])
    counts = counts.rename(columns={"size": "rows", "sum": "events"}).reset_index()
    return counts.astype({"time_bin": np.int64, "rows": np.int64, "events": np.int64})


def load_player_possession_panel(
    hotness: pd.DataFrame | str | os.PathLike | None = None,
    events_dir: str | None = None,
    anomaly: str = "q",
) -> pd.DataFrame:
    """Build the player-possession panel of every game in the hotness dataset, anomaly attached.

    Loads the inputs as :func:`load_opportunity_panel` does, builds the
    opportunity panel and then :func:`build_player_possession_panel`, and
    adds ``group``, ``k`` and the anomaly columns with
    ``scenarios.anomaly.attach_anomaly`` from the player's shots before the
    possession start (``reference_frame``). ``anomaly`` names the definition:
    ``"q"`` (z_q, primary) or ``"season"`` (z_season). Nothing is written to
    disk.
    """
    _check_anomaly(anomaly)
    hotness = _read_hotness(hotness)
    events = load_game_events(hotness["gameId"].unique().tolist(), events_dir)
    opportunity = build_opportunity_panel(events, load_canonicalization(events_dir))
    panel = build_player_possession_panel(opportunity, events)
    return attach_anomaly(panel, load_shot_table(hotness), ANOMALY_DEFINITIONS[anomaly])


def load_person_second_panel(
    hotness: pd.DataFrame | str | os.PathLike | None = None,
    events_dir: str | None = None,
    anomaly: str = "q",
    *,
    clock: str = CHANCE_START_CLOCK,
    time_bin_cap: int = TIME_BIN_CAP,
) -> pd.DataFrame:
    """Build the person-second panel of every game in the hotness dataset.

    :func:`load_opportunity_panel` (with ``anomaly``) gives the opportunity
    panel with the follow-up flag and the anomaly at the chance start, and
    :func:`build_person_second_panel` (with ``clock`` and ``time_bin_cap``)
    expands it into 1-second bins that carry both. Nothing is written to
    disk. For the counts of :func:`person_second_summary`, build the two
    panels separately.
    """
    _check_anomaly(anomaly)
    _check_clock(clock)
    _check_time_bin_cap(time_bin_cap)
    opportunity = load_opportunity_panel(hotness, events_dir, anomaly)
    return build_person_second_panel(opportunity, clock=clock, time_bin_cap=time_bin_cap)


def _reconcile(
    opportunity: pd.DataFrame,
    events: Mapping[int, Mapping[str, list]],
    canonical: CanonicalizationResult | None,
) -> tuple[pd.DataFrame, int]:
    """The reconciliation report and the number of chances checked."""
    absent = [column for column in _RECONCILE_COLUMNS if column not in opportunity.columns]
    if absent:
        raise ValueError(f"reconcile_offplayers needs opportunity columns {absent}.")
    # A column selection is a new frame, so nothing below writes to the caller's panel.
    panel = opportunity.loc[:, list(_RECONCILE_COLUMNS)]
    keys = list(OPPORTUNITY_KEYS)
    if panel[keys].isna().to_numpy().any():
        raise ValueError("opportunity has rows without a gameId, chanceId or playerId.")
    repeated = panel.duplicated(keys)
    if repeated.any():
        raise ValueError(
            f"opportunity has {int(repeated.sum())} repeated (gameId, chanceId, playerId) rows, "
            f"e.g. {next(panel.loc[repeated, keys].itertuples(index=False, name=None))}."
        )
    if canonical is not None:
        check_canonical_ids(
            panel, panel["playerId"].to_numpy(), canonical,
            entity="opportunity rows", id_column="chanceId", raw_id="playerId",
        )
    games = {int(game_id): game for game_id, game in events.items()}
    unknown = sorted(set(panel["gameId"].astype(np.int64).tolist()) - set(games))
    if unknown:
        raise ValueError(f"opportunity has rows in games {unknown} that events does not have.")
    no_table = [game_id for game_id in sorted(games) if "chances" not in games[game_id]]
    if no_table:
        raise ValueError(f"Games {no_table}: the dynamic events have no chances table.")

    roster: dict[tuple[int, Any], dict[int, Any]] = defaultdict(dict)
    for game_id, chance_id, player, canonical_id in zip(
        *(panel[column].tolist() for column in _RECONCILE_COLUMNS)
    ):
        roster[(int(game_id), chance_id)][int(player)] = canonical_id
    resolve = _canonical_resolver(panel, canonical)

    rows: list[dict[str, Any]] = []
    checked: set[tuple[int, Any]] = set()
    for game_id in sorted(games):
        for chance in games[game_id]["chances"]:
            chance_id = chance.get("id")
            if is_missing(chance_id):
                raise ValueError(f"Game {game_id}: a chance has no id.")
            key = (game_id, chance_id)
            if key in checked:
                raise ValueError(f"Game {game_id}: chance {chance_id!r} appears more than once in chances.")
            checked.add(key)
            rows.extend(_chance_issue_rows(game_id, chance, roster.get(key, {}), resolve))
    orphans = [key for key in roster if key not in checked]
    if orphans:
        raise ValueError(
            f"{len(orphans)} chances with opportunity rows are missing from the chances tables, "
            f"e.g. {orphans[:_EXAMPLES]}."
        )
    return _sorted_report(rows), len(checked)


def _canonical_resolver(
    panel: pd.DataFrame, canonical: CanonicalizationResult | None
) -> Callable[[int], Any]:
    """Canonical id of a raw id listed in ``offPlayerIds`` without a panel row in the chance."""
    if canonical is not None:
        return lambda player: int(canonical.canonicalize(player))
    pairs = panel.loc[:, ["playerId", "canonical_player_id"]].drop_duplicates()
    single = pairs.loc[~pairs["playerId"].duplicated(keep=False)]
    known = dict(zip(single["playerId"].astype(np.int64).tolist(), single["canonical_player_id"].tolist()))
    return lambda player: known.get(player, pd.NA)


def _chance_issue_rows(
    game_id: int,
    chance: Mapping[str, Any],
    roster: Mapping[int, Any],
    resolve: Callable[[int], Any],
) -> list[dict[str, Any]]:
    """Report rows of one chance; ``roster`` maps each panel row's raw id to its canonical id."""
    chance_id = chance["id"]
    listed = _player_id_list(
        chance.get("offPlayerIds"), f"Game {game_id} chance {chance_id!r} offPlayerIds"
    )
    possession_id = chance.get("possessionId")
    shared = {
        "gameId": game_id,
        "chanceId": chance_id,
        "possessionId": None if is_missing(possession_id) else possession_id,
        "n_chance_players": len(roster),
        "n_off_player_ids": pd.NA if listed is None else len(listed),
    }
    rows: list[dict[str, Any]] = []

    def add(issue: str, player: Any = pd.NA, canonical_id: Any = pd.NA,
            in_roster: Any = pd.NA, in_listed: Any = pd.NA) -> None:
        rows.append({
            **shared, "issue": issue, "playerId": player, "canonical_player_id": canonical_id,
            "in_chance_players": in_roster, "in_off_player_ids": in_listed,
        })

    if not roster:
        add("chance_without_roster")
    if listed is None:
        add("missing_offPlayerIds")
    elif not listed:
        add("empty_offPlayerIds")
    entries = Counter(listed or ())
    for player in sorted(roster):
        if player not in entries:
            add("missing_from_offPlayerIds", player, roster[player], True, False)
    for player in sorted(entries):
        in_roster = player in roster
        canonical_id = roster[player] if in_roster else resolve(player)
        if not in_roster:
            add("missing_from_chance_players", player, canonical_id, False, True)
        if entries[player] > 1:
            add("duplicate_in_offPlayerIds", player, canonical_id, in_roster, True)
    return rows


def _player_id_list(value: Any, what: str) -> list[int] | None:
    """Raw player ids of a list field such as ``offPlayerIds``; None when the field is missing."""
    if is_missing(value):
        return None
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(f"{what}: expected a list of player ids, found {value!r}.")
    ids = []
    for item in value:
        integral = isinstance(item, (int, np.integer)) or (
            isinstance(item, (float, np.floating)) and float(item).is_integer()
        )
        if isinstance(item, (bool, np.bool_)) or not integral:
            raise ValueError(f"{what}: cannot read {item!r} as a player id.")
        ids.append(int(item))
    return ids


def _sorted_report(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Report rows as a frame ordered by chance, chance rows first, then player and issue."""
    report = pd.DataFrame(rows, columns=list(RECONCILIATION_COLUMNS)).astype(_REPORT_DTYPES)
    rank = {issue: position for position, issue in enumerate(RECONCILIATION_ISSUES)}
    keyed = report.assign(
        _player_row=report["playerId"].notna(),
        _player=report["playerId"].fillna(-1),
        _issue_rank=report["issue"].map(rank),
    )
    keyed = keyed.sort_values(["gameId", "chanceId", "_player_row", "_player", "_issue_rank"])
    return keyed.loc[:, list(RECONCILIATION_COLUMNS)].reset_index(drop=True)


def _reconciliation_summary(report: pd.DataFrame, chances_checked: int) -> dict[str, int]:
    """Chances checked, chances with an issue, and report rows per issue."""
    counts = report["issue"].value_counts()
    totals = (chances_checked, len(report.drop_duplicates(["gameId", "chanceId"])))
    summary = {name: int(total) for name, total in zip(RECONCILIATION_TOTALS, totals)}
    summary.update({issue: int(counts.get(issue, 0)) for issue in RECONCILIATION_ISSUES})
    return summary


def _reconciliation_table(report: pd.DataFrame, summary: Mapping[str, int]) -> pd.DataFrame:
    """The CSV table: one summary row per entry of ``summary``, then the report rows."""
    records: list[dict[str, Any]] = [
        {"row_type": SUMMARY_ROW, "issue": name, "count": count} for name, count in summary.items()
    ]
    records += [{"row_type": DETAIL_ROW, **row} for row in report.to_dict("records")]
    return pd.DataFrame(records, columns=list(RECONCILIATION_CSV_COLUMNS)).astype(_CSV_DTYPES)


def _game_rows(
    game_id: int, game: Mapping[str, list], canonical: CanonicalizationResult | None
) -> list[dict[str, Any]]:
    """Panel rows of one game's offensive ``chance_players`` records."""
    absent = [table for table in REQUIRED_TABLES if table not in game]
    if absent:
        raise ValueError(f"Game {game_id}: the dynamic events have no tables {absent}.")
    chances = {chance["id"]: chance for chance in game["chances"]}

    touch_frames: dict[tuple[Any, int], list[float]] = defaultdict(list)
    for touch in game["touches"]:
        chance_id, player = touch.get("chanceId"), touch.get("playerId")
        if _missing(chance_id) or _missing(player):
            raise ValueError(
                f"Game {game_id}: a touch has no chanceId or playerId: {touch.get('id', touch)!r}."
            )
        touch_frames[(chance_id, int(player))].append(_optional_float(touch.get("startFrame")))
    received: Counter = Counter()
    for pass_record in game["passes"]:
        receiver = completed_pass_receiver(pass_record)
        if receiver is None:
            continue
        chance_id = pass_record.get("chanceId")
        if _missing(chance_id):
            raise ValueError(
                f"Game {game_id}: a completed pass has no chanceId: {pass_record.get('id', pass_record)!r}."
            )
        received[(chance_id, receiver)] += 1

    chance_columns: dict[Any, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, int]] = set()
    repeated: list[tuple[Any, int]] = []
    orphans: list[Any] = []
    for record in game["chance_players"]:
        if _flag(record.get("offense"), f"Game {game_id} chance_players.offense") is not True:
            continue
        chance_id, player = record.get("chanceId"), record.get("playerId")
        if _missing(chance_id) or _missing(player):
            raise ValueError(
                f"Game {game_id}: an offensive chance_players record has no chanceId or "
                f"playerId: {record.get('id', record)!r}."
            )
        player = int(player)
        key = (chance_id, player)
        if key in seen:
            repeated.append(key)
            continue
        seen.add(key)
        if chance_id not in chances:
            orphans.append(chance_id)
            continue
        if chance_id not in chance_columns:
            chance_columns[chance_id] = _chance_columns(game_id, chances[chance_id])
        frames = touch_frames.get(key, [])
        first_touch = np.nan if not frames or np.isnan(frames).any() else min(frames)
        rows.append({
            "gameId": game_id,
            "chanceId": chance_id,
            **chance_columns[chance_id],
            "playerId": player,
            "canonical_player_id": int(canonical.canonicalize(player)) if canonical else player,
            "minutesPlayedBefore": _optional_float(record.get("minutesPlayedBefore")),
            "startMatchupId": _optional_float(record.get("startMatchupId")),
            "endMatchupId": _optional_float(record.get("endMatchupId")),
            "touch_count": len(frames),
            "any_touch": int(len(frames) > 0),
            "first_touch_frame": first_touch,
            "passes_received": received[key],
        })
    if repeated:
        raise ValueError(
            f"Game {game_id}: {len(repeated)} (chance, player) pairs have more than one "
            f"offensive chance_players record, e.g. {repeated[:_EXAMPLES]}."
        )
    if orphans:
        raise ValueError(
            f"Game {game_id}: {len(orphans)} offensive chance_players records name a chance "
            f"missing from chances, e.g. {sorted(set(map(str, orphans)))[:_EXAMPLES]}."
        )
    return rows


def _chance_columns(game_id: int, chance: Mapping[str, Any]) -> dict[str, Any]:
    """Panel columns shared by every row of one chance."""
    what = f"Game {game_id} chance {chance['id']!r}"
    required = ("possessionId", "period", "startFrame", "endFrame")
    absent = [field for field in required if _missing(chance.get(field))]
    if absent:
        raise ValueError(f"{what} has no {absent}.")
    period = int(chance["period"])
    clock = chance.get("startGameClock")
    return {
        "possessionId": chance["possessionId"],
        "period": period,
        "chance_startType": None if _missing(chance.get("startType")) else chance["startType"],
        "transition": _flag(chance.get("transition"), f"{what} transition"),
        "qualityIndex": None if _missing(chance.get("qualityIndex")) else chance["qualityIndex"],
        "usable": _usable(chance, what),
        "frontcourtFrame": _optional_float(chance.get("frontcourtFrame")),
        "reference_frame": int(chance["startFrame"]),
        "chance_endFrame": int(chance["endFrame"]),
        # quarter_third needs the clock only within regulation.
        "quarter_third": (
            None if period <= 4 and _missing(clock) else quarter_third(period, clock)
        ),
    }


def _usable(chance: Mapping[str, Any], what: str) -> bool:
    """``qualityIndex >= 3``; the vendor flag when there is no quality index."""
    vendor = _flag(chance.get("usable"), f"{what} usable")
    quality = chance.get("qualityIndex")
    if _missing(quality):
        return bool(vendor)
    usable = float(quality) >= USABLE_MIN_QUALITY
    if vendor is not None and vendor != usable:
        raise ValueError(
            f"{what}: usable is {vendor} but qualityIndex is {quality}; usable means "
            f"qualityIndex >= {USABLE_MIN_QUALITY}."
        )
    return usable


def _read_hotness(hotness: pd.DataFrame | str | os.PathLike | None) -> pd.DataFrame:
    if hotness is None or isinstance(hotness, (str, os.PathLike)):
        return pd.read_csv(HOTNESS_HOTNESS_CSV if hotness is None else hotness, low_memory=False)
    return hotness


def _missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _optional_float(value: Any) -> float:
    return np.nan if _missing(value) else float(value)


def _flag(value: Any, what: str) -> bool | None:
    """True/False from a bool, a 0/1 number or "true"/"false" text; None when missing."""
    if _missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_TEXT or text in _FALSE_TEXT:
            return text in _TRUE_TEXT
    elif isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{what}: cannot read {value!r} as a boolean.")


def _opportunity_columns(
    opportunity: pd.DataFrame, columns: Iterable[str], caller: str
) -> pd.DataFrame:
    """The named opportunity columns as a new frame, after the row-key checks."""
    columns = list(dict.fromkeys(columns))
    missing = [column for column in columns if column not in opportunity.columns]
    if missing:
        raise ValueError(f"{caller} needs opportunity columns {missing}.")
    rows = opportunity.loc[:, columns]
    keys = list(OPPORTUNITY_KEYS)
    if rows[keys].isna().to_numpy().any():
        raise ValueError(f"{caller}: opportunity has rows without a gameId, chanceId or playerId.")
    repeated = rows.duplicated(keys)
    if repeated.any():
        raise ValueError(
            f"{caller}: opportunity has {int(repeated.sum())} repeated (gameId, chanceId, playerId) "
            f"rows, e.g. {_first_example(rows, repeated, keys)}."
        )
    return rows


def _frame_numbers(values: pd.Series, what: str) -> np.ndarray:
    """Frame numbers as floats, NaN where missing; raises on a non-integral frame."""
    frames = pd.to_numeric(values).to_numpy(dtype=float, na_value=np.nan)
    known = frames[~np.isnan(frames)]
    if (~np.isfinite(known)).any() or (known != np.floor(known)).any():
        raise ValueError(f"{what} must hold whole frame numbers.")
    return frames


def _possession_starts(
    events: Mapping[int, Mapping[str, list]], game_ids: Iterable[Any]
) -> pd.DataFrame:
    """Start frame and number of chances of every possession of the given games.

    Columns ``gameId``, ``possessionId`` (the possession ``id``),
    ``reference_frame`` (its ``startFrame``, NaN when missing) and
    ``n_possession_chances`` (records of the game's ``chances`` table with
    that ``possessionId``).
    """
    games = {int(game_id): game for game_id, game in events.items()}
    wanted = sorted({int(game_id) for game_id in game_ids})
    absent = [game_id for game_id in wanted if game_id not in games]
    if absent:
        raise ValueError(f"No dynamic events were given for games {absent}.")
    records: list[dict[str, Any]] = []
    for game_id in wanted:
        game = games[game_id]
        no_table = [table for table in ("possessions", "chances") if table not in game]
        if no_table:
            raise ValueError(f"Game {game_id}: the dynamic events have no tables {no_table}.")
        # Ids are compared as text, as the panel's possessions are matched.
        chances_per_possession = Counter(
            str(chance.get("possessionId")) for chance in game["chances"]
            if not _missing(chance.get("possessionId"))
        )
        seen: set[str] = set()
        for possession in game["possessions"]:
            possession_id = possession.get("id")
            if _missing(possession_id):
                raise ValueError(f"Game {game_id}: a possession has no id.")
            if str(possession_id) in seen:
                raise ValueError(
                    f"Game {game_id}: possession {possession_id!r} appears more than once in possessions."
                )
            seen.add(str(possession_id))
            records.append({
                "gameId": game_id,
                "possessionId": possession_id,
                "reference_frame": _optional_float(possession.get("startFrame")),
                "n_possession_chances": chances_per_possession.get(str(possession_id), 0),
            })
    table = pd.DataFrame(
        records, columns=["gameId", "possessionId", "reference_frame", "n_possession_chances"]
    )
    return table.astype({"gameId": np.int64, "reference_frame": float, "n_possession_chances": np.int64})


def _check_clock(clock: Any) -> None:
    if not (isinstance(clock, str) and clock in PERSON_SECOND_CLOCKS):
        raise ValueError(f"Unknown clock {clock!r}; expected one of {list(PERSON_SECOND_CLOCKS)}.")


def _check_time_bin_cap(time_bin_cap: Any) -> int:
    integral = isinstance(time_bin_cap, (int, np.integer)) and not isinstance(
        time_bin_cap, (bool, np.bool_)
    )
    if not integral or time_bin_cap < 0:
        raise ValueError(f"time_bin_cap must be a non-negative integer, got {time_bin_cap!r}.")
    return int(time_bin_cap)


def _check_anomaly(anomaly: Any) -> None:
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(
            f"Unknown anomaly definition {anomaly!r}; expected one of {list(ANOMALY_DEFINITIONS)}."
        )


def _check_chance_frames(
    rows: pd.DataFrame,
    start: np.ndarray,
    end: np.ndarray,
    frontcourt: np.ndarray,
    events: Mapping[int, Mapping[str, list]],
    caller: str,
) -> None:
    """Raise unless every row's chance frames equal its chance's in the ``chances`` tables."""
    games = {int(game_id): game for game_id, game in events.items()}
    expected: dict[tuple[int, Any], tuple[float, float, float]] = {}
    for game_id in sorted({int(g) for g in rows["gameId"].tolist()}):
        game = games.get(game_id)
        if game is None or "chances" not in game:
            raise ValueError(f"{caller}: events has no chances table for game {game_id}.")
        for chance in game["chances"]:
            expected[(game_id, chance.get("id"))] = (
                _optional_float(chance.get("startFrame")),
                _optional_float(chance.get("endFrame")),
                _optional_float(chance.get("frontcourtFrame")),
            )
    keys = list(zip(rows["gameId"].astype(np.int64).tolist(), rows["chanceId"].tolist()))
    unknown = [key for key in keys if key not in expected]
    if unknown:
        raise ValueError(
            f"{caller}: {len(unknown)} rows name a chance missing from events, e.g. {unknown[0]}."
        )
    wanted = np.array([expected[key] for key in keys], dtype=float).reshape(len(keys), 3)
    given = np.column_stack([start, end, frontcourt])
    same = (wanted == given) | (np.isnan(wanted) & np.isnan(given))
    bad = ~same.all(axis=1)
    if bad.any():
        raise ValueError(
            f"{caller}: {int(bad.sum())} rows have chance frames (reference_frame, chance_endFrame, "
            f"frontcourtFrame) that differ from events, e.g. {keys[int(np.flatnonzero(bad)[0])]}."
        )


def _first_example(frame: pd.DataFrame, mask: Any, columns: Iterable[str]) -> tuple:
    """The ``columns`` values of the first row selected by ``mask``, as plain Python values."""
    return next(frame.loc[mask, list(columns)].itertuples(index=False, name=None))

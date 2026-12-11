"""Off-ball measures on the scenario stage opportunity panel.

:func:`attach_offball_measures` adds off-ball pressure, openness, passing,
lineup and matchup columns to the opportunity panel of
:mod:`scenarios.opportunity`: one row per (chance, offensive player), players
who never touched the ball included. The access-mechanism diagnostic reads
them to tell defensive restriction from teammate choice from a lineup or role
change. Field meanings follow the SkillCorner data dictionary
(``opendata-basketball/docs/data_dictionary/touches.md``, ``passes.md``, ``matchups.md``,
``chances.md``, ``chance_players.md`` and ``tracking_data.md``) and
``opendata-basketball/docs/aggregates_columns.md``.

Sampling
--------
Each chance is sampled once per second, at frames ``startFrame + 25 j``
(``j = 0, 1, ...``) up to its ``endFrame``: the grid of the permutation stage chance
panel. Sample ``j`` stands for the second ``[startFrame + 25 j,
startFrame + 25 (j + 1))``, the ``j``-th 1-second bin from the chance start.

The ball holder at a sample frame is the player whose touch of the chance
covers it (``touches.startFrame <= frame < touches.endFrame``, with the
touch's ``chanceId``). One team's touches never overlap in the 10 games; if
they did, the touch that started last would hold the ball. A sample is a
*teammate-ball second* for a row when the holder is on the chance's offense
(``touches.offTeamId == chances.offTeamId``) and is not the row's player.
Samples with the ball held by the player, by a defender, in flight or loose
are not teammate-ball seconds. Touches that start before the chance (an
inbound) count only from the chance start.

A teammate-ball second is *tracked* when its tracking frame holds the
player, the ball holder and at least one of the chance's defenders
(``chances.defPlayerIds``, as in :mod:`scenarios.shots` and
:mod:`scenarios.touch`). The nearest defender is the closest of the listed
defenders in the frame. Distances use the tracking ``xyz`` positions in feet.
They and the denial geometry are measured between players of one frame, so
the camera orientation does not matter for them.

Pressure measures
-----------------------------------
Over the row's tracked teammate-ball seconds:

``denial_share``
    Share of the seconds in which some listed defender satisfies
    :func:`is_denial` with the player and the ball holder.
``mean_defender_distance``
    Mean nearest-defender distance (ft).
``tight_coverage_share``
    Share of the seconds with the nearest defender within
    :data:`TIGHT_COVERAGE_FT` (3 ft), the permutation stage tight-coverage threshold.

All three are missing when the row has no tracked teammate-ball second.

Frontcourt rule, open seconds and passes
----------------------------------------------------------------
A sample is in the frontcourt when its frame is at or after the chance's
``frontcourtFrame``, the first frame of the chance with the ball possessed in
the frontcourt (``chances.md``); after that frame the offense stays in its
frontcourt under the backcourt rule. A chance without a ``frontcourtFrame``
(145 of the 2,055) uses the ball holder's tracked position instead: the
sample is in the frontcourt when the holder is in the offensive half, ``x <
0`` once the tracking position is turned into the event-table orientation
(offensive hoop at negative x). The orientation comes from
:func:`attacking_orientation`. A touch's event ``location`` equals the
toucher's tracking position at the touch start for one team and its
180-degree rotation ``(-x, -y)`` for the other, so each (game, period,
offensive team) gets the sign ``+1`` or ``-1`` that turns tracking
coordinates into event ones. ``frontcourt_source`` records the rule of the
row's chance. See "Counts in the 10 games" for how the two rules agree.

``open_seconds``
    Tracked teammate-ball seconds in the frontcourt with the nearest defender
    beyond :data:`OPEN_FT` (6 ft): the exposure of the passes-per-open-second
    rate.
``passes_while_open``
    Completed passes received by the player in the chance
    (``scenarios.opportunity.completed_pass_receiver``: complete, ``receiverId``
    the player, passer not the receiver; ``toReceiverId`` is never read) whose
    release frame (``passes.startFrame``) falls in the 1-second bin of one of
    the row's open seconds. A pass therefore counts only during exposure that
    ``open_seconds`` counts, and ``passes_while_open <= passes_received``.
``passes_per_open_second``
    The outcome column of the registry measure of that name: the same count
    as ``passes_while_open``. The rate comes from the model's
    ``log(open_seconds)`` offset.
``passes_per_open_second_excluded``
    True when ``open_seconds == 0``: ``log(0)`` is undefined, so the row is
    left out of the passes-per-open-second model. ``open_seconds`` is a fixed
    attribute of the row, so the same rows are left out in every permutation
    draw.

``open_seconds`` is 0 for a row without teammate-ball seconds, a true zero
known from the event touches alone. It is missing, and so are the two pass
counts, when the row has teammate-ball seconds but none is tracked, when the
frontcourt side of a tracked second is unknown (a chance without a
``frontcourtFrame`` whose offense has no orientation for the period), and on
the 3 chances whose ``endFrame`` precedes their ``startFrame``
(``KNOWN_ISSUES.md``). Missing rows are not flagged as excluded; they have no
outcome and drop out of a fit as missing values.

Lineup measure
--------------------------------------
``teammate_usage``
    Summed season usage of the other offensive players of the chance (the
    chance's other ``chance_players`` records with ``offense = true``; every
    chance has 5 in the 10 games). Usage is season ``attempts /
    possessions_played`` from ``acb_shotsaggregates_20252026.csv``
    (:func:`season_usage`): per raw id the traded-player ``team_name ==
    "total"`` row when there is one, else the single row, then summed over the
    raw ids of one person (``player_id_aliases.csv``), the hotness stage ability
    rule (``hotness.ability``). A teammate without a season row, or with no
    possessions played, is left out of the sum, never counted as 0; the sum is
    missing when no teammate contributes. Usage is the whole season's,
    including the game itself; it is a lineup control, not an outcome.
``n_teammates``, ``n_usage_teammates``
    The row's teammates on the chance's offensive roster, and those
    contributing to ``teammate_usage``.

Matchup measures
----------------------------------
``matchups`` holds defensive assignments as intervals within a chance
(``defPlayerId`` guarding ``offPlayerId``). A player's intervals can overlap
(two defenders assigned at once, as on a switch or a double team), and brief
intervals of a few frames occur. In the 10 games
``chance_players.startMatchupId`` is the defender of one of the player's
earliest-starting intervals and ``endMatchupId`` the defender of one of
their intervals; both are missing exactly when the player has no interval.
Every interval is used as delivered:

``n_assigned_defenders``
    Distinct ``defPlayerId`` values over the player's intervals in the chance;
    0 when the player has none (no rotation).
``matchup_reassigned``
    1 when some interval names a defender other than the one assigned at the
    chance start, else 0; missing when the player has no interval. The start
    defender is one of the player's interval defenders, so the flag is 1
    exactly when ``n_assigned_defenders >= 2``.

Sample counts
-------------
``teammate_ball_seconds``
    Samples in which a teammate holds the ball (from event touches).
``tracked_seconds``
    Those that are tracked: the denominator of the three pressure measures.
``frontcourt_tracked_seconds``
    Tracked ones in the frontcourt; ``open_seconds`` is at most this. Missing
    when ``open_seconds`` is missing for an unknown frontcourt side or an
    inverted chance.
``frontcourt_source``
    ``"frontcourtFrame"`` or ``"ball_holder_position"`` (chances without a
    ``frontcourtFrame``).

Scope and permutation
---------------------
The measures are computed on every chance; the panel's ``usable`` flag
(``qualityIndex >= 3``) is kept, and the primary run fits the tracking
measures (``Measure.tracking``: ``denial_share``,
``passes_per_open_second``) on usable chances only. Every
column here is a property of the observed timeline and a fixed slot
attribute under the within-player-game permutation.

Outputs
------------------
:func:`load_offball_panel` also attaches both anomaly definitions
(:func:`attach_anomaly_definitions`): the active one (z_q by default, z_season
in the season-anomaly sensitivity run) fills the unsuffixed ``z``,
``tier``, ``n_prior``, ``prior_makes`` and ``prior_make_streak`` that the
group predicates read, and both follow with the suffixes ``_q`` and
``_season``, as on the touch panel. :func:`write_opportunity_panel` writes,
in ``output/scenarios/``:

``opportunity_panel.csv``
    :func:`opportunity_panel_table`: one row per (chance, offensive player),
    zero-touch rows included, with the columns
    :data:`OPPORTUNITY_PANEL_COLUMNS` in that order (the
    ``scenarios.opportunity`` columns, the off-ball columns, the shot-history
    columns and the anomaly columns) and rows sorted by ``gameId``,
    ``reference_frame``, ``chanceId`` and ``playerId``. Missing values and
    undefined tiers are empty fields. The layout covers every opportunity
    column of ``scenarios.spec.PANEL_COLUMNS`` and the five anomaly columns.
``opportunity_coverage.csv``
    :func:`opportunity_coverage`: per summarised column (the access
    measures, the off-ball measures, the sample counts, the frontcourt rule
    and the teammate counts) and population (``usable``, ``non_usable``,
    ``all``), the non-null count and share, the mean, minimum and maximum,
    the counts of 1s and 0s, the value distribution of the teammate,
    defender and frontcourt-rule columns, the rows left out of the
    passes-per-open-second model for ``open_seconds == 0`` and those with
    ``open_seconds`` missing, and the reasons for missing values. ``primary``
    marks the population a primary-run fit uses: usable chances for the
    tracking columns, all chances for the others.
    :func:`append_coverage_rows` adds the rows of later tasks.

:func:`write_opportunity_panel` does not touch ``tier_coverage.csv``.

Derived panels and tier coverage
-------------------------------------------
:func:`write_opportunity_outputs` builds the off-ball opportunity panel once,
derives the player-possession and chance-start person-second panels from it
(both carrying the active anomaly unsuffixed and its ``_q`` and ``_season``
copies, checked with their ``scenarios.spec.PANEL_COLUMNS``) and writes, in
``output/scenarios/``: ``opportunity_panel.csv`` and
``opportunity_coverage.csv`` through :func:`write_opportunity_panel`, with
:func:`derived_coverage_rows` appended to the coverage (the zero-touch share
per population and the derived panels' row, touch and event counts);
``player_possession_panel.csv`` (:func:`player_possession_table`, 7,928 rows,
:data:`PLAYER_POSSESSION_PANEL_COLUMNS`, with ``teammate_usage``,
``n_usage_teammates`` and ``n_teammates`` of the player's first chance of the
possession); ``person_second_panel.csv``
(:func:`person_second_table`, 78,388 rows, :data:`PERSON_SECOND_FILE_COLUMNS`,
per-player-chance columns repeated on every bin left out); and the
opportunity, player_possession and person_second rows of
``tier_coverage.csv`` for both definitions (:func:`derived_tier_rows`). With
z_q the tiers reference / ordinary / moderate / far / undefined count 3,077 /
1,673 / 826 / 116 / 4,578 opportunity rows, 2,328 / 1,301 / 633 / 93 / 3,573
player-possession rows and 22,414 / 12,964 / 6,597 / 944 / 35,469
person-second rows. 5,045 of the 10,270 opportunity rows (49.1%) have no
touch: 4,576 of 9,555 usable and 469 of 715 non-usable.

Counts in the 10 games
----------------------
:func:`load_offball_panel` takes about 10 s: some 5 s to parse the 25,708
frames it needs from the ten payloads and 2 to 4 s for
:func:`attach_offball_measures`. The 10,270 rows (9,555 on usable chances)
have 78,069 teammate-ball seconds, 76,392 of them tracked, 50,816 tracked in
the frontcourt and 31,160 open.

* The pressure measures are defined on 9,246 rows (8,753 usable): 1,022 rows
  have no teammate-ball second (15 of them on the 3 inverted chances, which
  are not sampled) and 2 have only untracked ones. Means: ``denial_share``
  0.160, ``mean_defender_distance`` 8.24 ft, ``tight_coverage_share`` 0.110.
* ``open_seconds`` is 0 on 2,853 rows (2,511 usable), the rows
  ``passes_per_open_second_excluded`` flags: 1,007 rows without a
  teammate-ball second and 1,846 whose tracked frontcourt seconds were never
  open. It is missing on 17 rows (the 15 inverted-chance rows and the 2
  untracked ones) and positive on 7,400; its mean over the 10,253 defined
  rows is 3.04 and its maximum 18. ``passes_while_open`` counts 1,586 of the
  4,517 passes received.
* Frontcourt: 9,545 rows use ``frontcourtFrame`` and the 725 rows of the 145
  chances without one use the holder's position. On chances with a
  ``frontcourtFrame`` the two rules agree on 98.6% of the 18,648 samples with
  an offensive holder in the frame: 172 samples at or after the frame have
  the holder in the backcourt and 83 samples before it have the holder in
  the frontcourt. On the chances without one the holder is in the frontcourt
  on 311 of 474 such samples, so the missing field does not mean the chance
  stayed in the backcourt.
* Orientation: 82 (game, period, offense) groups, each with at least 31 touch
  votes, all unanimous. The two offenses have opposite signs in every
  period, the signs swap at half time, and overtime keeps the second-half
  sign.
* ``teammate_usage``: every row has 4 teammates, all contributing; all 204
  players of the panel have a season row with possessions played. The mean
  is 0.670 (0.387 to 0.921). In the aggregate the 5 traded players' total
  rows are used and 8 people's two raw ids are combined.
* Matchups: 822 rows have no interval (615 of them on the 123 chances with
  rows and no matchup record), so ``n_assigned_defenders`` is 0 and
  ``matchup_reassigned`` missing there. ``n_assigned_defenders`` is 1 on
  6,594 rows, 2 on 2,462, 3 on 353, 4 on 36 and 5 on 3, so
  ``matchup_reassigned`` is 1 on 2,854 of the 9,448 rows with intervals
  (30.2%; 29.9% on usable chances). 2,037 of the 4,968 consecutive pairs of
  one player's intervals overlap.
* Coverage by population (usable 9,555 rows, non-usable 715, all 10,270),
  from ``opportunity_coverage.csv``. Rows left out of the
  passes-per-open-second model for ``open_seconds == 0``: 2,511, 342 and
  2,853; rows with ``open_seconds`` missing: 1, 16 and 17 (the 15
  inverted-chance rows are all on non-usable chances), so the model has
  7,043 usable rows with ``open_seconds > 0``. Pressure shares missing: 802
  (801 without a teammate-ball second, 1 untracked), 222 (15 inverted, 206
  without a teammate-ball second, 1 untracked) and 1,024. Rows without a
  matchup interval: 630, 192 and 822. Every row has 4 usage teammates.
  ``frontcourt_source`` is the holder's position on 470 usable and 255
  non-usable rows.
"""
from __future__ import annotations

import bisect
import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from ingest.canonicalize import CanonicalizationResult
from ingest import opendata
from ingest.config import MATCHES_DIR, discover_paths
from hotness.ability import _season_totals_per_canonical_id, _season_totals_per_raw_id
from permutation.permutation import ShotTable
from permutation.tracking import _load_event_frames, discover_tracking_files

from ._shared import check_canonical_ids, is_missing
from .anomaly import ANOMALY_COLUMNS, ANOMALY_DEFINITIONS, attach_anomaly
from .coverage import OUTPUT_DIR, tier_counts, update_tier_coverage
from .opportunity import (
    CHANCE_START_CLOCK,
    FOLLOW_UP_COLUMN,
    OPPORTUNITY_COLUMNS,
    OPPORTUNITY_KEYS,
    PERSON_SECOND_KEYS,
    PLAYER_POSSESSION_COLUMNS,
    PLAYER_POSSESSION_KEYS,
    POSSESSION_LINEUP_COLUMNS,
    TIME_BIN_CAP,
    attach_opportunity_anomaly,
    build_opportunity_panel,
    build_person_second_panel,
    build_player_possession_panel,
    completed_pass_receiver,
    load_canonicalization,
    load_game_events,
    load_shot_table,
    person_second_summary,
    write_opportunity_reconciliation,
)
from .shots import HOTNESS_HOTNESS_CSV
from .spec import LINEUP_CONTROL, MEASURE_REGISTRY, PANEL_COLUMNS

# a defender within 6 ft of the player whose projection onto
# the player -> ball-holder segment lies on the segment, less than 3 ft to
# its side.
DENIAL_NEAR_FT = 6.0
DENIAL_LATERAL_FT = 3.0
# open = nearest defender beyond 6 ft.
OPEN_FT = 6.0
# Tight coverage: nearest defender within 3 ft (The permutation stage's threshold).
TIGHT_COVERAGE_FT = 3.0
# One sample per second at 25 frames per second.
FRAMES_PER_SECOND = 25
SAMPLE_STEP_FRAMES = FRAMES_PER_SECOND
# A touch location matches the tracking position, or its rotation, within this.
ORIENTATION_MATCH_FT = 1.0

FRONTCOURT_FRAME_RULE = "frontcourtFrame"
HOLDER_POSITION_RULE = "ball_holder_position"

OFFBALL_MEASURE_COLUMNS: tuple[str, ...] = (
    "denial_share",
    "mean_defender_distance",
    "tight_coverage_share",
    "open_seconds",
    "passes_while_open",
    "passes_per_open_second",
    "teammate_usage",
    "matchup_reassigned",
    "n_assigned_defenders",
)
OFFBALL_CONTEXT_COLUMNS: tuple[str, ...] = (
    "passes_per_open_second_excluded",
    "teammate_ball_seconds",
    "tracked_seconds",
    "frontcourt_tracked_seconds",
    "frontcourt_source",
    "n_teammates",
    "n_usage_teammates",
)
OFFBALL_COLUMNS: tuple[str, ...] = OFFBALL_MEASURE_COLUMNS + OFFBALL_CONTEXT_COLUMNS

REQUIRED_OPPORTUNITY_COLUMNS: tuple[str, ...] = ("gameId", "chanceId", "playerId")
# Event tables read per game.
REQUIRED_TABLES: tuple[str, ...] = ("chances", "chance_players", "touches", "passes", "matchups")
USAGE_VALUE_COLUMNS: tuple[str, ...] = ("attempts", "possessions_played")
ORIENTATION_COLUMNS: tuple[str, ...] = (
    "gameId", "period", "offTeamId", "sign", "n_touches", "n_agree",
)
# True where open_seconds == 0, so the row is left out of the passes-per-open-second model.
OFFSET_EXCLUDED_COLUMN = "passes_per_open_second_excluded"

# Outputs of write_opportunity_panel.
OPPORTUNITY_PANEL = "opportunity"  # the panel's name in scenarios.spec and in the coverage table
OPPORTUNITY_PANEL_FILE = "opportunity_panel.csv"
OPPORTUNITY_COVERAGE_FILE = "opportunity_coverage.csv"
OPPORTUNITY_PANEL_CSV = os.path.join(OUTPUT_DIR, OPPORTUNITY_PANEL_FILE)
OPPORTUNITY_COVERAGE_CSV = os.path.join(OUTPUT_DIR, OPPORTUNITY_COVERAGE_FILE)
# Shot-history columns of scenarios.opportunity.attach_opportunity_anomaly.
OPPORTUNITY_HISTORY_COLUMNS: tuple[str, ...] = (FOLLOW_UP_COLUMN, "group", "k")
# The active anomaly definition without a suffix, then every definition with one.
OPPORTUNITY_ANOMALY_COLUMNS: tuple[str, ...] = ANOMALY_COLUMNS + tuple(
    f"{name}_{definition}" for definition in ANOMALY_DEFINITIONS for name in ANOMALY_COLUMNS
)
# Columns of opportunity_panel.csv, in order, and its row order.
OPPORTUNITY_PANEL_COLUMNS: tuple[str, ...] = (
    OPPORTUNITY_COLUMNS + OFFBALL_COLUMNS + OPPORTUNITY_HISTORY_COLUMNS
    + OPPORTUNITY_ANOMALY_COLUMNS
)
OPPORTUNITY_SORT_COLUMNS: tuple[str, ...] = ("gameId", "reference_frame", "chanceId", "playerId")

# Outputs of write_opportunity_outputs: the derived panels and tier coverage.
PLAYER_POSSESSION_PANEL = "player_possession"
PERSON_SECOND_PANEL = "person_second"
PLAYER_POSSESSION_PANEL_FILE = "player_possession_panel.csv"
PERSON_SECOND_PANEL_FILE = "person_second_panel.csv"
TIER_COVERAGE_FILE = "tier_coverage.csv"
# Columns of player_possession_panel.csv, in order, and its row order. The
# lineup columns come from the player's first chance of the possession
# (scenarios.opportunity.build_player_possession_panel carries them).
PLAYER_POSSESSION_PANEL_COLUMNS: tuple[str, ...] = (
    PLAYER_POSSESSION_COLUMNS + POSSESSION_LINEUP_COLUMNS + ("group", "k")
    + OPPORTUNITY_ANOMALY_COLUMNS
)
PLAYER_POSSESSION_SORT_COLUMNS: tuple[str, ...] = (
    "gameId", "reference_frame", "possessionId", "playerId",
)
# Columns of person_second_panel.csv, in order, and its row order. The file
# keeps the bin keys, the canonical id, the chance start, the usable flag, the
# controls, the time factor, the outcome, group and k and the anomaly columns.
# The other per-player-chance columns of build_person_second_panel
# (possessionId, qualityIndex, frontcourtFrame, chance_endFrame, any_touch,
# first_touch_frame, and clock_start_frame, which equals reference_frame on
# the chance-start clock) repeat on every bin; they are in
# opportunity_panel.csv under the same (gameId, chanceId, playerId).
PERSON_SECOND_FILE_COLUMNS: tuple[str, ...] = (
    "gameId", "chanceId", "playerId", "bin_index", "canonical_player_id", "reference_frame",
    "usable", "period", "quarter_third", "chance_startType", "transition", "minutesPlayedBefore",
    FOLLOW_UP_COLUMN, "time_bin", "first_touch_hazard", "group", "k",
) + OPPORTUNITY_ANOMALY_COLUMNS
PERSON_SECOND_SORT_COLUMNS: tuple[str, ...] = (*OPPORTUNITY_SORT_COLUMNS, "bin_index")
# Population labels of the derived-panel coverage rows that count other units than panel rows.
PLAYER_CHANCE_POPULATION = "player_chance"
CHANCE_POPULATION = "chance"
TIME_BIN_CAP_POPULATION = "time_bin_cap"

# Rows of opportunity_coverage.csv: each summarised column and its kind, in row order.
COVERAGE_KINDS: Mapping[str, str] = MappingProxyType({
    # Access measures of scenarios.opportunity.
    "any_touch": "flag",
    "touch_count": "count",
    "passes_received": "count",
    # Off-ball measures (OFFBALL_MEASURE_COLUMNS).
    "denial_share": "continuous",
    "mean_defender_distance": "continuous",
    "tight_coverage_share": "continuous",
    "open_seconds": "count",
    "passes_while_open": "count",
    "passes_per_open_second": "count",
    "teammate_usage": "continuous",
    "matchup_reassigned": "flag",
    "n_assigned_defenders": "count",
    # Sample counts, frontcourt rule and lineup context (OFFBALL_CONTEXT_COLUMNS).
    "teammate_ball_seconds": "count",
    "tracked_seconds": "count",
    "frontcourt_tracked_seconds": "count",
    "frontcourt_source": "category",
    "n_teammates": "count",
    "n_usage_teammates": "count",
})
# Columns read from tracking frames; their primary population is usable chances
#.
COVERAGE_TRACKING_COLUMNS: tuple[str, ...] = (
    "denial_share", "mean_defender_distance", "tight_coverage_share", "open_seconds",
    "passes_while_open", "passes_per_open_second", "tracked_seconds", "frontcourt_tracked_seconds",
)
# Columns built from the season shots aggregate.
COVERAGE_AGGREGATE_COLUMNS: tuple[str, ...] = ("teammate_usage", "n_usage_teammates")
# Columns whose values the distribution field lists.
COVERAGE_DISTRIBUTION_COLUMNS: tuple[str, ...] = (
    "n_assigned_defenders", "frontcourt_source", "n_teammates", "n_usage_teammates",
)
COVERAGE_POPULATIONS: tuple[str, ...] = ("usable", "non_usable", "all")
COVERAGE_ROLES: tuple[str, ...] = ("outcome", "offset", "lineup_control", "descriptive")
# Why an off-ball value is missing, in the order the reasons are checked.
OFFBALL_MISSING_REASONS: tuple[str, ...] = (
    "inverted_chance", "no_teammate_ball_second", "no_tracked_second",
    "unknown_frontcourt_side", "no_usage_teammate", "no_matchup_interval",
)
OPPORTUNITY_COVERAGE_COLUMNS: tuple[str, ...] = (
    "panel", "measure", "role", "source", "kind", "registered", "population", "primary",
    "n_rows", "n_nonnull", "share_nonnull", "mean", "min", "max", "n_ones", "n_zeros",
    "distribution", "n_offset_excluded", "n_offset_missing", "missing_reasons",
)
# A coverage row is identified by its panel, measure and population.
COVERAGE_KEY_COLUMNS: tuple[str, ...] = ("panel", "measure", "population")

_COVERAGE_TEXT_COLUMNS = (
    "panel", "measure", "role", "source", "kind", "population", "distribution", "missing_reasons",
)
_COVERAGE_DTYPES = {
    "registered": "boolean", "primary": "boolean",
    "n_rows": "Int64", "n_nonnull": "Int64",
    "share_nonnull": "float64", "mean": "float64", "min": "float64", "max": "float64",
    "n_ones": "Int64", "n_zeros": "Int64", "n_offset_excluded": "Int64", "n_offset_missing": "Int64",
}
_CATEGORY_ORDER = (FRONTCOURT_FRAME_RULE, HOLDER_POSITION_RULE)

_FLOAT_COLUMNS = (
    "denial_share", "mean_defender_distance", "tight_coverage_share", "open_seconds",
    "passes_while_open", "passes_per_open_second", "teammate_usage", "matchup_reassigned",
    "frontcourt_tracked_seconds",
)
_INT_COLUMNS = (
    "n_assigned_defenders", "teammate_ball_seconds", "tracked_seconds", "n_teammates",
    "n_usage_teammates",
)
# Squared segment length (ft^2) below which the player and the ball holder coincide.
_DEGENERATE_SQ_FT = 1e-12
_TRUE_TEXT = frozenset({"true", "1", "1.0"})
_EXAMPLES = 5
# Raw ids pass through unchanged when no canonicalization is given.
_IDENTITY = CanonicalizationResult(
    mapping={}, name_by_canonical={},
    alias_table=pd.DataFrame(), low_similarity_pairs=pd.DataFrame(),
)


def denial_mask(
    player_xy: ArrayLike, ball_holder_xy: ArrayLike, defender_xy: ArrayLike
) -> np.ndarray:
    """Vectorised :func:`is_denial`: True where a defender denies the player the ball.

    The inputs are ``[x, y]`` positions in feet in one coordinate frame:
    arrays whose last axis has length 2 and whose leading axes broadcast
    against each other. One player and one ball holder against ``(k, 2)``
    defenders give ``k`` flags. An element is True when all three hold:

    * the defender ``D`` is at most :data:`DENIAL_NEAR_FT` (6 ft) from the
      player ``P``;
    * the projection parameter ``t = (D - P) . (B - P) / |B - P|^2`` of the
      defender onto the segment from the player to the ball holder ``B`` lies
      in ``[0, 1]``;
    * the defender's lateral offset from that segment, ``|(B - P) x (D - P)|
      / |B - P|``, is below :data:`DENIAL_LATERAL_FT` (3 ft).

    When the player and the ball holder coincide the segment has no length
    and no defender is between them, so the flag is False. A NaN coordinate
    gives False.
    """
    player = _points(player_xy, "player_xy")
    holder = _points(ball_holder_xy, "ball_holder_xy")
    defender = _points(defender_xy, "defender_xy")
    seg_x, seg_y = holder[..., 0] - player[..., 0], holder[..., 1] - player[..., 1]
    rel_x, rel_y = defender[..., 0] - player[..., 0], defender[..., 1] - player[..., 1]
    seg_sq = seg_x * seg_x + seg_y * seg_y
    has_length = seg_sq > _DEGENERATE_SQ_FT
    safe_sq = np.where(has_length, seg_sq, 1.0)
    t = (rel_x * seg_x + rel_y * seg_y) / safe_sq
    lateral = np.abs(seg_x * rel_y - seg_y * rel_x) / np.sqrt(safe_sq)
    near = np.hypot(rel_x, rel_y) <= DENIAL_NEAR_FT
    return np.asarray(near & has_length & (t >= 0.0) & (t <= 1.0) & (lateral < DENIAL_LATERAL_FT))


def is_denial(player_xy: ArrayLike, ball_holder_xy: ArrayLike, defender_xy: ArrayLike) -> bool:
    """True when the defender sits between the player and the ball holder.

    ``player_xy``, ``ball_holder_xy`` and ``defender_xy`` are single ``[x,
    y]`` positions in feet. True when the defender is within 6 ft of the
    player, its projection parameter onto the player -> ball-holder segment
    is in ``[0, 1]`` and its lateral offset from the segment is below 3 ft;
    see :func:`denial_mask` for the formulas, the coincident player and ball
    holder (False) and arrays of positions.
    """
    flag = denial_mask(player_xy, ball_holder_xy, defender_xy)
    if flag.ndim:
        raise ValueError("is_denial takes single [x, y] positions; use denial_mask for arrays.")
    return bool(flag)


def season_usage(
    aggregates: pd.DataFrame, canonical: CanonicalizationResult | None = None
) -> pd.Series:
    """Season usage (``attempts / possessions_played``) per canonical player id.

    ``aggregates`` is the season shots aggregate
    (``acb_shotsaggregates_20252026.csv``), one row per player, team and
    season. As for the hotness stage ability (``hotness.ability``), each raw
    ``player_id`` takes its ``team_name == "total"`` row when it has one (a
    player traded mid-season also has one row per team) and its single row
    otherwise, and the attempts and possessions of the raw ids that
    ``canonical`` maps to one person are summed. ``canonical`` None keeps the
    raw ids. Usage is missing for a player with no possessions played.

    Returns a float Series named ``season_usage`` indexed by
    ``canonical_player_id``. Raises ``ValueError`` when a needed column is
    absent.
    """
    needed = ("player_id", "team_name", *USAGE_VALUE_COLUMNS)
    missing = [column for column in needed if column not in aggregates.columns]
    if missing:
        raise ValueError(f"season_usage needs aggregate columns {missing}.")
    per_raw_id = _season_totals_per_raw_id(aggregates, list(USAGE_VALUE_COLUMNS))
    per_person = _season_totals_per_canonical_id(
        per_raw_id, canonical or _IDENTITY, list(USAGE_VALUE_COLUMNS)
    )
    attempts, possessions = (
        pd.to_numeric(per_person[column]).to_numpy(dtype=float, na_value=np.nan)
        for column in USAGE_VALUE_COLUMNS
    )
    played = possessions > 0
    usage = np.full(len(per_person), np.nan)
    usage[played] = attempts[played] / possessions[played]
    index = pd.Index(per_person["canonical_player_id"].astype(np.int64), name="canonical_player_id")
    return pd.Series(usage, index=index, name="season_usage")


def load_season_usage(
    canonical: CanonicalizationResult | None = None,
    aggregates_path: str | os.PathLike | None = None,
    events_dir: str | None = None,
) -> pd.Series:
    """:func:`season_usage` of the season shots aggregate file.

    ``aggregates_path`` defaults to ``acb_shotsaggregates_20252026.csv`` as
    ``ingest.config.discover_paths`` finds it from ``events_dir`` (default
    ``Data/data/matches``). Raises ``FileNotFoundError`` when it is not found.
    """
    if aggregates_path is None:
        root = events_dir or MATCHES_DIR
        aggregates_path = discover_paths([root]).reference_files.get("shots_aggregates")
        if aggregates_path is None:
            raise FileNotFoundError("acb_shotsaggregates_20252026.csv was not found.")
    return season_usage(opendata.read_csv(aggregates_path), canonical)


def attacking_orientation(
    events: Mapping[int, Mapping[str, list]],
    frames_by_game: Mapping[int, Mapping[int, dict]],
) -> pd.DataFrame:
    """Sign that turns tracking coordinates into event coordinates, per game, period and offense.

    Event-table locations put the offensive hoop at negative x; tracking
    positions are fixed to the camera. For each touch whose start frame is in
    ``frames_by_game`` with the toucher in it, the touch ``location`` is
    compared with the toucher's tracking position ``(x, y)`` there: it votes
    ``+1`` when the location is the position itself and ``-1`` when it is the
    rotation ``(-x, -y)``, the one within :data:`ORIENTATION_MATCH_FT` (1 ft)
    of the location. A touch matching neither, or both equally (a player at
    the court center), does not vote.

    Returns one row per (``gameId``, ``period``, ``offTeamId``) with votes and
    the columns :data:`ORIENTATION_COLUMNS`: ``sign`` is the majority vote (0
    on a tie), ``n_touches`` the votes and ``n_agree`` those for ``sign``.
    The event-table position of a player of that offense in that period is
    ``sign * (x, y)``.
    """
    rows: list[dict[str, Any]] = []
    for game_id in sorted(int(g) for g in events):
        frames = frames_by_game.get(game_id) or {}
        votes: dict[tuple[int, int], Counter] = defaultdict(Counter)
        for touch in events[game_id]["touches"]:
            if _any_missing(touch, ("startFrame", "playerId", "period", "offTeamId")):
                continue
            location = _location(touch.get("location"))
            frame = frames.get(int(touch["startFrame"]))
            if location is None or not frame:
                continue
            position = _positions(frame).get(int(touch["playerId"]))
            if position is None:
                continue
            same = math.hypot(location[0] - position[0], location[1] - position[1])
            rotated = math.hypot(location[0] + position[0], location[1] + position[1])
            if min(same, rotated) > ORIENTATION_MATCH_FT or same == rotated:
                continue
            votes[(int(touch["period"]), int(touch["offTeamId"]))][1 if same < rotated else -1] += 1
        for (period, team), vote in sorted(votes.items()):
            plus, minus = vote[1], vote[-1]
            rows.append({
                "gameId": game_id,
                "period": period,
                "offTeamId": team,
                "sign": 1 if plus > minus else (-1 if minus > plus else 0),
                "n_touches": plus + minus,
                "n_agree": max(plus, minus),
            })
    table = pd.DataFrame(rows, columns=list(ORIENTATION_COLUMNS))
    return table.astype({column: np.int64 for column in ORIENTATION_COLUMNS})


def offball_frames_needed(events: Mapping[int, Mapping[str, list]]) -> dict[int, set[int]]:
    """Tracking frames :func:`attach_offball_measures` reads, per game.

    The sample frames (``startFrame + 25 j`` up to ``endFrame``) of every
    chance at which a player of the chance's offense holds the ball, and the
    start frame of every touch, which :func:`attacking_orientation` reads.
    """
    needed: dict[int, set[int]] = {}
    for game_id in sorted(int(g) for g in events):
        game = events[game_id]
        index = _GameIndex(game_id, game)
        frames = {
            int(t["startFrame"]) for t in game["touches"] if not is_missing(t.get("startFrame"))
        }
        for chance_id, chance in index.chances.items():
            bounds = _chance_bounds(chance)
            if bounds is None or chance_id not in index.holding:
                continue
            for frame in range(bounds[0], bounds[1] + 1, SAMPLE_STEP_FRAMES):
                if index.holder_at(chance_id, frame) is not None:
                    frames.add(frame)
        needed[game_id] = frames
    return needed


def load_offball_frames(
    events: Mapping[int, Mapping[str, list]], tracking_dir: str | None = None
) -> dict[int, dict[int, dict]]:
    """Parse the frames of :func:`offball_frames_needed` from each game's tracking payload.

    Payloads are found by ``permutation.tracking.discover_tracking_files``
    (``tracking_dir`` first, then ``Data/data/matches``); only the needed
    frames are parsed. A game without a payload gets no frames, so its
    tracking measures are missing.
    """
    tracking_files = discover_tracking_files(tracking_dir)
    return {
        game_id: (
            _load_event_frames(tracking_files[game_id], frames) if game_id in tracking_files else {}
        )
        for game_id, frames in offball_frames_needed(events).items()
    }


def attach_offball_measures(
    opportunity: pd.DataFrame,
    events: Mapping[int, Mapping[str, list]],
    frames_by_game: Mapping[int, Mapping[int, dict]],
    canonical: CanonicalizationResult | None = None,
    usage: pd.Series | Mapping[int, float] | None = None,
    orientation: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return a copy of ``opportunity`` with the off-ball columns :data:`OFFBALL_COLUMNS` added.

    ``opportunity`` has one row per (chance, offensive player) and at least
    :data:`REQUIRED_OPPORTUNITY_COLUMNS`, as built by
    ``scenarios.opportunity.build_opportunity_panel``; ``playerId`` must be the
    raw (tracking) id. ``events`` maps each ``gameId`` to that game's dynamic
    events (``ingest.loading.load_dynamic_events``); the tables
    :data:`REQUIRED_TABLES` are read. ``frames_by_game`` maps each ``gameId``
    to ``{frameIdx: tracking frame}`` and should hold the frames of
    :func:`offball_frames_needed` (see :func:`load_offball_frames`); a missing
    frame leaves its samples untracked. When ``canonical`` is given, every
    ``playerId`` must canonicalize to the row's ``canonical_player_id``.

    ``usage`` maps player ids, canonicalized as ``canonical`` does, to season
    usage (:func:`season_usage`); by default it is read with
    :func:`load_season_usage` and ``canonical``.
    ``orientation`` is an :func:`attacking_orientation` table; by default it
    is built from ``events`` and ``frames_by_game``.

    Rows, their order and the index are unchanged; the module docstring
    defines the added columns. Raises ``ValueError`` on missing columns, a
    repeated (game, chance, player), a game absent from ``events``, a chance
    absent from its game, a player who is not on the chance's offensive
    roster (``chance_players`` with ``offense = true``), a
    ``reference_frame`` other than the chance's ``startFrame``, or a
    ``playerId`` that disagrees with ``canonical_player_id``.
    """
    missing = [c for c in REQUIRED_OPPORTUNITY_COLUMNS if c not in opportunity.columns]
    if missing:
        raise ValueError(f"attach_offball_measures needs opportunity columns {missing}.")
    n_rows = len(opportunity)
    games = opportunity["gameId"].to_numpy(dtype=np.int64)
    chance_ids = [str(c) for c in opportunity["chanceId"].tolist()]
    players = opportunity["playerId"].to_numpy(dtype=np.int64)
    keys = pd.Series(
        [f"{g}::{c}::{p}" for g, c, p in zip(games.tolist(), chance_ids, players.tolist())]
    )
    if keys.duplicated().any():
        raise ValueError(
            "(gameId, chanceId, playerId) repeats in the opportunity panel: "
            f"{sorted(keys[keys.duplicated()].unique())[:_EXAMPLES]}."
        )
    absent = sorted(set(games.tolist()) - {int(g) for g in events})
    if absent:
        raise ValueError(f"No dynamic events were given for games {absent}.")
    if canonical is not None and "canonical_player_id" in opportunity.columns:
        check_canonical_ids(
            opportunity, players, canonical,
            entity="opportunity rows", id_column="chanceId", raw_id="playerId",
        )
    indexes = {g: _GameIndex(g, events[g]) for g in sorted(set(games.tolist()))}
    _check_rows(opportunity, games, chance_ids, players, indexes)

    usage_of = _usage_lookup(load_season_usage(canonical) if usage is None else usage)
    if orientation is None:
        orientation = attacking_orientation(events, frames_by_game)
    signs = _orientation_signs(orientation)
    canonicalize = canonical.canonicalize if canonical is not None else int

    values: dict[str, np.ndarray] = {name: np.full(n_rows, np.nan) for name in _FLOAT_COLUMNS}
    values.update({name: np.zeros(n_rows, dtype=np.int64) for name in _INT_COLUMNS})
    excluded = np.zeros(n_rows, dtype=bool)
    source = np.empty(n_rows, dtype=object)

    rows_by_chance: dict[tuple[int, str], list[int]] = defaultdict(list)
    for i, (game, chance_id) in enumerate(zip(games.tolist(), chance_ids)):
        rows_by_chance[(game, chance_id)].append(i)
    positions_cache: dict[tuple[int, int], dict[int, tuple[float, float]] | None] = {}

    for (game, chance_id), row_ids in rows_by_chance.items():
        index = indexes[game]
        chance = index.chances[chance_id]
        rule, samples = _chance_samples(
            game, chance_id, chance, index, frames_by_game.get(game) or {}, signs, positions_cache
        )
        start = _chance_bounds(chance)[0] if samples is not None else None
        defenders = _id_list(chance.get("defPlayerIds"))
        roster = index.roster.get(chance_id, [])
        for i in row_ids:
            player = int(players[i])
            source[i] = rule
            pass_frames = index.received.get((chance_id, player), ())
            measured = _row_tracking(player, samples, defenders, pass_frames, start)
            for name, value in measured.items():
                values[name][i] = value
            excluded[i] = measured["open_seconds"] == 0

            teammates = [q for q in roster if q != player]
            contributions = [usage_of.get(int(canonicalize(q)), np.nan) for q in teammates]
            contributions = [u for u in contributions if math.isfinite(u)]
            values["n_teammates"][i] = len(teammates)
            values["n_usage_teammates"][i] = len(contributions)
            values["teammate_usage"][i] = math.fsum(contributions) if contributions else np.nan

            assigned = index.matchup_defenders.get((chance_id, player), frozenset())
            values["n_assigned_defenders"][i] = len(assigned)
            values["matchup_reassigned"][i] = float(len(assigned) > 1) if assigned else np.nan

    out = opportunity.copy()
    for name in OFFBALL_COLUMNS:
        if name == OFFSET_EXCLUDED_COLUMN:
            out[name] = excluded
        elif name == "frontcourt_source":
            out[name] = source
        else:
            out[name] = values[name]
    return out


def load_offball_panel(
    hotness: pd.DataFrame | str | os.PathLike | None = None,
    tracking_dir: str | None = None,
    events_dir: str | None = None,
    aggregates_path: str | os.PathLike | None = None,
    anomaly: str = "q",
) -> pd.DataFrame:
    """The opportunity panel of every game in the hotness dataset with the off-ball columns.

    ``hotness`` is the hotness dataset or a path to it (default
    ``scenarios.shots.STAGE4_HOTNESS_CSV``). As
    ``scenarios.opportunity.load_opportunity_panel`` does, loads each game's
    dynamic events and the player-id canonicalization, builds the panel and
    attaches the follow-up flag and the anomaly. ``anomaly`` names the
    definition of the unsuffixed anomaly columns: ``"q"`` (z_q, primary) or
    ``"season"`` (z_season, the season-anomaly sensitivity run); both
    definitions are also attached with their suffixes
    (:func:`attach_anomaly_definitions`), as on the touch panel. It then
    parses only the frames of :func:`offball_frames_needed` from each tracking
    payload, reads the season usage (``aggregates_path``, default the season
    shots aggregate) and adds :func:`attach_offball_measures`.

    Returns one row per (chance, offensive player), in the order of
    ``scenarios.opportunity.build_opportunity_panel``, with the columns
    :data:`OPPORTUNITY_PANEL_COLUMNS` in that order. Nothing is written to
    disk; :func:`write_opportunity_panel` writes the panel and its coverage
    summary. An unknown ``anomaly`` raises ``ValueError`` before any data is
    loaded.
    """
    _check_anomaly(anomaly)
    events, canonical, shots = _offball_inputs(hotness, events_dir)
    return _build_offball_panel(
        events, canonical, shots, anomaly, tracking_dir, events_dir, aggregates_path
    )


def _offball_inputs(
    hotness: pd.DataFrame | str | os.PathLike | None, events_dir: str | None
) -> tuple[dict[int, dict], CanonicalizationResult, ShotTable]:
    """Dynamic events, canonicalization and shot table of the games in the hotness dataset."""
    if hotness is None or isinstance(hotness, (str, os.PathLike)):
        hotness = pd.read_csv(HOTNESS_HOTNESS_CSV if hotness is None else hotness, low_memory=False)
    events = load_game_events(hotness["gameId"].unique().tolist(), events_dir)
    return events, load_canonicalization(events_dir), load_shot_table(hotness)


def _build_offball_panel(
    events: Mapping[int, Mapping[str, list]],
    canonical: CanonicalizationResult,
    shots: ShotTable,
    anomaly: str,
    tracking_dir: str | None,
    events_dir: str | None,
    aggregates_path: str | os.PathLike | None,
) -> pd.DataFrame:
    """The body of :func:`load_offball_panel` once its inputs are loaded."""
    panel = attach_opportunity_anomaly(
        build_opportunity_panel(events, canonical), shots, ANOMALY_DEFINITIONS[anomaly]
    )
    panel = attach_anomaly_definitions(panel, shots, anomaly)
    frames_by_game = load_offball_frames(events, tracking_dir)
    usage = load_season_usage(canonical, aggregates_path, events_dir)
    panel = attach_offball_measures(panel, events, frames_by_game, canonical, usage=usage)
    return _panel_layout(panel)


def attach_anomaly_definitions(
    panel: pd.DataFrame, shots: ShotTable, anomaly: str = "q"
) -> pd.DataFrame:
    """Add every anomaly definition with its suffix, and the active one without a suffix.

    ``panel`` needs ``gameId``, ``canonical_player_id`` and ``reference_frame``
    (on the opportunity panel, the chance start); ``shots`` is the hotness stage
    shot table (``scenarios.opportunity.load_shot_table``). For each definition
    of ``scenarios.anomaly.ANOMALY_DEFINITIONS``,
    ``scenarios.anomaly.attach_anomaly`` adds ``z``, ``tier``, ``n_prior``,
    ``prior_makes`` and ``prior_make_streak`` with the suffix
    ``"_<definition>"`` (``z_q``, ``tier_q``, ... and ``z_season``,
    ``tier_season``, ...) from the player's shots released before
    ``reference_frame``, and sets ``group`` and ``k``. The definition
    ``anomaly`` is then copied into the unsuffixed columns that the group
    predicates of :mod:`scenarios.spec` read, replacing any already there:
    ``"q"`` (z_q, primary) or ``"season"`` (z_season, the season-anomaly sensitivity run). This is the touch panel's layout
    (``scenarios.touch.attach_touch_controls``).

    Returns a copy; rows, their order and the index are unchanged. The other
    columns come first, in their order, followed by ``group``, ``k`` and
    :data:`OPPORTUNITY_ANOMALY_COLUMNS`. Raises ``ValueError`` for an unknown
    ``anomaly``.
    """
    _check_anomaly(anomaly)
    out = panel
    for definition, p_expected_col in ANOMALY_DEFINITIONS.items():
        out = attach_anomaly(out, shots, p_expected_col, suffix=f"_{definition}")
    active = out.loc[:, [f"{name}_{anomaly}" for name in ANOMALY_COLUMNS]].rename(
        columns={f"{name}_{anomaly}": name for name in ANOMALY_COLUMNS}
    )
    out = pd.concat(
        [out.drop(columns=[c for c in ANOMALY_COLUMNS if c in out.columns]), active], axis=1
    )
    placed = ("group", "k", *OPPORTUNITY_ANOMALY_COLUMNS)
    others = [c for c in out.columns if c not in placed]
    return out.loc[:, others + list(placed)]


def active_anomaly_definition(panel: pd.DataFrame) -> str:
    """The anomaly definition whose suffixed columns the unsuffixed anomaly columns copy.

    ``panel`` carries :data:`OPPORTUNITY_ANOMALY_COLUMNS`. Returns the first
    key of ``scenarios.anomaly.ANOMALY_DEFINITIONS`` (``"q"``, then
    ``"season"``) whose five suffixed columns equal ``z``, ``tier``,
    ``n_prior``, ``prior_makes`` and ``prior_make_streak`` on every row,
    missing values included. Raises ``ValueError`` when a column is missing
    or no definition matches, as when the unsuffixed columns were attached
    from other shots than the suffixed ones.
    """
    missing = [c for c in OPPORTUNITY_ANOMALY_COLUMNS if c not in panel.columns]
    if missing:
        raise ValueError(f"The panel lacks the anomaly columns {missing}.")
    for definition in ANOMALY_DEFINITIONS:
        if all(
            _same_values(panel[name], panel[f"{name}_{definition}"]) for name in ANOMALY_COLUMNS
        ):
            return definition
    raise ValueError(
        "The unsuffixed anomaly columns equal none of the suffixed definitions "
        f"{[f'_{d}' for d in ANOMALY_DEFINITIONS]}; attach them with attach_anomaly_definitions."
    )


def opportunity_panel_table(panel: pd.DataFrame) -> pd.DataFrame:
    """The opportunity panel in the layout of ``opportunity_panel.csv``.

    Returns a copy of ``panel`` with the columns
    :data:`OPPORTUNITY_PANEL_COLUMNS` in that order: the opportunity columns
    of ``scenarios.opportunity`` (``OPPORTUNITY_COLUMNS``), the off-ball columns
    :data:`OFFBALL_COLUMNS`, :data:`OPPORTUNITY_HISTORY_COLUMNS` and
    :data:`OPPORTUNITY_ANOMALY_COLUMNS` (the active definition unsuffixed,
    then ``_q`` and ``_season``). Rows are sorted by
    :data:`OPPORTUNITY_SORT_COLUMNS` (``gameId``, ``reference_frame``,
    ``chanceId``, ``playerId``) with a fresh index, so the same panel always
    gives the same table whatever its row order: games ascending, chances in
    start-frame order and each chance's players by raw id.

    Raises ``ValueError`` when ``panel`` lacks a column of
    :data:`OPPORTUNITY_PANEL_COLUMNS`, has columns outside it, repeats a
    (``gameId``, ``chanceId``, ``playerId``), or has unsuffixed anomaly
    columns that copy neither definition (:func:`active_anomaly_definition`).
    Raises ``RuntimeError`` if :data:`OPPORTUNITY_PANEL_COLUMNS` does not
    cover the opportunity columns of ``scenarios.spec.PANEL_COLUMNS`` (the
    registry's outcomes, controls, factors and offset) and the anomaly
    columns ``scenarios.anomaly.ANOMALY_COLUMNS``.
    """
    model_columns = (*PANEL_COLUMNS[OPPORTUNITY_PANEL], *ANOMALY_COLUMNS)
    unlisted = [c for c in model_columns if c not in OPPORTUNITY_PANEL_COLUMNS]
    if unlisted:
        raise RuntimeError(f"OPPORTUNITY_PANEL_COLUMNS lacks the model columns {unlisted}.")
    table = _panel_layout(panel)
    repeated = table.duplicated(list(OPPORTUNITY_KEYS))
    if repeated.any():
        first = next(table.loc[repeated, list(OPPORTUNITY_KEYS)].itertuples(index=False, name=None))
        raise ValueError(
            f"{int(repeated.sum())} (gameId, chanceId, playerId) rows repeat in the opportunity "
            f"panel, e.g. {first}."
        )
    active_anomaly_definition(table)
    table = table.sort_values(list(OPPORTUNITY_SORT_COLUMNS), kind="mergesort")
    return table.reset_index(drop=True)


def opportunity_coverage(panel: pd.DataFrame) -> pd.DataFrame:
    """Coverage summary of the opportunity panel: the rows of ``opportunity_coverage.csv``.

    ``panel`` is the opportunity panel with the off-ball columns
    (:func:`load_offball_panel` or :func:`opportunity_panel_table`); it needs
    the columns of :data:`COVERAGE_KINDS`, ``usable``, ``reference_frame``,
    ``chance_endFrame`` and ``passes_per_open_second_excluded``. One row per
    column of :data:`COVERAGE_KINDS`, in that order (the access measures
    ``any_touch``, ``touch_count`` and ``passes_received``, the off-ball
    measures :data:`OFFBALL_MEASURE_COLUMNS`, then the sample counts,
    frontcourt rule and teammate counts), and population, in
    :data:`COVERAGE_POPULATIONS` order. Columns
    :data:`OPPORTUNITY_COVERAGE_COLUMNS`:

    ``panel``
        ``"opportunity"``. Rows of other panels can follow
        (:func:`append_coverage_rows`).
    ``measure``
        The panel column.
    ``role``
        ``outcome`` (an opportunity-panel outcome of
        ``scenarios.spec.MEASURE_REGISTRY``), ``offset`` (a registry measure's
        exposure: ``open_seconds``), ``lineup_control``
        (``scenarios.spec.LINEUP_CONTROL``, ``teammate_usage``, read only by the
        mechanism diagnostic) or ``descriptive``.
    ``source``
        ``tracking`` (:data:`COVERAGE_TRACKING_COLUMNS`, read from tracking
        frames), ``season_aggregate`` (:data:`COVERAGE_AGGREGATE_COLUMNS`)
        or ``event`` (the event tables).
    ``kind``
        ``flag`` (0/1), ``count`` (a non-negative integer), ``continuous``
        or ``category``.
    ``registered``
        True for the ``outcome`` rows, as in ``touch_coverage.csv``.
    ``population``
        ``usable`` (chances with ``qualityIndex >= 3``, the panel's ``usable``
        flag), ``non_usable`` (the others) or ``all``.
    ``primary``
        True on the population a primary-run fit uses: usable chances for
        tracking columns and all chances for the others.
    ``n_rows``, ``n_nonnull``, ``share_nonnull``
        Player-chances in the population, those with a value, and their share.
    ``mean``, ``min``, ``max``
        Over the rows with a value (for a flag, ``mean`` is the share of 1s);
        missing for a category and when no row has a value.
    ``n_ones``
        Flags only: rows with value 1.
    ``n_zeros``
        Rows with value 0; missing for a category. On ``touch_count`` these
        are the zero-touch rows, on ``open_seconds`` the rows left out of the
        passes-per-open-second model, on ``teammate_ball_seconds`` the rows
        without a teammate-ball second and on ``n_assigned_defenders`` the
        rows without a matchup interval.
    ``distribution``
        For :data:`COVERAGE_DISTRIBUTION_COLUMNS`: ``value=count`` pairs over
        the rows with a value, joined by ``"; "``, values ascending (the
        frontcourt rules in the order ``frontcourtFrame``,
        ``ball_holder_position``). On ``n_usage_teammates`` this is the
        distribution of contributing usage teammates. Empty for the other
        columns.
    ``n_offset_excluded``, ``n_offset_missing``
        For a registry measure with an offset (``passes_per_open_second``):
        rows whose offset (``open_seconds``) is 0, left out of the model
        because ``log(0)`` is undefined (the rows that
        ``passes_per_open_second_excluded`` flags, the same in every
        permutation draw), and rows whose offset is missing,
        which have no outcome either and drop out as missing values. Missing
        for the other columns.
    ``missing_reasons``
        ``reason=count`` pairs for the rows without a value, in
        :data:`OFFBALL_MISSING_REASONS` order, joined by ``"; "``; reasons
        with no row are left out and the field is empty when nothing is
        missing. Each missing value has one reason, the first that applies:
        ``inverted_chance`` (``chance_endFrame`` before ``reference_frame``:
        the chance is not sampled), ``no_teammate_ball_second`` (the pressure
        shares only), ``no_tracked_second`` (teammate-ball seconds, none
        tracked), ``unknown_frontcourt_side`` (a chance without a
        ``frontcourtFrame`` with a tracked second whose side is unknown),
        ``no_usage_teammate`` (``teammate_usage``) and
        ``no_matchup_interval`` (``matchup_reassigned``).

    Raises ``ValueError`` for a missing column, a ``usable`` flag that is not
    True/False on every row, a flag with a value other than 0 or 1, a count
    that is negative or fractional, an infinite value, a missing value
    without a reason or a value where its reason says it is missing, or a
    ``passes_per_open_second_excluded`` that is not True exactly where
    ``open_seconds == 0``. Raises ``RuntimeError`` if
    :data:`COVERAGE_KINDS` lacks an opportunity-panel outcome or offset of the
    registry or the lineup control, or a registered measure's
    ``Measure.tracking`` disagrees with :data:`COVERAGE_TRACKING_COLUMNS`.
    """
    needed = (*COVERAGE_KINDS, "usable", "reference_frame", "chance_endFrame", OFFSET_EXCLUDED_COLUMN)
    missing = [c for c in needed if c not in panel.columns]
    if missing:
        raise ValueError(f"opportunity_coverage needs opportunity panel columns {missing}.")
    roles = _coverage_roles()
    offsets = _registry_offsets()
    for measure, offset in offsets.items():
        _check_exclusion_flag(panel, measure, offset)
    usable = _flag_values(panel, "usable")
    members = {"usable": usable, "non_usable": ~usable, "all": np.ones(len(panel), dtype=bool)}
    reasons = _missing_reasons(panel)

    rows = []
    for measure, kind in COVERAGE_KINDS.items():
        if kind == "category":
            values = panel[measure].to_numpy(dtype=object, na_value=None)
            known_mask = pd.notna(values)
        else:
            values = _float_values(panel, measure)
            known_mask = ~np.isnan(values)
            _check_kind(measure, kind, values[known_mask])
        reason = reasons.get(measure)
        _check_missing(measure, ~known_mask, reason)
        offset = offsets.get(measure)
        offset_values = _float_values(panel, offset) if offset else None
        source = (
            "tracking" if measure in COVERAGE_TRACKING_COLUMNS
            else "season_aggregate" if measure in COVERAGE_AGGREGATE_COLUMNS
            else "event"
        )
        primary_population = "usable" if source == "tracking" else "all"
        for population in COVERAGE_POPULATIONS:
            member = members[population]
            known = member & known_mask
            n_rows, n_nonnull = int(member.sum()), int(known.sum())
            rows.append({
                "panel": OPPORTUNITY_PANEL,
                "measure": measure,
                "role": roles[measure],
                "source": source,
                "kind": kind,
                "registered": roles[measure] == "outcome",
                "population": population,
                "primary": population == primary_population,
                "n_rows": n_rows,
                "n_nonnull": n_nonnull,
                "share_nonnull": n_nonnull / n_rows if n_rows else np.nan,
                **_summary_statistics(values[known], kind),
                "distribution": (
                    _distribution_text(values[known])
                    if measure in COVERAGE_DISTRIBUTION_COLUMNS else ""
                ),
                "n_offset_excluded": (
                    int((member & (offset_values == 0.0)).sum()) if offset else pd.NA
                ),
                "n_offset_missing": (
                    int((member & np.isnan(offset_values)).sum()) if offset else pd.NA
                ),
                "missing_reasons": (
                    _reason_text(reason[member & ~known_mask]) if reason is not None else ""
                ),
            })
    return _coverage_layout(
        pd.DataFrame(rows, columns=list(OPPORTUNITY_COVERAGE_COLUMNS)), "opportunity_coverage"
    )


def append_coverage_rows(
    coverage: pd.DataFrame, extra_rows: pd.DataFrame | None = None
) -> pd.DataFrame:
    """``coverage`` followed by ``extra_rows``, in the layout of ``opportunity_coverage.csv``.

    ``coverage`` is usually :func:`opportunity_coverage`. ``extra_rows`` holds
    further rows, such as the zero-touch share or the derived panels' rows
   ; its columns must lie within
    :data:`OPPORTUNITY_COVERAGE_COLUMNS` and include ``panel``, ``measure``
    and ``population`` on every row. Absent columns are left missing (empty
    text). Both tables take the columns :data:`OPPORTUNITY_COVERAGE_COLUMNS`
    in order and their dtypes: nullable integers for the counts, nullable
    booleans for ``registered`` and ``primary`` and text for the labels.

    Returns a new table with a fresh index. Raises ``ValueError`` for a
    column outside :data:`OPPORTUNITY_COVERAGE_COLUMNS`, a row without a
    panel, measure or population, or a (panel, measure, population) that
    appears twice in the combined table.
    """
    tables = [_coverage_layout(coverage, "coverage")]
    if extra_rows is not None:
        tables.append(_coverage_layout(extra_rows, "extra_rows"))
    combined = pd.concat(tables, ignore_index=True) if len(tables) > 1 else tables[0]
    repeated = combined.duplicated(list(COVERAGE_KEY_COLUMNS))
    if repeated.any():
        first = next(
            combined.loc[repeated, list(COVERAGE_KEY_COLUMNS)].itertuples(index=False, name=None)
        )
        raise ValueError(f"(panel, measure, population) coverage rows repeat, e.g. {first}.")
    return combined


def write_opportunity_panel(
    output_dir: str | os.PathLike = OUTPUT_DIR,
    panel: pd.DataFrame | None = None,
    extra_coverage_rows: pd.DataFrame | None = None,
) -> dict[str, str]:
    """Write the opportunity panel with its off-ball columns, and its coverage summary.

    ``panel`` defaults to :func:`load_offball_panel` (z_q active); a prebuilt
    panel needs the columns :data:`OPPORTUNITY_PANEL_COLUMNS`. Writes into
    ``output_dir`` (default ``output/scenarios/``, created when missing):

    ``opportunity_panel.csv``
        :func:`opportunity_panel_table` of the panel: one row per (chance,
        offensive player), zero-touch rows included. Missing values and
        undefined tiers are empty fields.
    ``opportunity_coverage.csv``
        :func:`opportunity_coverage` of the panel, then ``extra_coverage_rows``
        (:func:`append_coverage_rows`), the hook for rows of later tasks.

    Both tables are built and checked before either file is written, so a
    failed check writes nothing. Writing the same panel again gives the same
    bytes. ``tier_coverage.csv`` is not touched. Returns the paths written,
    keyed ``"opportunity_panel"`` and ``"opportunity_coverage"``.

    To write the outputs of the 10 tracked games::

        python -c "from scenarios.offball import write_opportunity_panel; write_opportunity_panel()"
    """
    if panel is None:
        panel = load_offball_panel()
    table = opportunity_panel_table(panel)
    coverage = append_coverage_rows(opportunity_coverage(table), extra_coverage_rows)
    output_dir = os.fspath(output_dir)
    paths = {
        "opportunity_panel": os.path.join(output_dir, OPPORTUNITY_PANEL_FILE),
        "opportunity_coverage": os.path.join(output_dir, OPPORTUNITY_COVERAGE_FILE),
    }
    os.makedirs(output_dir, exist_ok=True)
    table.to_csv(paths["opportunity_panel"], index=False)
    coverage.to_csv(paths["opportunity_coverage"], index=False)
    return paths


def player_possession_table(
    opportunity: pd.DataFrame,
    events: Mapping[int, Mapping[str, list]],
    shots: ShotTable,
    anomaly: str = "q",
) -> pd.DataFrame:
    """The player-possession panel in the layout of ``player_possession_panel.csv``.

    ``opportunity`` is the opportunity panel (:func:`opportunity_panel_table`)
    and ``events`` the dynamic events it was built from;
    ``scenarios.opportunity.build_player_possession_panel`` derives the panel
    and carries ``teammate_usage``, ``n_usage_teammates`` and ``n_teammates``
    from the player's first chance of the possession, so the mechanism
    diagnostic can add the lineup control to ``touches_per_100_poss``.
    :func:`attach_anomaly_definitions` then adds ``group``, ``k`` and both
    anomaly definitions from the player's shots released before the
    possession start, with ``anomaly`` (``"q"`` or ``"season"``) copied into
    the unsuffixed columns. Columns :data:`PLAYER_POSSESSION_PANEL_COLUMNS`;
    rows sorted by :data:`PLAYER_POSSESSION_SORT_COLUMNS` with a fresh index.

    Raises ``ValueError`` for an unknown ``anomaly``, a repeated (game,
    possession, player), or a model or anomaly column missing
    (:func:`_check_derived_panel`).
    """
    _check_anomaly(anomaly)
    panel = attach_anomaly_definitions(
        build_player_possession_panel(opportunity, events), shots, anomaly
    )
    table = _derived_layout(panel, PLAYER_POSSESSION_PANEL_COLUMNS, PLAYER_POSSESSION_PANEL)
    table = table.sort_values(list(PLAYER_POSSESSION_SORT_COLUMNS), kind="mergesort")
    table = table.reset_index(drop=True)
    _check_derived_panel(table, PLAYER_POSSESSION_PANEL, PLAYER_POSSESSION_KEYS, anomaly)
    return table


def person_second_table(person_second: pd.DataFrame, anomaly: str = "q") -> pd.DataFrame:
    """The person-second panel in the layout of ``person_second_panel.csv``.

    ``person_second`` is ``scenarios.opportunity.build_person_second_panel`` of
    the opportunity panel (chance-start clock), carrying the follow-up flag,
    ``group``, ``k`` and both anomaly definitions. Returns the columns
    :data:`PERSON_SECOND_FILE_COLUMNS`, rows sorted by
    :data:`PERSON_SECOND_SORT_COLUMNS` with a fresh index; the columns left
    out repeat per-player-chance values of ``opportunity_panel.csv``.

    Raises ``ValueError`` when a column is missing, a (game, chance, player,
    bin) repeats, or the unsuffixed anomaly columns do not copy ``anomaly``.
    """
    _check_anomaly(anomaly)
    missing = [c for c in PERSON_SECOND_FILE_COLUMNS if c not in person_second.columns]
    if missing:
        raise ValueError(f"The person-second panel lacks columns {missing}.")
    table = person_second.loc[:, list(PERSON_SECOND_FILE_COLUMNS)]
    table = table.sort_values(list(PERSON_SECOND_SORT_COLUMNS), kind="mergesort")
    table = table.reset_index(drop=True)
    _check_derived_panel(table, PERSON_SECOND_PANEL, PERSON_SECOND_KEYS, anomaly)
    return table


def derived_coverage_rows(
    opportunity: pd.DataFrame,
    possession: pd.DataFrame,
    person_second: pd.DataFrame,
    time_bin_cap: int = TIME_BIN_CAP,
) -> pd.DataFrame:
    """Coverage rows for the derived panels, appended to ``opportunity_coverage.csv``.

    ``opportunity`` is the opportunity panel, ``possession`` the
    player-possession panel derived from it and ``person_second`` the full
    output of ``scenarios.opportunity.build_person_second_panel`` for it
    (chance-start clock, ``time_bin_cap``). Every row has ``source`` ``event``,
    no missing value (``n_nonnull == n_rows``) and ``primary`` True exactly on
    the ``all`` population. Flags give the count in ``n_ones`` and the share
    in ``mean``; counts give their value distribution. The ``population``
    names the unit counted in ``n_rows``:

    ``opportunity`` / ``zero_touch`` (``usable``, ``non_usable``, ``all``)
        Flag: the player-chance has no touch (``any_touch == 0``). The rows
        are kept in the panel; ``mean`` is the zero-touch
        share.
    ``player_possession`` / ``touches_per_100_poss`` (``all``)
        The registered outcome over the (possession, player) rows: the touches
        per on-court possession. ``distribution`` lists the values, so the
        touch total is the sum of ``value * count``; it must equal the
        opportunity panel's ``touch_count`` total.
    ``player_possession`` / ``n_chances`` (``all``)
        The possession's chances the player is on court for.
    ``person_second`` / ``first_touch_hazard`` (``all``; ``time_bin_cap``)
        The registered outcome over the bin rows: ``n_rows`` bins and
        ``n_ones`` events. The ``time_bin_cap`` population holds the bins at
        the last ``time_bin`` level and their events.
    ``person_second`` / ``time_bin`` (``all``)
        The hazard's time factor: bin rows per level.
    ``person_second`` / ``time_bin_pooled`` (``all``)
        Flag: ``bin_index > time_bin_cap``, the bins the cap pools into the
        last level.
    ``person_second`` / ``censored``, ``first_touch_before_clock``, ``first_touch_after_end``, ``end_not_after_start`` (``player_chance``)
        Flags over the player-chances: no touch (censored at the chance end),
        a first touch before the chance start (placed in bin 0) or after the
        chance end (placed in the last bin), and a chance that ends at or
        before its start (one bin).
    ``person_second`` / ``end_not_after_start`` (``chance``)
        The same flag over the chances with player-chances.

    The counts are checked against
    ``scenarios.opportunity.person_second_summary``; a disagreement raises
    ``RuntimeError``.
    """
    cap = int(time_bin_cap)
    rows: list[dict[str, Any]] = []

    usable = _flag_values(opportunity, "usable")
    zero_touch = (_float_values(opportunity, "any_touch") == 0.0).astype(float)
    for population, member in (
        ("usable", usable), ("non_usable", ~usable), ("all", np.ones(len(opportunity), dtype=bool)),
    ):
        rows.append(_derived_row(
            OPPORTUNITY_PANEL, "zero_touch", zero_touch[member], "flag", "descriptive", population,
        ))

    touches = _float_values(possession, "touches_per_100_poss")
    opportunity_touches = float(_float_values(opportunity, "touch_count").sum())
    if float(touches.sum()) != opportunity_touches:
        raise RuntimeError(
            f"The player-possession panel has {touches.sum():.0f} touches, the opportunity panel "
            f"{opportunity_touches:.0f}."
        )
    rows.append(_derived_row(
        PLAYER_POSSESSION_PANEL, "touches_per_100_poss", touches, "count", "outcome", "all",
        registered=True, distribution=True,
    ))
    rows.append(_derived_row(
        PLAYER_POSSESSION_PANEL, "n_chances", _float_values(possession, "n_chances"), "count",
        "descriptive", "all", distribution=True,
    ))

    hazard = _float_values(person_second, "first_touch_hazard")
    bin_index = _float_values(person_second, "bin_index")
    time_bin = _float_values(person_second, "time_bin")
    at_cap = time_bin == cap
    pooled = bin_index > cap
    rows.append(_derived_row(
        PERSON_SECOND_PANEL, "first_touch_hazard", hazard, "flag", "outcome", "all", registered=True,
    ))
    rows.append(_derived_row(
        PERSON_SECOND_PANEL, "first_touch_hazard", hazard[at_cap], "flag", "outcome",
        TIME_BIN_CAP_POPULATION, registered=True,
    ))
    rows.append(_derived_row(
        PERSON_SECOND_PANEL, "time_bin", time_bin, "count", "descriptive", "all", distribution=True,
    ))
    rows.append(_derived_row(
        PERSON_SECOND_PANEL, "time_bin_pooled", pooled.astype(float), "flag", "descriptive", "all",
    ))
    heads = person_second.loc[bin_index == 0.0]
    touched = _float_values(heads, "any_touch") == 1.0
    first = _float_values(heads, "first_touch_frame")
    clock = _float_values(heads, "clock_start_frame")
    end = _float_values(heads, "chance_endFrame")
    player_chance_flags = {
        "censored": ~touched,
        "first_touch_before_clock": touched & (first < clock),
        "first_touch_after_end": touched & (first > end),
        "end_not_after_start": end <= clock,
    }
    for measure, flag in player_chance_flags.items():
        rows.append(_derived_row(
            PERSON_SECOND_PANEL, measure, flag.astype(float), "flag", "descriptive",
            PLAYER_CHANCE_POPULATION,
        ))
    chance_flag = (
        heads.assign(_flag=player_chance_flags["end_not_after_start"])
        .groupby(["gameId", "chanceId"], sort=True)["_flag"].any()
        .to_numpy(dtype=float)
    )
    rows.append(_derived_row(
        PERSON_SECOND_PANEL, "end_not_after_start", chance_flag, "flag", "descriptive",
        CHANCE_POPULATION,
    ))

    summary = person_second_summary(opportunity, person_second, cap)
    observed = {
        "player_chances": len(heads),
        "rows": len(person_second),
        "events": int(hazard.sum()),
        "censored_player_chances": int(player_chance_flags["censored"].sum()),
        "first_touch_before_clock": int(player_chance_flags["first_touch_before_clock"].sum()),
        "first_touch_after_end": int(player_chance_flags["first_touch_after_end"].sum()),
        "end_not_after_clock": int(player_chance_flags["end_not_after_start"].sum()),
        "rows_at_cap": int(at_cap.sum()),
        "rows_beyond_cap": int(pooled.sum()),
        "events_at_cap": int(hazard[at_cap].sum()),
    }
    disagree = {k: (v, summary[k]) for k, v in observed.items() if v != summary[k]}
    if disagree:
        raise RuntimeError(f"Person-second coverage counts disagree with person_second_summary: {disagree}.")
    return pd.DataFrame(rows, columns=list(OPPORTUNITY_COVERAGE_COLUMNS))


def derived_tier_rows(
    opportunity: pd.DataFrame, possession: pd.DataFrame, person_second: pd.DataFrame
) -> pd.DataFrame:
    """``tier_coverage.csv`` rows of the opportunity panel and both derived panels.

    Counts, for each panel and each definition of
    ``scenarios.anomaly.ANOMALY_DEFINITIONS``, the rows per tier from the
    panel's suffixed columns (``tier_q``/``n_prior_q``,
    ``tier_season``/``n_prior_season``) with ``scenarios.coverage.tier_counts``.
    """
    tables = [
        tier_counts(panel, name, definition, tier_col=f"tier_{definition}",
                    n_prior_col=f"n_prior_{definition}")
        for name, panel in (
            (OPPORTUNITY_PANEL, opportunity),
            (PLAYER_POSSESSION_PANEL, possession),
            (PERSON_SECOND_PANEL, person_second),
        )
        for definition in ANOMALY_DEFINITIONS
    ]
    return pd.concat(tables, ignore_index=True)


def write_opportunity_outputs(
    output_dir: str | os.PathLike = OUTPUT_DIR,
    hotness: pd.DataFrame | str | os.PathLike | None = None,
    tracking_dir: str | None = None,
    events_dir: str | None = None,
    aggregates_path: str | os.PathLike | None = None,
    anomaly: str = "q",
    clock: str = CHANCE_START_CLOCK,
) -> dict[str, str]:
    """Write the opportunity panel, both derived panels and their coverage.

    Builds the off-ball opportunity panel once (as :func:`load_offball_panel`
    does, with ``anomaly`` active) and derives from it the player-possession
    panel (:func:`player_possession_table`) and the chance-start person-second
    panel (``scenarios.opportunity.build_person_second_panel``, checked against
    the events). ``clock`` selects ``chance_start`` (primary) or ``frontcourt``
    (sensitivity) for the person-second panel. Both derived panels carry the active anomaly unsuffixed, the
    ``_q`` and ``_season`` copies and every ``scenarios.spec.PANEL_COLUMNS``
    column of their panel; a missing one raises ``ValueError``. Writes into
    ``output_dir`` (default ``output/scenarios/``):

    ``opportunity_panel.csv``, ``opportunity_coverage.csv``
        :func:`write_opportunity_panel`, with :func:`derived_coverage_rows`
        appended to the coverage (the zero-touch share and the derived panels'
        row and event counts).
    ``player_possession_panel.csv``
        :func:`player_possession_table`.
    ``person_second_panel.csv``
        :func:`person_second_table`.
    ``tier_coverage.csv``
        :func:`derived_tier_rows` through ``scenarios.coverage.update_tier_coverage``:
        the opportunity, player_possession and person_second rows for both
        definitions replace any earlier ones; other panels' rows are kept.

    Every table is built and checked before any file is written. The same
    inputs give the same bytes. Returns the paths written, keyed by
    ``opportunity_panel``, ``opportunity_coverage``,
    ``player_possession_panel``, ``person_second_panel`` and
    ``tier_coverage``.

    To write the outputs of the 10 tracked games::

        python -c "from scenarios.offball import write_opportunity_outputs; write_opportunity_outputs()"
    """
    _check_anomaly(anomaly)
    events, canonical, shots = _offball_inputs(hotness, events_dir)
    opportunity = opportunity_panel_table(_build_offball_panel(
        events, canonical, shots, anomaly, tracking_dir, events_dir, aggregates_path
    ))
    if not all(
        _same_values(opportunity[name], opportunity[f"{name}_{anomaly}"]) for name in ANOMALY_COLUMNS
    ):
        raise RuntimeError(f"The opportunity panel's unsuffixed anomaly is not {anomaly!r}.")
    possession = player_possession_table(opportunity, events, shots, anomaly)
    person_full = build_person_second_panel(opportunity, events, clock=clock)
    person = person_second_table(person_full, anomaly)
    extra = derived_coverage_rows(opportunity, possession, person_full)
    tiers = derived_tier_rows(opportunity, possession, person)
    output_dir = os.fspath(output_dir)
    paths = write_opportunity_panel(output_dir, panel=opportunity, extra_coverage_rows=extra)
    paths["player_possession_panel"] = os.path.join(output_dir, PLAYER_POSSESSION_PANEL_FILE)
    paths["person_second_panel"] = os.path.join(output_dir, PERSON_SECOND_PANEL_FILE)
    paths["tier_coverage"] = os.path.join(output_dir, TIER_COVERAGE_FILE)
    paths["opportunity_reconciliation"] = os.path.join(output_dir, "opportunity_reconciliation.csv")
    possession.to_csv(paths["player_possession_panel"], index=False)
    person.to_csv(paths["person_second_panel"], index=False)
    write_opportunity_reconciliation(
        paths["opportunity_reconciliation"], opportunity=opportunity, events=events, canonical=canonical
    )
    update_tier_coverage(paths["tier_coverage"], tiers)
    return paths


def _derived_layout(panel: pd.DataFrame, columns: tuple[str, ...], panel_name: str) -> pd.DataFrame:
    """``panel`` with exactly ``columns`` in order; a missing or extra column raises ``ValueError``."""
    missing = [c for c in columns if c not in panel.columns]
    if missing:
        raise ValueError(f"The {panel_name} panel lacks columns {missing}.")
    extra = [c for c in panel.columns if c not in columns]
    if extra:
        raise ValueError(f"The {panel_name} panel has unexpected columns {extra}.")
    return panel.loc[:, list(columns)]


def _check_derived_panel(
    table: pd.DataFrame, panel_name: str, keys: tuple[str, ...], anomaly: str
) -> None:
    """Raise ``ValueError`` unless a derived panel has its model and anomaly columns and unique keys.

    The model columns are ``scenarios.spec.PANEL_COLUMNS[panel_name]`` (outcome,
    controls, factors) plus ``group`` and ``k``; the anomaly columns are
    :data:`OPPORTUNITY_ANOMALY_COLUMNS`, with the unsuffixed ones equal to the
    ``_<anomaly>`` copies on every row.
    """
    needed = (*PANEL_COLUMNS[panel_name], "group", "k", *OPPORTUNITY_ANOMALY_COLUMNS)
    missing = [c for c in needed if c not in table.columns]
    if missing:
        raise ValueError(f"The {panel_name} panel lacks the model or anomaly columns {missing}.")
    mismatched = [
        name for name in ANOMALY_COLUMNS
        if not _same_values(table[name], table[f"{name}_{anomaly}"])
    ]
    if mismatched:
        raise ValueError(
            f"The {panel_name} panel's unsuffixed anomaly columns {mismatched} do not copy "
            f"the {anomaly!r} definition."
        )
    repeated = table.duplicated(list(keys))
    if repeated.any():
        first = next(table.loc[repeated, list(keys)].itertuples(index=False, name=None))
        raise ValueError(f"{int(repeated.sum())} {panel_name} rows repeat their keys, e.g. {first}.")


def _derived_row(
    panel_name: str,
    measure: str,
    values: np.ndarray,
    kind: str,
    role: str,
    population: str,
    *,
    registered: bool = False,
    distribution: bool = False,
) -> dict[str, Any]:
    """One coverage row of :func:`derived_coverage_rows` over fully known ``values``."""
    values = np.asarray(values, dtype=float)
    if np.isnan(values).any():
        raise ValueError(f"{panel_name}/{measure} has missing values.")
    _check_kind(measure, kind, values)
    n_rows = int(values.size)
    return {
        "panel": panel_name,
        "measure": measure,
        "role": role,
        "source": "event",
        "kind": kind,
        "registered": registered,
        "population": population,
        "primary": population == "all",
        "n_rows": n_rows,
        "n_nonnull": n_rows,
        "share_nonnull": 1.0 if n_rows else np.nan,
        **_summary_statistics(values, kind),
        "distribution": _distribution_text(values) if distribution else "",
        "n_offset_excluded": pd.NA,
        "n_offset_missing": pd.NA,
        "missing_reasons": "",
    }


class _GameIndex:
    """One game's chances, offensive rosters, ball-holding touches, received passes and matchups."""

    def __init__(self, game_id: int, game: Mapping[str, list]):
        absent = [table for table in REQUIRED_TABLES if table not in game]
        if absent:
            raise ValueError(f"Game {game_id}: the dynamic events have no tables {absent}.")
        self.chances: dict[str, Mapping[str, Any]] = {str(c["id"]): c for c in game["chances"]}

        roster: dict[str, list[int]] = defaultdict(list)
        for record in game["chance_players"]:
            chance_id, player = record.get("chanceId"), record.get("playerId")
            if not _is_true(record.get("offense")) or is_missing(chance_id) or is_missing(player):
                continue
            ids = roster[str(chance_id)]
            if int(player) not in ids:
                ids.append(int(player))
        self.roster: dict[str, list[int]] = dict(roster)

        holding: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
        for touch in game["touches"]:
            if _any_missing(touch, ("chanceId", "playerId", "startFrame", "endFrame")):
                continue
            chance_id = str(touch["chanceId"])
            chance = self.chances.get(chance_id)
            player = int(touch["playerId"])
            if chance is None or not self._on_offense(touch, chance, chance_id, player):
                continue
            start, end = int(touch["startFrame"]), int(touch["endFrame"])
            if end > start:
                holding[chance_id].append((start, end, player))
        self.holding = {c: sorted(intervals) for c, intervals in holding.items()}
        self.holding_starts = {c: [s for s, _, _ in v] for c, v in self.holding.items()}

        received: dict[tuple[str, int], list[int]] = defaultdict(list)
        for pass_record in game["passes"]:
            receiver = completed_pass_receiver(pass_record)
            if receiver is None or _any_missing(pass_record, ("chanceId", "startFrame")):
                continue
            key = (str(pass_record["chanceId"]), receiver)
            received[key].append(int(pass_record["startFrame"]))
        self.received = dict(received)

        assigned: dict[tuple[str, int], set[int]] = defaultdict(set)
        for interval in game["matchups"]:
            if _any_missing(interval, ("chanceId", "offPlayerId", "defPlayerId")):
                continue
            key = (str(interval["chanceId"]), int(interval["offPlayerId"]))
            assigned[key].add(int(interval["defPlayerId"]))
        self.matchup_defenders = {key: frozenset(ids) for key, ids in assigned.items()}

    def _on_offense(
        self, touch: Mapping[str, Any], chance: Mapping[str, Any], chance_id: str, player: int
    ) -> bool:
        """The toucher plays for the chance's offense: by team id, else by the offensive roster."""
        team, offense = touch.get("offTeamId"), chance.get("offTeamId")
        if not is_missing(team) and not is_missing(offense):
            return int(team) == int(offense)
        return player in self.roster.get(chance_id, ())

    def holder_at(self, chance_id: str, frame: int) -> int | None:
        """The offensive player holding the ball at ``frame`` in the chance, or None."""
        starts = self.holding_starts.get(chance_id)
        if not starts:
            return None
        intervals = self.holding[chance_id]
        for k in range(bisect.bisect_right(starts, frame) - 1, -1, -1):
            _, end, player = intervals[k]
            if frame < end:
                return player
        return None


def _chance_samples(
    game: int,
    chance_id: str,
    chance: Mapping[str, Any],
    index: _GameIndex,
    frames: Mapping[int, dict],
    signs: Mapping[tuple[int, int, int], int],
    cache: dict[tuple[int, int], dict[int, tuple[float, float]] | None],
) -> tuple[str, list[tuple[int, int, bool | None, dict | None]] | None]:
    """The chance's frontcourt rule and its samples with an offensive ball holder.

    Each sample is ``(j, holder, frontcourt, positions)``: the 1-second bin,
    the holder's raw id, True/False/None (unknown) for the frontcourt, and the
    frame's ``{playerId: (x, y)}`` (None when the frame is not loaded). The
    samples are None when the chance's frames are missing or inverted.
    """
    frontcourt_frame = chance.get("frontcourtFrame")
    rule = HOLDER_POSITION_RULE if is_missing(frontcourt_frame) else FRONTCOURT_FRAME_RULE
    bounds = _chance_bounds(chance)
    if bounds is None:
        return rule, None
    sign = None
    if rule == HOLDER_POSITION_RULE and not _any_missing(chance, ("period", "offTeamId")):
        sign = signs.get((game, int(chance["period"]), int(chance["offTeamId"])))
    samples = []
    start, end = bounds
    for j, frame_idx in enumerate(range(start, end + 1, SAMPLE_STEP_FRAMES)):
        holder = index.holder_at(chance_id, frame_idx)
        if holder is None:
            continue
        key = (game, frame_idx)
        if key not in cache:
            frame = frames.get(frame_idx)
            cache[key] = _positions(frame) if frame is not None else None
        positions = cache[key]
        if rule == FRONTCOURT_FRAME_RULE:
            frontcourt: bool | None = frame_idx >= int(frontcourt_frame)
        else:
            holder_xy = positions.get(holder) if positions else None
            frontcourt = None if sign is None or holder_xy is None else sign * holder_xy[0] < 0
        samples.append((j, holder, frontcourt, positions))
    return rule, samples


def _row_tracking(
    player: int,
    samples: list[tuple[int, int, bool | None, dict | None]] | None,
    defenders: list[int],
    pass_frames: Iterable[int],
    start: int | None,
) -> dict[str, float]:
    """Pressure, openness and pass measures of one row from its chance's samples."""
    out = {
        "denial_share": np.nan, "mean_defender_distance": np.nan, "tight_coverage_share": np.nan,
        "open_seconds": np.nan, "passes_while_open": np.nan, "passes_per_open_second": np.nan,
        "frontcourt_tracked_seconds": np.nan, "teammate_ball_seconds": 0, "tracked_seconds": 0,
    }
    if samples is None:  # no valid chance timeline
        return out
    teammate_ball = tracked = denials = tight = frontcourt = unknown_side = 0
    distance_total = 0.0
    open_bins: set[int] = set()
    for j, holder, in_frontcourt, positions in samples:
        if holder == player:
            continue
        teammate_ball += 1
        if not positions:
            continue
        player_xy, holder_xy = positions.get(player), positions.get(holder)
        defender_xy = [positions[d] for d in defenders if d in positions]
        if player_xy is None or holder_xy is None or not defender_xy:
            continue
        defender_xy = np.asarray(defender_xy, dtype=float)
        gaps = defender_xy - np.asarray(player_xy, dtype=float)
        nearest = float(np.min(np.hypot(gaps[:, 0], gaps[:, 1])))
        tracked += 1
        distance_total += nearest
        denials += bool(denial_mask(player_xy, holder_xy, defender_xy).any())
        tight += nearest <= TIGHT_COVERAGE_FT
        if in_frontcourt is None:
            unknown_side += 1
        elif in_frontcourt:
            frontcourt += 1
            if nearest > OPEN_FT:
                open_bins.add(j)

    out["teammate_ball_seconds"] = teammate_ball
    out["tracked_seconds"] = tracked
    if tracked:
        out["denial_share"] = denials / tracked
        out["mean_defender_distance"] = distance_total / tracked
        out["tight_coverage_share"] = tight / tracked
    if unknown_side == 0:
        out["frontcourt_tracked_seconds"] = float(frontcourt)
    if teammate_ball == 0 or (tracked and unknown_side == 0):
        passes = sum(
            1 for frame in pass_frames
            if frame >= start and (frame - start) // SAMPLE_STEP_FRAMES in open_bins
        )
        out["open_seconds"] = float(len(open_bins))
        out["passes_while_open"] = float(passes)
        out["passes_per_open_second"] = float(passes)
    return out


def _check_rows(
    opportunity: pd.DataFrame,
    games: np.ndarray,
    chance_ids: list[str],
    players: np.ndarray,
    indexes: Mapping[int, _GameIndex],
) -> None:
    """Raise unless each row's chance exists, lists the player on offense and starts at the
    row's ``reference_frame``."""
    unknown, off_roster, wrong_start = [], [], []
    reference = (
        opportunity["reference_frame"].to_numpy(dtype=float, na_value=np.nan)
        if "reference_frame" in opportunity.columns else None
    )
    rows = zip(games.tolist(), chance_ids, players.tolist())
    for i, (game, chance_id, player) in enumerate(rows):
        index = indexes[game]
        chance = index.chances.get(chance_id)
        if chance is None:
            unknown.append(f"{game}:{chance_id}")
            continue
        if int(player) not in index.roster.get(chance_id, ()):
            off_roster.append(f"{game}:{chance_id}:{player}")
        if reference is not None and (
            is_missing(chance.get("startFrame")) or reference[i] != float(chance["startFrame"])
        ):
            wrong_start.append(f"{game}:{chance_id}")
    if unknown:
        raise ValueError(
            f"{len(unknown)} opportunity rows name a chance missing from its game: "
            f"{unknown[:_EXAMPLES]}."
        )
    if off_roster:
        raise ValueError(
            f"{len(off_roster)} opportunity rows are not on their chance's offensive roster "
            f"(chance_players with offense = true): {off_roster[:_EXAMPLES]}."
        )
    if wrong_start:
        raise ValueError(
            f"{len(wrong_start)} opportunity rows have a reference_frame other than their chance's "
            f"startFrame: {wrong_start[:_EXAMPLES]}."
        )


def _chance_bounds(chance: Mapping[str, Any]) -> tuple[int, int] | None:
    """``(startFrame, endFrame)``, or None when either is missing or the end precedes the start."""
    start, end = chance.get("startFrame"), chance.get("endFrame")
    if is_missing(start) or is_missing(end) or int(end) < int(start):
        return None
    return int(start), int(end)


def _orientation_signs(orientation: pd.DataFrame) -> dict[tuple[int, int, int], int]:
    """``{(gameId, period, offTeamId): sign}`` for the rows of an orientation table with a sign."""
    columns = ["gameId", "period", "offTeamId", "sign"]
    missing = [c for c in columns if c not in orientation.columns]
    if missing:
        raise ValueError(f"The orientation table lacks columns {missing}.")
    return {
        (int(g), int(p), int(t)): int(s)
        for g, p, t, s in orientation.loc[:, columns].itertuples(index=False)
        if int(s) in (1, -1)
    }


def _usage_lookup(usage: pd.Series | Mapping[int, float]) -> dict[int, float]:
    """``{player id: usage}`` without missing ids or values."""
    return {int(k): float(v) for k, v in usage.items() if not is_missing(k) and not is_missing(v)}


def _positions(frame: Mapping[str, Any]) -> dict[int, tuple[float, float]]:
    """``{playerId: (x, y)}`` of every player with a finite position in a tracking frame."""
    out: dict[int, tuple[float, float]] = {}
    for side in ("homePlayers", "awayPlayers"):
        for player in frame.get(side) or ():
            xyz, player_id = player.get("xyz"), player.get("playerId")
            if is_missing(player_id) or not xyz or len(xyz) < 2:
                continue
            x, y = float(xyz[0]), float(xyz[1])
            if math.isfinite(x) and math.isfinite(y):
                out[int(player_id)] = (x, y)
    return out


def _points(values: ArrayLike, name: str) -> np.ndarray:
    points = np.asarray(values, dtype=float)
    if points.ndim == 0 or points.shape[-1] != 2:
        raise ValueError(
            f"{name} must hold [x, y] positions (last axis of length 2); got shape {points.shape}."
        )
    return points


def _location(value: Any) -> tuple[float, float] | None:
    """An event ``[x, y]`` as floats, or None when it is missing or malformed."""
    if is_missing(value) or isinstance(value, str):
        return None
    try:
        x, y = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _id_list(value: Any) -> list[int]:
    """Distinct player ids of a list field, in order; empty when missing."""
    if is_missing(value) or isinstance(value, str):
        return []
    ids: list[int] = []
    for item in value:
        if not is_missing(item) and int(item) not in ids:
            ids.append(int(item))
    return ids


def _any_missing(record: Mapping[str, Any], fields: Iterable[str]) -> bool:
    return any(is_missing(record.get(field)) for field in fields)


def _is_true(value: Any) -> bool:
    if is_missing(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_TEXT
    return bool(value)


def _check_anomaly(anomaly: str) -> None:
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(
            f"Unknown anomaly definition {anomaly!r}; expected one of {list(ANOMALY_DEFINITIONS)}."
        )


def _same_values(left: pd.Series, right: pd.Series) -> bool:
    """Equal values row by row, a missing value matching only a missing value."""
    a = left.to_numpy(dtype=object, na_value=None).tolist()
    b = right.to_numpy(dtype=object, na_value=None).tolist()
    return len(a) == len(b) and all(x == y for x, y in zip(a, b))


def _panel_layout(panel: pd.DataFrame) -> pd.DataFrame:
    """``panel`` with the columns :data:`OPPORTUNITY_PANEL_COLUMNS` in order; rows and index kept."""
    missing = [c for c in OPPORTUNITY_PANEL_COLUMNS if c not in panel.columns]
    if missing:
        raise ValueError(f"The opportunity panel lacks columns {missing}.")
    extra = [c for c in panel.columns if c not in OPPORTUNITY_PANEL_COLUMNS]
    if extra:
        raise ValueError(
            f"The opportunity panel has columns outside OPPORTUNITY_PANEL_COLUMNS: {extra}."
        )
    return panel.loc[:, list(OPPORTUNITY_PANEL_COLUMNS)]


def _registry_offsets() -> dict[str, str]:
    """``{measure: offset column}`` of the opportunity-panel registry measures with an offset."""
    return {
        m.name: m.offset
        for m in MEASURE_REGISTRY.values()
        if m.panel == OPPORTUNITY_PANEL and m.offset
    }


def _coverage_roles() -> dict[str, str]:
    """Role of each :data:`COVERAGE_KINDS` column, after checking the columns against the registry."""
    measures = [m for m in MEASURE_REGISTRY.values() if m.panel == OPPORTUNITY_PANEL]
    outcomes = {m.name for m in measures}
    offsets = {m.offset for m in measures if m.offset}
    uncovered = sorted((outcomes | offsets | {LINEUP_CONTROL}) - set(COVERAGE_KINDS))
    if uncovered:
        raise RuntimeError(f"COVERAGE_KINDS lacks the opportunity-panel model columns {uncovered}.")
    for m in measures:
        for column in (m.name, *((m.offset,) if m.offset else ())):
            if (column in COVERAGE_TRACKING_COLUMNS) != m.tracking:
                raise RuntimeError(
                    f"scenarios.spec marks {m.name!r} tracking={m.tracking}, but "
                    f"COVERAGE_TRACKING_COLUMNS {'lacks' if m.tracking else 'lists'} {column!r}."
                )
    return {
        column: (
            "outcome" if column in outcomes
            else "offset" if column in offsets
            else "lineup_control" if column == LINEUP_CONTROL
            else "descriptive"
        )
        for column in COVERAGE_KINDS
    }


def _check_exclusion_flag(panel: pd.DataFrame, measure: str, offset: str) -> None:
    """The panel's ``<measure>_excluded`` flag must be True exactly where the offset is 0."""
    flag_column = f"{measure}_excluded"
    absent = [c for c in (offset, flag_column) if c not in panel.columns]
    if absent:
        raise ValueError(f"opportunity_coverage needs the columns {absent} of {measure!r}.")
    flagged = _flag_values(panel, flag_column)
    zero = _float_values(panel, offset) == 0.0
    if not np.array_equal(flagged, zero):
        raise ValueError(
            f"{flag_column} must be True exactly where {offset} == 0: it is True on "
            f"{int(flagged.sum())} rows and {offset} is 0 on {int(zero.sum())}, and they "
            f"disagree on {int((flagged != zero).sum())}."
        )


def _flag_values(panel: pd.DataFrame, column: str) -> np.ndarray:
    """A True/False (or 0/1) column without missing values, as a bool array."""
    values = panel[column]
    if values.isna().any():
        raise ValueError(f"{column} has missing values; it must be True or False on every row.")
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.to_numpy(dtype=bool)
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isin(numbers, (0.0, 1.0)).all():
        raise ValueError(f"{column} must be True/False or 0/1 on every row.")
    return numbers == 1.0


def _float_values(panel: pd.DataFrame, column: str) -> np.ndarray:
    """A numeric column as floats, NaN for missing values."""
    return pd.to_numeric(panel[column]).to_numpy(dtype=float, na_value=np.nan)


def _missing_reasons(panel: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per row, why each off-ball column that can be missing is missing; None where it is not.

    Labels come from :data:`OFFBALL_MISSING_REASONS`, and a row takes the first
    one that applies (see :func:`opportunity_coverage`). Columns not listed
    here are never missing.
    """
    n_rows = len(panel)
    inverted = _float_values(panel, "chance_endFrame") < _float_values(panel, "reference_frame")
    no_teammate_ball = _float_values(panel, "teammate_ball_seconds") == 0.0
    untracked = _float_values(panel, "tracked_seconds") == 0.0
    holder_rule = (
        panel["frontcourt_source"].to_numpy(dtype=object, na_value=None) == HOLDER_POSITION_RULE
    )
    side_unknown = (
        ~untracked & holder_rule & np.isnan(_float_values(panel, "frontcourt_tracked_seconds"))
    )
    pressure = _first_reason(
        n_rows,
        ("inverted_chance", inverted),
        ("no_teammate_ball_second", no_teammate_ball),
        ("no_tracked_second", untracked),
    )
    openness = _first_reason(
        n_rows,
        ("inverted_chance", inverted),
        ("no_tracked_second", ~no_teammate_ball & untracked),
        ("unknown_frontcourt_side", side_unknown),
    )
    frontcourt = _first_reason(
        n_rows, ("inverted_chance", inverted), ("unknown_frontcourt_side", side_unknown)
    )
    usage = _first_reason(
        n_rows, ("no_usage_teammate", _float_values(panel, "n_usage_teammates") == 0.0)
    )
    matchup = _first_reason(
        n_rows, ("no_matchup_interval", _float_values(panel, "n_assigned_defenders") == 0.0)
    )
    return {
        "denial_share": pressure,
        "mean_defender_distance": pressure,
        "tight_coverage_share": pressure,
        "open_seconds": openness,
        "passes_while_open": openness,
        "passes_per_open_second": openness,
        "frontcourt_tracked_seconds": frontcourt,
        "teammate_usage": usage,
        "matchup_reassigned": matchup,
    }


def _first_reason(n_rows: int, *conditions: tuple[str, np.ndarray]) -> np.ndarray:
    """Object array holding, per row, the label of the first condition that holds, else None."""
    reason = np.full(n_rows, None, dtype=object)
    unset = np.ones(n_rows, dtype=bool)
    for label, condition in conditions:
        hit = unset & np.asarray(condition, dtype=bool)
        reason[hit] = label
        unset &= ~hit
    return reason


def _check_kind(measure: str, kind: str, known: np.ndarray) -> None:
    """Raise unless the known values of ``measure`` fit its kind."""
    if not np.isfinite(known).all():
        raise ValueError(f"{measure} holds infinite values.")
    if kind == "flag" and not np.isin(known, (0.0, 1.0)).all():
        raise ValueError(f"Flag {measure!r} holds values other than 0 and 1.")
    if kind == "count" and ((known < 0.0) | (known != np.floor(known))).any():
        raise ValueError(f"Count {measure!r} holds negative or fractional values.")


def _check_missing(measure: str, missing: np.ndarray, reason: np.ndarray | None) -> None:
    """Raise unless ``measure`` is missing exactly where a missing reason applies."""
    if reason is None:
        if missing.any():
            raise ValueError(
                f"{measure} is missing on {int(missing.sum())} rows, but it is never expected "
                "to be missing."
            )
        return
    explained = pd.notna(reason)
    unexplained = missing & ~explained
    if unexplained.any():
        raise ValueError(
            f"{measure} is missing on {int(unexplained.sum())} rows without a reason from "
            f"{list(OFFBALL_MISSING_REASONS)}."
        )
    contradicted = explained & ~missing
    if contradicted.any():
        raise ValueError(
            f"{measure} has a value on {int(contradicted.sum())} rows whose sample counts say it "
            "should be missing."
        )


def _summary_statistics(values: np.ndarray, kind: str) -> dict[str, Any]:
    """``mean``, ``min``, ``max``, ``n_ones`` and ``n_zeros`` of one population's known values."""
    if kind == "category":
        return {"mean": np.nan, "min": np.nan, "max": np.nan, "n_ones": pd.NA, "n_zeros": pd.NA}
    known = values.size > 0
    return {
        "mean": float(values.mean()) if known else np.nan,
        "min": float(values.min()) if known else np.nan,
        "max": float(values.max()) if known else np.nan,
        "n_ones": int((values == 1.0).sum()) if kind == "flag" else pd.NA,
        "n_zeros": int((values == 0.0).sum()),
    }


def _distribution_text(values: np.ndarray) -> str:
    """``value=count`` pairs joined by ``"; "``: numbers ascending, then the frontcourt rules."""
    counts = Counter(values.tolist())

    def order(value: Any) -> tuple:
        if isinstance(value, str):
            rank = _CATEGORY_ORDER.index(value) if value in _CATEGORY_ORDER else len(_CATEGORY_ORDER)
            return (1, rank, value)
        return (0, float(value), "")

    def label(value: Any) -> str:
        if isinstance(value, str):
            return value
        number = float(value)
        return str(int(number)) if number.is_integer() else repr(number)

    return "; ".join(f"{label(value)}={counts[value]}" for value in sorted(counts, key=order))


def _reason_text(reasons: np.ndarray) -> str:
    """``reason=count`` pairs in :data:`OFFBALL_MISSING_REASONS` order, joined by ``"; "``."""
    counts = Counter(reason for reason in reasons.tolist() if reason is not None)
    unknown = sorted(set(counts) - set(OFFBALL_MISSING_REASONS))
    if unknown:
        raise RuntimeError(
            f"Unknown missing reasons {unknown}; expected {list(OFFBALL_MISSING_REASONS)}."
        )
    return "; ".join(f"{r}={counts[r]}" for r in OFFBALL_MISSING_REASONS if counts[r])


def _coverage_layout(table: pd.DataFrame, what: str) -> pd.DataFrame:
    """``table`` with the columns :data:`OPPORTUNITY_COVERAGE_COLUMNS` in order and their dtypes."""
    unknown = [c for c in table.columns if c not in OPPORTUNITY_COVERAGE_COLUMNS]
    if unknown:
        raise ValueError(f"{what} has columns outside OPPORTUNITY_COVERAGE_COLUMNS: {unknown}.")
    absent = [c for c in COVERAGE_KEY_COLUMNS if c not in table.columns]
    if absent:
        raise ValueError(f"{what} lacks the key columns {absent}.")
    out = table.reindex(columns=list(OPPORTUNITY_COVERAGE_COLUMNS)).reset_index(drop=True)
    for column in _COVERAGE_TEXT_COLUMNS:
        out[column] = ["" if is_missing(v) else str(v) for v in out[column].tolist()]
    if (out.loc[:, list(COVERAGE_KEY_COLUMNS)] == "").to_numpy().any():
        raise ValueError(f"{what} has rows without a panel, measure or population.")
    return out.astype(_COVERAGE_DTYPES)

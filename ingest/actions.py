"""
"Preceding-action" tables.

Empirical finding from 191313_dynamic_events.json (see VALIDATION_REPORT.md
for the full numbers) that shapes the design here:

  * touchId is NOT unique within a single action table. e.g. `picks` has
    several touchIds that occur more than once (a ball handler can be
    screened more than once on the same touch -- re-screens / doubles).
  * A single touchId can also appear across MORE than one action table
    (e.g. a touch that includes a pick and then a drive off that pick).

Per the analysis plan's explicit instruction ("do not force one-to-many action
tables into the shot table ... choose an explicit representation rather
than silently duplicating shot rows"), we do NOT left-join the raw action
tables onto shots. Instead:

  1. We build one long/tidy table, `touch_actions_long`, with one row per
     action event across all 7 tables, tagged with its source table --
     this is the lossless representation. Every raw field is preserved.
  2. For the shot-level (wide, one-row-per-shot) table we attach only a
     small, deterministic summary per touchId:
       - n_actions_in_touch
       - action_types_in_touch (sorted, semicolon-joined)
       - primary_action_source / primary_action_id: the single action event
         (across all 7 tables) that ends latest but no later than the shot
         itself -- i.e. the action event temporally closest to producing
         the shot. Ties are broken deterministically (see _select_primary).
       - a handful of flattened, type-specific columns populated ONLY when
         that type is the primary action for that touch (so at most one of
         the pick_*/handoff_*/obs_*/drive_*/post_*/closeout_* groups is
         non-null for any given shot).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Any

import pandas as pd

from .loading import ACTION_TABLES

# Deterministic tie-break order when two action events end on the exact same
# frame (documented explicitly rather than left to dict/list ordering).
SOURCE_PRIORITY = {
    "closeouts": 0, "drives": 1, "posts": 2, "isolations": 3,
    "picks": 4, "handoffs": 5, "off_ball_screens": 6,
}

# generic-name -> (source_table, field_name) for the flattened primary-action columns
FLATTEN_SPEC = {
    "pick_bhrDefType": ("picks", "bhrDefType"),
    "pick_scrDefType": ("picks", "scrDefType"),
    "pick_locationType": ("picks", "locationType"),
    "pick_handoffPick": ("picks", "handoffPick"),
    "handoff_receiverDefType": ("handoffs", "receiverDefType"),
    "handoff_setterDefType": ("handoffs", "setterDefType"),
    "handoff_locationType": ("handoffs", "locationType"),
    "obs_cutterDefType": ("off_ball_screens", "cutterDefType"),
    "obs_screenerDefType": ("off_ball_screens", "screenerDefType"),
    "drive_category": ("drives", "category"),
    "drive_blowby": ("drives", "blowby"),
    "drive_direction": ("drives", "direction"),
    "drive_dribbleThrough": ("drives", "dribbleThrough"),
    "drive_endType": ("drives", "endType"),
    "iso_direct": ("isolations", "direct"),
    "post_section": ("posts", "section"),
    "post_dribbledInto": ("posts", "dribbledInto"),
    "closeout_startDistance": ("closeouts", "startDistance"),
    "closeout_endDistance": ("closeouts", "endDistance"),
    "closeout_touchDistance": ("closeouts", "touchDistance"),
    "closeout_direct": ("closeouts", "direct"),
}


def _event_end_frame(source_table: str, record: dict) -> Optional[int]:
    """A single comparable 'when did this action event finish' frame,
    since range-style tables (drives/isolations/posts/closeouts) use
    endFrame while point-style tables (picks/handoffs/off_ball_screens)
    use a single `frame`.
    """
    if "endFrame" in record and record["endFrame"] is not None:
        return record["endFrame"]
    return record.get("frame")


def build_touch_actions_long(dynamic_events: Dict[str, list], game_id: int) -> pd.DataFrame:
    """One row per action event across the 7 action-marking tables, tagged
    with source_table, for this single game. This is the lossless
    representation referenced from the shot table via touchId.
    """
    rows = []
    for tbl in ACTION_TABLES:
        for rec in dynamic_events[tbl]:
            row = {"source_table": tbl, "action_id": rec.get("id"), "gameId": game_id,
                   "touchId": rec.get("touchId"), "chanceId": rec.get("chanceId"),
                   "event_end_frame": _event_end_frame(tbl, rec)}
            # keep every raw field too, namespaced, for full fidelity
            for k, v in rec.items():
                row[f"raw_{k}"] = v
            rows.append(row)
    return pd.DataFrame(rows)


def diagnose_action_table_overlap(dynamic_events: Dict[str, list]) -> Dict[str, Any]:
    """Quantify the one-to-many relationship between action tables and
    touchId that motivates the design in this module
    table without first verifying their relationship to touchId").
    """
    from collections import Counter

    per_table = {}
    touch_to_tables: Dict[str, set] = {}
    for tbl in ACTION_TABLES:
        touch_ids = [r.get("touchId") for r in dynamic_events[tbl]]
        c = Counter(t for t in touch_ids if t is not None)
        n_null = sum(1 for t in touch_ids if t is None)
        dup_touch_ids = {k: v for k, v in c.items() if v > 1}
        per_table[tbl] = {
            "n_events": len(dynamic_events[tbl]),
            "n_distinct_touchId": len(c),
            "n_null_touchId": n_null,
            "n_touchId_with_multiple_events_in_same_table": len(dup_touch_ids),
        }
        for t in c:
            touch_to_tables.setdefault(t, set()).add(tbl)

    multi_table_touches = {t: sorted(s) for t, s in touch_to_tables.items() if len(s) > 1}
    return {
        "per_action_table": per_table,
        "n_touchIds_spanning_multiple_action_tables": len(multi_table_touches),
        "multi_table_touch_examples": dict(list(multi_table_touches.items())[:10]),
    }


def _select_primary(group: pd.DataFrame) -> pd.Series:
    """Given all action-table rows sharing one touchId, deterministically
    pick the single 'primary' (temporally last) action event.
    """
    g = group.copy()
    g["_prio"] = g["source_table"].map(SOURCE_PRIORITY).fillna(99)
    g = g.sort_values(by=["event_end_frame", "_prio", "action_id"], ascending=[False, True, True])
    return g.iloc[0]


def summarize_actions_per_touch(touch_actions_long: pd.DataFrame) -> pd.DataFrame:
    """Collapse touch_actions_long to one row per touchId with the
    deterministic summary fields described in the module docstring.
    Returns a DataFrame keyed by touchId (touchId is a plain column, not
    the index) so it merges cleanly onto the shot table.
    """
    if touch_actions_long.empty:
        cols = ["touchId", "n_actions_in_touch", "action_types_in_touch",
                "primary_action_source", "primary_action_id"] + list(FLATTEN_SPEC.keys())
        return pd.DataFrame(columns=cols)

    out_rows = []
    for touch_id, group in touch_actions_long.groupby("touchId"):
        primary = _select_primary(group)
        row: Dict[str, Any] = {
            "touchId": touch_id,
            "n_actions_in_touch": len(group),
            "action_types_in_touch": ";".join(sorted(group["source_table"].unique())),
            "primary_action_source": primary["source_table"],
            "primary_action_id": primary["action_id"],
        }
        for out_col, (src_tbl, field_name) in FLATTEN_SPEC.items():
            if primary["source_table"] == src_tbl:
                row[out_col] = primary.get(f"raw_{field_name}")
            else:
                row[out_col] = None
        out_rows.append(row)
    return pd.DataFrame(out_rows)

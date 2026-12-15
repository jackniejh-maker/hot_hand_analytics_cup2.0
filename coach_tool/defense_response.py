"""Does a defense change how it guards a shooter after the shooter gets hot?

The question a coach asks is concrete: "after a player makes two in a row, do
they guard him tighter?" This module answers it for one defense, one shooter
or the whole league, with an honest statement of how big a change the data
could have detected.

Method, in one paragraph. Each row is a moment the defense had to guard a
player: the start of a touch (tracking data, the primary measure) or a shot
(event data). A row is *hot* when the player's own earlier shots in the same
game meet a rule, for example a make streak of two or more. The statistic is
the defender-distance difference between hot and not-hot rows *within the same
player-game*, averaged over player-games. Its null distribution comes from the
project's within-player-game permutation engine (``permutation``): whole shots are
re-ordered inside each player-game, hotness is recomputed from the permuted
order, and the statistic is recomputed. That removes the bias that streak
measures carry in short sequences and gives an exact test of "this defense's
behaviour does not depend on the order of the shooter's makes".

Nothing here is new data: it reads the hotness dataset and the
Permutation stage tracking touch panel built by the existing pipeline.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from permutation.permutation import ShotTable
from permutation.tracking import attach_shot_context
from make_miss.inference import summarize_null

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOTNESS_CSV = os.path.join(PROJECT_ROOT, "output/hotness", "stage4_hotness_dataset.csv")
TOUCH_PANEL_CSV = os.path.join(PROJECT_ROOT, "output/permutation_tracking", "touch_panel.csv")
Z95 = 1.959963984540054
# Two-sided 5% test with 80% power under a normal approximation: 1.96 + 0.84.
MDE_MULTIPLIER = 2.8


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    source: str            # "touch" or "shot"
    column: str
    unit: str
    scale: float           # multiply the raw difference by this for display
    tighter_is_negative: bool
    practical_change: float  # smallest change, in display units, worth acting on
    note: str


METRICS: Dict[str, Metric] = {
    "catch_defender_ft": Metric(
        "catch_defender_ft", "Nearest defender at the catch", "touch",
        "tracking_defender_distance_start", "ft", 1.0, True, 1.0,
        "Measured when the player receives the ball, before he chooses a shot, so it reflects "
        "the defense rather than the shooter's shot selection. Primary measure.",
    ),
    "shot_defender_ft": Metric(
        "shot_defender_ft", "Nearest defender at the shot", "shot",
        "closestDefDist", "ft", 1.0, True, 1.0,
        "Measured at the shot. Hot shooters in this data take slightly longer shots, which are "
        "usually more open, so this mixes the shooter's choices with the defense's.",
    ),
    "shot_contested": Metric(
        "shot_contested", "Shot contested", "shot",
        "contested_flag", "pp", 100.0, False, 10.0,
        "Event-data contest flag; blocked shots are excluded because a block is always a contest.",
    ),
}

HOT_RULES = {
    "streak2": ("Made his last 2+ shots", "prior_make_streak", 2.0, 2),
    "streak3": ("Made his last 3+ shots", "prior_make_streak", 3.0, 3),
    "prev_make": ("Made his last shot", "prev_shot_make", 1.0, 1),
}


# --------------------------------------------------------------------------- data

def load_shots(path: Optional[str] = None) -> ShotTable:
    """Hotness stage shot table exactly as the permutation stage to 4.8 analyses build it."""
    from scenarios.opportunity import load_shot_table

    return load_shot_table(path or HOTNESS_CSV)


def _team_lookup(shots: ShotTable) -> pd.DataFrame:
    f = shots.frame
    cols = ["gameId", "canonical_player_id", "offTeamName", "defTeamName"]
    names = ["shooter_firstName", "shooter_lastName"]
    have = [c for c in names if c in f.columns]
    out = f[cols + have].drop_duplicates(["gameId", "canonical_player_id"]).copy()
    if have:
        out["player_name"] = out[have].fillna("").astype(str).agg(" ".join, axis=1).str.strip()
    else:
        out["player_name"] = out["canonical_player_id"].astype(str)
    return out[["gameId", "canonical_player_id", "offTeamName", "defTeamName", "player_name"]]


def build_rows(metric: Metric, shots: ShotTable, touch_panel: Optional[pd.DataFrame] = None,
               touch_path: Optional[str] = None) -> pd.DataFrame:
    """Rows to compare, each with its player-game ``group`` and prior-shot count ``k``.

    ``k`` counts the player's shots strictly before the row, so a row never sees
    its own shot or anything later.
    """
    if metric.source == "touch":
        if touch_panel is None:
            path = touch_path or TOUCH_PANEL_CSV
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"{path} not found. Build it with `python scripts/run_permutation_tracking.py` "
                    "(needs the local tracking files from Data/download_opendata_basketball.py)."
                )
            touch_panel = pd.read_csv(path)
        rows = attach_shot_context(touch_panel, shots)
        rows = rows.rename(columns={"touch_startFrame": "frame"})
        rows["value"] = pd.to_numeric(rows[metric.column], errors="coerce")
    else:
        f = shots.frame
        rows = pd.DataFrame({
            "gameId": f["gameId"].to_numpy(),
            "canonical_player_id": f["canonical_player_id"].to_numpy(),
            "period": f["period"].to_numpy(),
            "frame": f["startFrame"].to_numpy(),
            "group": shots.group_of,
            "k": shots.slot,
        })
        if metric.column == "contested_flag":
            blocked = f["blocked"].astype(str).str.lower().isin(["true", "1", "1.0"])
            contested = f["contested"].astype(str).str.lower().isin(["true", "1", "1.0"])
            known = f["contested"].notna()
            rows["value"] = np.where(known & ~blocked, contested.astype(float), np.nan)
        else:
            rows["value"] = pd.to_numeric(f[metric.column], errors="coerce").to_numpy()
    rows = rows[(rows["group"] >= 0) & rows["value"].notna()].copy()
    rows = rows.merge(_team_lookup(shots), on=["gameId", "canonical_player_id"], how="left")
    return rows.reset_index(drop=True)


# --------------------------------------------------------------------- statistic

def _hot_flags(flat: Dict[str, np.ndarray], flat_index: np.ndarray, rule: str) -> np.ndarray:
    _, column, threshold, _ = HOT_RULES[rule]
    values = flat[column][flat_index]
    return np.nan_to_num(values, nan=-1.0) >= threshold


def within_player_game_difference(value: np.ndarray, hot: np.ndarray, pg: np.ndarray,
                                  unit: np.ndarray, n_units: int) -> np.ndarray:
    """Hot minus not-hot mean of ``value`` inside each player-game, pooled per unit.

    Each player-game with at least one hot and one not-hot row contributes its
    difference with weight ``n_hot * n_not / (n_hot + n_not)`` (the precision
    weight of a difference in means). Returns one value per unit; NaN where no
    player-game contributes.
    """
    n_pg = int(pg.max()) + 1 if len(pg) else 0
    h = hot.astype(float)
    n_hot = np.bincount(pg, weights=h, minlength=n_pg)
    n_all = np.bincount(pg, minlength=n_pg).astype(float)
    n_not = n_all - n_hot
    s_hot = np.bincount(pg, weights=value * h, minlength=n_pg)
    s_all = np.bincount(pg, weights=value, minlength=n_pg)
    ok = (n_hot > 0) & (n_not > 0)
    diff = np.zeros(n_pg)
    diff[ok] = s_hot[ok] / n_hot[ok] - (s_all[ok] - s_hot[ok]) / n_not[ok]
    w = np.zeros(n_pg)
    w[ok] = n_hot[ok] * n_not[ok] / n_all[ok]
    pg_unit = np.zeros(n_pg, dtype=int)
    pg_unit[pg] = unit
    num = np.bincount(pg_unit, weights=w * diff, minlength=n_units)
    den = np.bincount(pg_unit, weights=w, minlength=n_units)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    finite = np.where(np.isfinite(p))[0]
    order = finite[np.argsort(p[finite])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def verdict(row: pd.Series, metric: Metric, alpha: float = 0.05) -> str:
    """Fixed reading rule, stated in advance so the tool cannot be steered by the result."""
    if not np.isfinite(row.get("estimate", np.nan)):
        return "No comparable possessions"
    if row["p_holm"] <= alpha:
        tighter = (row["estimate"] < 0) == metric.tighter_is_negative
        return "Responds: guards tighter" if tighter else "Responds: guards looser"
    if row["mde_80"] <= metric.practical_change:
        return f"No change detected (would have seen {row['mde_80']:.1f} {metric.unit})"
    return "Too little data to tell"


def defensive_response(rows: pd.DataFrame, shots: ShotTable, metric: Metric,
                       by: str = "defense", rule: str = "streak2",
                       n_permutations: int = 999, seed: int = 2026,
                       alpha: float = 0.05) -> pd.DataFrame:
    """Permutation test of the hot-vs-not-hot difference for each unit.

    ``by`` is ``"defense"`` (each defending team), ``"shooter"`` (each player,
    across his games) or ``"league"`` (everything pooled). p-values are rank-based
    two-sided with the +1 correction; Holm adjusts across units. ``mde_80`` is the
    change detectable with 80% power, approximated as 2.8 times the null SD.
    """
    if rule not in HOT_RULES:
        raise ValueError(f"rule must be one of {sorted(HOT_RULES)}")
    min_prior = HOT_RULES[rule][3]
    d = rows[rows["k"] >= min_prior].reset_index(drop=True)
    if d.empty:
        raise ValueError("No rows have enough earlier shots to be classified.")
    key = {"defense": "defTeamName", "shooter": "player_name", "league": None}[by]
    labels = d[key].fillna("unknown").to_numpy() if key else np.array(["All games"] * len(d))
    unit_names, unit = np.unique(labels, return_inverse=True)
    pg_names, pg = np.unique(d["group"].to_numpy(), return_inverse=True)
    value = d["value"].to_numpy(float) * metric.scale
    flat_index = shots.offsets[d["group"].to_numpy()] + d["k"].to_numpy()

    observed_hot = _hot_flags(shots.flat_exposures(None), flat_index, rule)
    observed = within_player_game_difference(value, observed_hot, pg, unit, len(unit_names))
    rng = np.random.default_rng(seed)
    draws = np.full((n_permutations, len(unit_names)), np.nan)
    for b in range(n_permutations):
        hot = _hot_flags(shots.flat_exposures(shots.draw(rng)), flat_index, rule)
        draws[b] = within_player_game_difference(value, hot, pg, unit, len(unit_names))

    out = []
    for j, name in enumerate(unit_names):
        sel = unit == j
        n_hot = int(observed_hot[sel].sum())
        base = {"unit": name, "n_rows": int(sel.sum()), "n_hot_rows": n_hot,
                "n_player_games": int(len(np.unique(pg[sel])))}
        null = draws[:, j]
        if not np.isfinite(observed[j]) or np.isfinite(null).sum() < 2:
            out.append({**base, "estimate": np.nan, "p_value": np.nan, "mde_80": np.nan})
            continue
        s = summarize_null(float(observed[j]), null)
        est = observed[j] - s["null_mean"]
        out.append({
            **base,
            "observed_raw": float(observed[j]),
            "null_mean": s["null_mean"],
            "estimate": float(est),
            "ci95_low": float(est - Z95 * s["null_sd"]),
            "ci95_high": float(est + Z95 * s["null_sd"]),
            "p_value": s["empirical_p_value_rank_based"],
            "n_permutations": s["n_permutations"],
            "mde_80": float(MDE_MULTIPLIER * s["null_sd"]),
        })
    res = pd.DataFrame(out)
    res["p_holm"] = _holm(res["p_value"].to_numpy()) if by != "league" else res["p_value"]
    res["verdict"] = [verdict(r, metric, alpha) for _, r in res.iterrows()]
    res.insert(1, "metric", metric.key)
    res.insert(2, "unit_of_display", metric.unit)
    res.insert(3, "hot_rule", rule)
    return res.sort_values(["p_holm", "unit"], na_position="last").reset_index(drop=True)


def player_game_timeline(rows: pd.DataFrame, shots: ShotTable, game_id: int,
                         player_id: int, metric: Metric) -> pd.DataFrame:
    """One player's game: each guarded moment with his make streak at that moment."""
    d = rows[(rows["gameId"] == game_id) & (rows["canonical_player_id"] == player_id)].copy()
    flat = shots.flat_exposures(None)
    idx = shots.offsets[d["group"].to_numpy()] + d["k"].to_numpy()
    d["make_streak"] = np.nan_to_num(flat["prior_make_streak"][idx], nan=0.0).astype(int)
    d["shots_before"] = d["k"]
    d["value_display"] = d["value"] * metric.scale
    return d.sort_values("frame")[["frame", "period", "shots_before", "make_streak", "value_display"]]


def shot_markers(shots: ShotTable, game_id: int, player_id: int) -> pd.DataFrame:
    f = shots.frame
    s = f[(f["gameId"] == game_id) & (f["canonical_player_id"] == player_id)]
    return pd.DataFrame({"frame": s["startFrame"].to_numpy(), "made": s["Y_raw"].to_numpy()})


def summarize_for_coaches(league: pd.Series, metric: Metric, rule: str) -> str:
    """Plain-language reading of the league-wide result."""
    who = HOT_RULES[rule][0].lower()
    est, lo, hi = league["estimate"], league["ci95_low"], league["ci95_high"]
    if metric.unit == "ft":
        change = f"{abs(est):.2f} ft {'closer' if est < 0 else 'farther'}"
    else:
        change = f"{abs(est):.1f} percentage points {'more' if est > 0 else 'less'} often"
    text = (
        f"Across {league['n_player_games']} player-games, when a player had {who}, "
        f"the {metric.label.lower()} was {change} than in his other possessions of the same game "
        f"(95% null-based interval {lo:+.2f} to {hi:+.2f} {metric.unit}, permutation p = {league['p_value']:.3f}). "
    )
    if league["p_value"] <= 0.05:
        text += "That is a detectable response at the 5% level."
    else:
        text += (f"That is not distinguishable from no response. With this much data, a change "
                 f"of about {league['mde_80']:.2f} {metric.unit} would have been detected 80% of the time.")
    return text

"""Pre-game scouting views that the ten provided games can honestly support.

Three views, each built on single shots, whole-season aggregates or league-wide
pooling rather than a per-team hot-versus-not split (which ten games cannot
resolve; see ``defense_response``):

1. **Was the run made of easy shots?** Every shot of a player's game with its
   expected make chance (the validated expected-make stage shot-quality model), and every
   run of 2+ straight makes summarised as "a typical shooter makes X of these N".
   A run of open looks points at the defense's coverage; a run of hard shots is
   shot-making. Descriptive only.
2. **Streaks happen anyway.** How often a shooter with a given season FG% and
   shot volume makes 2, 3 or 4 in a row by chance alone, plus a league check of
   how many runs the ten games produced against how many chance predicts.
3. **How each defense guards the catch.** Nearest-defender distance when a
   player receives the ball, compared with what the league would allow to the
   same kind of receiver in the same situation; and the shots each defense
   gives up. Most teams appear in one game, so every number is labelled with the
   opponent it was seen against.

Inputs are tables the pipeline already writes: the hotness dataset,
the hotness stage zone ability table (season aggregates, leave-this-game-out) and the
Permutation stage tracking touch panel. Nothing here downloads data.
"""
from __future__ import annotations

import os
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOTNESS_CSV = os.path.join(PROJECT_ROOT, "output/hotness", "stage4_hotness_dataset.csv")
ZONE_ABILITY_CSV = os.path.join(PROJECT_ROOT, "output/hotness", "stage4_player_ability_by_zone.csv")
TOUCH_PANEL_CSV = os.path.join(PROJECT_ROOT, "output/permutation_tracking", "touch_panel.csv")
Z95 = 1.959963984540054

# A run's reading compares its average expected make with the league's average
# expected make on made shots. Fixed in advance so a reading cannot be tuned.
RUN_READING_MARGIN = 0.10
# Chance-start types that begin from a live ball (the defense may not be set).
LIVE_BALL_STARTS = {"FGDRB", "FTDRB", "TO"}
OPEN_CONTEST_LEVELS = {"open", "light"}


def _missing(path: str, how: str) -> FileNotFoundError:
    return FileNotFoundError(f"{path} not found. Build it with `{how}`.")


def load_shot_frame(path: Optional[str] = None) -> pd.DataFrame:
    """Hotness stage shots, one row each, in game order for every player-game."""
    path = path or HOTNESS_CSV
    if not os.path.isfile(path):
        raise _missing(path, "python run_all.py")
    f = pd.read_csv(path, low_memory=False)
    return prepare_shot_frame(f)


def prepare_shot_frame(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    names = [c for c in ("shooter_firstName", "shooter_lastName") if c in f.columns]
    if names:
        f["player_name"] = f[names].fillna("").astype(str).agg(" ".join, axis=1).str.strip()
    else:
        f["player_name"] = f["canonical_player_id"].astype(str)
    if "player_game_shot_index" not in f.columns:
        f = f.sort_values(["gameId", "canonical_player_id", "startFrame"])
        f["player_game_shot_index"] = f.groupby(["gameId", "canonical_player_id"]).cumcount() + 1
    return f.sort_values(["gameId", "canonical_player_id", "player_game_shot_index"]).reset_index(drop=True)


def load_zone_ability(path: Optional[str] = None) -> pd.DataFrame:
    path = path or ZONE_ABILITY_CSV
    if not os.path.isfile(path):
        raise _missing(path, "python run_all.py")
    return pd.read_csv(path)


def load_touch_panel(path: Optional[str] = None) -> pd.DataFrame:
    path = path or TOUCH_PANEL_CSV
    if not os.path.isfile(path):
        raise _missing(path, "python scripts/run_permutation_tracking.py")
    return pd.read_csv(path)


def _clock(seconds_left: float) -> str:
    if not np.isfinite(seconds_left):
        return ""
    s = int(round(seconds_left))
    return f"{s // 60}:{s % 60:02d}"


def signed(value: float, digits: int = 1) -> str:
    """Signed number without a negative zero (-0.0 prints as +0.0)."""
    return f"{round(float(value), digits) + 0.0:+.{digits}f}"


def wilson(k: float, n: float) -> tuple[float, float]:
    """95% Wilson interval for a share; (nan, nan) when n is 0."""
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    z2 = Z95 ** 2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return (centre - half, centre + half)


# ======================================================== 1. was the run easy?

def made_shot_expectation(frame: pd.DataFrame) -> float:
    """League average expected make on shots that went in (the reference for runs).

    A few shots (26 of 1,459 here) carry no SkillCorner shot-quality fields and so
    no expected make; they are left out of every average and flagged where shown.
    """
    made = frame["Y_raw"] == 1
    return float(frame.loc[made, "p_primary"].mean(skipna=True))


def shot_quality_timeline(frame: pd.DataFrame, game_id: int, player_id: int) -> pd.DataFrame:
    """Every shot of one player's game with its expected make chance."""
    d = frame[(frame["gameId"] == game_id) & (frame["canonical_player_id"] == player_id)]
    d = d.sort_values("player_game_shot_index")
    made = d["Y_raw"].to_numpy(float)
    p = d["p_primary"].to_numpy(float)
    out = pd.DataFrame({
        "shot": d["player_game_shot_index"].to_numpy(int),
        "period": d["period"].to_numpy(),
        "clock": [_clock(x) for x in d["startGameClock"].to_numpy(float)],
        "zone": d["region"].fillna("").to_numpy() if "region" in d else "",
        "contest": d["contestLevel"].fillna("").to_numpy() if "contestLevel" in d else "",
        "expected_make": p,
        "made": made.astype(int),
        "makes_above_expected": np.cumsum(np.where(np.isfinite(p), made - p, 0.0)),
    })
    out["run_id"] = _run_ids(made)
    lengths = out.groupby("run_id")["shot"].transform("size")
    out["in_run_of_2plus"] = (out["run_id"] >= 0) & (lengths >= 2)
    return out.reset_index(drop=True)


def _run_ids(made: np.ndarray) -> np.ndarray:
    """Label each maximal run of consecutive makes 0, 1, ...; misses get -1."""
    ids = np.full(len(made), -1)
    run, prev = -1, False
    for i, m in enumerate(made):
        if m == 1:
            if not prev:
                run += 1
            ids[i] = run
        prev = m == 1
    return ids


def run_reading(mean_expected: float, reference: float, margin: float = RUN_READING_MARGIN) -> str:
    if mean_expected >= reference + margin:
        return "Easy looks"
    if mean_expected <= reference - margin:
        return "Tough shot-making"
    return "Typical makes"


def make_runs(frame: pd.DataFrame, min_length: int = 2, team: Optional[str] = None,
              side: str = "offense") -> pd.DataFrame:
    """One row per run of ``min_length``+ straight makes in a player-game.

    ``side="offense"`` keeps runs by ``team``'s players; ``"defense"`` keeps runs
    ``team`` gave up. The reading compares the run's average expected make with
    the league average expected make on made shots.
    """
    reference = made_shot_expectation(frame)
    d = frame
    if team is not None:
        d = d[d["offTeamName" if side == "offense" else "defTeamName"] == team]
    rows = []
    for (g, pid), s in d.groupby(["gameId", "canonical_player_id"], sort=True):
        s = s.sort_values("player_game_shot_index")
        made = s["Y_raw"].to_numpy(float)
        ids = _run_ids(made)
        for r in np.unique(ids[ids >= 0]):
            sel = ids == r
            if sel.sum() < min_length:
                continue
            run = s[sel]
            p_all = run["p_primary"].to_numpy(float)
            p = p_all[np.isfinite(p_all)]
            mean_p = float(p.mean()) if len(p) else np.nan
            contest = run["contestLevel"].astype(str).str.lower() if "contestLevel" in run else pd.Series([], dtype=str)
            rows.append({
                "gameId": g, "canonical_player_id": pid, "player": run["player_name"].iloc[0],
                "offTeamName": run["offTeamName"].iloc[0], "defTeamName": run["defTeamName"].iloc[0],
                "first_shot": int(run["player_game_shot_index"].iloc[0]),
                "last_shot": int(run["player_game_shot_index"].iloc[-1]),
                "length": int(sel.sum()),
                "expected_makes": mean_p * int(sel.sum()),
                "mean_expected": mean_p,
                "unrated_shots": int((~np.isfinite(p_all)).sum()),
                "open_or_light_share": float(contest.isin(OPEN_CONTEST_LEVELS).mean()) if len(contest) else np.nan,
                "game_shots": int(len(s)),
                "reading": run_reading(mean_p, reference) if len(p) >= 2 else "Too few rated shots",
            })
    cols = ["gameId", "canonical_player_id", "player", "offTeamName", "defTeamName", "first_shot",
            "last_shot", "length", "expected_makes", "mean_expected", "unrated_shots", "open_or_light_share",
            "game_shots", "reading"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["length", "mean_expected"], ascending=[False, False]).reset_index(drop=True)


def describe_run(row: pd.Series) -> str:
    return (f"{row['player']} made {row['length']} straight (shots {row['first_shot']}-{row['last_shot']} of "
            f"{row['game_shots']}) against {row['defTeamName']}. A typical shooter makes "
            f"{row['expected_makes']:.1f} of those {row['length']}: {row['reading'].lower()}.")


# ===================================================== 3. streaks happen anyway

def prob_run_at_least(p: Sequence[float] | float, k: int, n: Optional[int] = None) -> float:
    """Chance of at least one run of ``k``+ straight makes when each shot is independent.

    ``p`` is one make probability per shot in order, or a single probability with
    ``n`` shots. Exact dynamic programme over the current run length.
    """
    if np.isscalar(p):
        if n is None:
            raise ValueError("give n when p is a single probability")
        probs = np.full(int(n), float(p))
    else:
        probs = np.asarray(p, float)
    if k <= 0:
        return 1.0
    state = np.zeros(k)          # state[j]: no run of k yet, current run length j
    state[0] = 1.0
    done = 0.0
    for q in probs:
        nxt = np.zeros(k)
        nxt[0] = state.sum() * (1 - q)
        nxt[1:] = state[:-1] * q
        done += state[-1] * q
        state = nxt
    return float(done)


def one_game_in(prob: float) -> str:
    if not np.isfinite(prob) or prob <= 0:
        return "almost never"
    if prob >= 0.95:
        return "almost every game"
    n = 1 / prob
    return f"about 1 game in {n:.0f}" if n >= 1.5 else "most games"


def streak_card(frame: pd.DataFrame, team: Optional[str] = None, min_games_shots: int = 1,
                ks: Iterable[int] = (2, 3, 4)) -> pd.DataFrame:
    """Per shooter: how often chance alone produces runs at their season FG% and volume.

    Season FG% comes from SkillCorner's season aggregates (whole season, so it is
    not a ten-game estimate). Shots per game is the median in the provided games
    and is the noisy input; the dashboard lets a coach override it.
    """
    d = frame if team is None else frame[frame["offTeamName"] == team]
    rows = []
    for pid, s in d.groupby("canonical_player_id"):
        first = s.iloc[0]
        att, mk = first.get("player_season_attempts", np.nan), first.get("player_season_makes", np.nan)
        if not (np.isfinite(att) and att > 0):
            continue
        per_game = s.groupby("gameId").size()
        if per_game.sum() < min_games_shots:
            continue
        fg = mk / att
        n = int(round(per_game.median()))
        longest = 0
        for _, g in s.groupby("gameId"):
            ids = _run_ids(g.sort_values("player_game_shot_index")["Y_raw"].to_numpy(float))
            if (ids >= 0).any():
                longest = max(longest, int(np.bincount(ids[ids >= 0]).max()))
        row = {"canonical_player_id": pid, "player": first["player_name"], "team": first["offTeamName"],
               "season_fg_pct": fg, "season_attempts": int(att), "games_in_sample": int(len(per_game)),
               "shots_per_game": n, "longest_run_in_sample": longest}
        for k in ks:
            row[f"p_run{k}"] = prob_run_at_least(fg, k, n)
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["shots_per_game", "season_fg_pct"], ascending=False).reset_index(drop=True)


def streak_calibration(frame: pd.DataFrame, ks: Iterable[int] = (2, 3, 4), n_sim: int = 20000,
                       seed: int = 2026) -> pd.DataFrame:
    """League check: player-games with a run of k+ makes, observed vs chance.

    Chance uses each shot's own expected make (shot quality) in the order the
    shots were taken, so it already allows for players who take easy shots.
    The 95% range comes from simulating independent player-games.
    """
    rng = np.random.default_rng(seed)
    ks = list(ks)
    league_fg = float(frame["Y_raw"].mean())
    probs_sq = {k: [] for k in ks}
    probs_fg = {k: [] for k in ks}
    observed = {k: 0 for k in ks}
    for _, s in frame.groupby(["gameId", "canonical_player_id"]):
        s = s.sort_values("player_game_shot_index")
        made = s["Y_raw"].to_numpy(float)
        ids = _run_ids(made)
        longest = int(np.bincount(ids[ids >= 0]).max()) if (ids >= 0).any() else 0
        p = s["p_primary"].to_numpy(float)
        fg = s["player_prior_fg_pct"].iloc[0] if "player_prior_fg_pct" in s else np.nan
        if not np.isfinite(fg):
            fg = league_fg
        p = np.where(np.isfinite(p), p, fg)   # unrated shots: the player's season FG%
        for k in ks:
            observed[k] += int(longest >= k)
            probs_sq[k].append(prob_run_at_least(p, k))
            probs_fg[k].append(prob_run_at_least(fg, k, len(p)))
    rows = []
    for k in ks:
        pr = np.asarray(probs_sq[k])
        sims = (rng.random((n_sim, len(pr))) < pr).sum(axis=1)
        lo, hi = np.quantile(sims, [0.025, 0.975])
        rows.append({"run_length": k, "player_games": len(pr), "observed": observed[k],
                     "expected_shot_quality": float(pr.sum()), "range_low": float(lo), "range_high": float(hi),
                     "expected_season_fg": float(np.sum(probs_fg[k])),
                     "share_of_sims_at_or_above_observed": float((sims >= observed[k]).mean())})
    return pd.DataFrame(rows)


def calibration_verdict(cal: pd.DataFrame) -> str:
    """Plain reading of the league check: were streaks more common than luck?"""
    above = cal["observed"] > cal["range_high"]
    below = cal["observed"] < cal["range_low"]
    if above.any():
        ks = ", ".join(f"{int(k)}+" for k in cal.loc[above, "run_length"])
        return f"Runs of {ks} were more common than luck predicts, which is worth a closer look."
    if below.any():
        ks = ", ".join(f"{int(k)}+" for k in cal.loc[below, "run_length"])
        return f"Runs of {ks} were less common than luck predicts."
    return "Every count sits inside the range luck alone produces: no sign of extra streaks."


def describe_calibration(cal: pd.DataFrame) -> str:
    parts = []
    for _, r in cal.iterrows():
        parts.append(f"{int(r['observed'])} player-games had a run of {int(r['run_length'])}+ makes; "
                     f"chance alone predicts {r['expected_shot_quality']:.0f} "
                     f"(95% range {r['range_low']:.0f} to {r['range_high']:.0f})")
    return "; ".join(parts) + "."


# ================================================ 5. how each defense guards the catch

def _three_share(zone: pd.DataFrame) -> pd.DataFrame:
    """Each player-game's season share of attempts from three (leave this game out)."""
    z = zone.copy()
    z["is_three"] = z["zone_family"].astype(str).eq("three")
    tot = z.groupby(["gameId", "canonical_player_id"])["zone_prior_attempts"].sum()
    thr = z[z["is_three"]].groupby(["gameId", "canonical_player_id"])["zone_prior_attempts"].sum()
    out = (thr.reindex(tot.index).fillna(0) / tot.replace(0, np.nan)).rename("three_share").reset_index()
    return out


def attach_defense(touch: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Give each touch its offensive and defensive team.

    Uses the possession's shots first, then the receiver's own shots in that
    game. Touches by players who never shot in a possession without a shot stay
    unassigned and are dropped (the count is kept in ``attrs``).
    """
    t = touch.copy()
    by_pos = frame.drop_duplicates(["gameId", "possessionId"])[["gameId", "possessionId", "offTeamName", "defTeamName"]]
    by_player = frame.drop_duplicates(["gameId", "canonical_player_id"])[["gameId", "canonical_player_id", "offTeamName", "defTeamName"]]
    t = t.merge(by_pos, on=["gameId", "possessionId"], how="left")
    t = t.merge(by_player, on=["gameId", "canonical_player_id"], how="left", suffixes=("", "_player"))
    for c in ("offTeamName", "defTeamName"):
        t[c] = t[c].fillna(t[f"{c}_player"])
    t = t.drop(columns=["offTeamName_player", "defTeamName_player"])
    n_before = len(t)
    t = t[t["defTeamName"].notna()].reset_index(drop=True)
    t.attrs["unassigned_touches"] = n_before - len(t)
    return t


def _design(t: pd.DataFrame) -> np.ndarray:
    live = t["chance_startType"].astype(str).isin(LIVE_BALL_STARTS).astype(float)
    third = t["quarter_third"].astype(str)
    share = t["three_share"].to_numpy(float)
    missing = ~np.isfinite(share)
    share = np.where(missing, np.nanmean(share) if np.isfinite(share).any() else 0.0, share)
    return np.column_stack([
        np.ones(len(t)), share, missing.astype(float), live,
        (third == "middle").astype(float), (third == "closing").astype(float), (third == "OT").astype(float),
    ])


def catch_coverage_rows(touch: pd.DataFrame, frame: pd.DataFrame, zone: pd.DataFrame) -> pd.DataFrame:
    """Touches with the distance the league would give the same receiver and situation.

    ``expected_ft`` is a leave-one-game-out least-squares prediction from the
    receiver's season three-point attempt share, whether the chance began from a
    live ball, and the part of the quarter, so a defense's own game never sets
    its own expectation.
    """
    t = attach_defense(touch, frame)
    t = t.merge(_three_share(zone), on=["gameId", "canonical_player_id"], how="left")
    t["distance_ft"] = pd.to_numeric(t["tracking_defender_distance_start"], errors="coerce")
    t = t[t["distance_ft"].notna()].reset_index(drop=True)
    X, y, games = _design(t), t["distance_ft"].to_numpy(float), t["gameId"].to_numpy()
    expected = np.full(len(t), np.nan)
    for g in np.unique(games):
        train = games != g
        beta, *_ = np.linalg.lstsq(X[train], y[train], rcond=None)
        expected[~train] = X[~train] @ beta
    t["expected_ft"] = expected
    t["over_expected_ft"] = t["distance_ft"] - t["expected_ft"]
    return t


def _cluster_boot_mean(values: np.ndarray, clusters: np.ndarray, n_boot: int, rng) -> tuple[float, float]:
    names, idx = np.unique(clusters, return_inverse=True)
    sums = np.bincount(idx, weights=values, minlength=len(names))
    counts = np.bincount(idx, minlength=len(names)).astype(float)
    pick = rng.integers(0, len(names), size=(n_boot, len(names)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def coverage_reading(lo: float, hi: float, games: int = 1) -> str:
    """Fixed rule: tighter or looser only when the 95% range excludes zero."""
    where = " in this game" if games == 1 else f" across {games} games"
    if hi < 0:
        return "Tighter than expected" + where
    if lo > 0:
        return "Looser than expected" + where
    return "Within normal range"


def catch_coverage(rows: pd.DataFrame, n_boot: int = 2000, seed: int = 2026) -> pd.DataFrame:
    """Per defense: distance at the catch against the league expectation for the same catches.

    Interval: bootstrap over the receivers the defense guarded (player-games), so
    it allows for who happened to be on the floor. With one game per team it
    cannot cover the opponent's scheme or the game script, which the
    ``seen_against`` column names.
    """
    rng = np.random.default_rng(seed)
    out = []
    for team, d in rows.groupby("defTeamName"):
        opp = sorted(d["offTeamName"].dropna().unique())
        lo, hi = _cluster_boot_mean(d["over_expected_ft"].to_numpy(float),
                                    (d["gameId"].astype(str) + "|" + d["canonical_player_id"].astype(str)).to_numpy(),
                                    n_boot, rng)
        out.append({"defense": team, "games": int(d["gameId"].nunique()), "seen_against": ", ".join(opp),
                    "catches": int(len(d)), "mean_ft": float(d["distance_ft"].mean()),
                    "expected_ft": float(d["expected_ft"].mean()),
                    "over_expected_ft": float(d["over_expected_ft"].mean()), "ci95_low": lo, "ci95_high": hi,
                    "reading": coverage_reading(lo, hi, int(d["gameId"].nunique()))})
    res = pd.DataFrame(out).sort_values("over_expected_ft").reset_index(drop=True)
    res.attrs["league_mean_ft"] = float(rows["distance_ft"].mean())
    res.attrs["unassigned_touches"] = rows.attrs.get("unassigned_touches", 0)
    return res


def coverage_by_game(rows: pd.DataFrame) -> pd.DataFrame:
    """The same defense in different games: how much a one-game reading moves.

    Only defenses seen in two or more games appear. The spread between their
    games is the best available guide to how much of a one-game number is the
    game rather than the defense.
    """
    multi = rows.groupby("defTeamName")["gameId"].nunique()
    d = rows[rows["defTeamName"].isin(multi[multi > 1].index)]
    out = (d.groupby(["defTeamName", "gameId", "offTeamName"])
             .agg(catches=("over_expected_ft", "size"), over_expected_ft=("over_expected_ft", "mean"))
             .reset_index().rename(columns={"defTeamName": "defense", "offTeamName": "opponent"}))
    return out


def game_to_game_swing(by_game: pd.DataFrame) -> float:
    """Largest difference between two games of the same defense (ft); nan if none."""
    if by_game.empty:
        return np.nan
    spread = by_game.groupby("defense")["over_expected_ft"].agg(lambda x: x.max() - x.min())
    return float(spread.max())


def shots_allowed(frame: pd.DataFrame, n_boot: int = 2000, seed: int = 2026) -> pd.DataFrame:
    """Per defense: the shots it gave up, from event data.

    Expected FG% allowed is the average shot-quality make chance of the shots
    faced, so it describes the looks given up, not whether they went in.
    """
    rng = np.random.default_rng(seed)
    league_q = float(frame["p_primary"].mean(skipna=True))
    out = []
    for team, d in frame.groupby("defTeamName"):
        rated = d[d["p_primary"].notna()]
        p = rated["p_primary"].to_numpy(float)
        lo, hi = _cluster_boot_mean(p, (rated["gameId"].astype(str) + "|" + rated["possessionId"].astype(str)).to_numpy(),
                                    n_boot, rng)
        level = d["contestLevel"].astype(str).str.lower()
        known = d["contestLevel"].notna()
        open_k, n_known = int(level[known].isin(OPEN_CONTEST_LEVELS).sum()), int(known.sum())
        cs3 = d[(d["catchAndShoot"].astype(str).str.lower().isin(["true", "1", "1.0"]))
                & (d["three"].astype(str).str.lower().isin(["true", "1", "1.0"])) & known]
        cs3_open = int(cs3["contestLevel"].astype(str).str.lower().isin(OPEN_CONTEST_LEVELS).sum())
        o_lo, o_hi = wilson(open_k, n_known)
        c_lo, c_hi = wilson(cs3_open, len(cs3))
        out.append({"defense": team, "games": int(d["gameId"].nunique()),
                    "seen_against": ", ".join(sorted(d["offTeamName"].dropna().unique())),
                    "shots": int(len(d)), "expected_fg_allowed": float(p.mean()), "exp_low": lo, "exp_high": hi,
                    "actual_fg_allowed": float(d["Y_raw"].mean()),
                    "open_share": open_k / n_known if n_known else np.nan, "open_low": o_lo, "open_high": o_hi,
                    "cs3_shots": int(len(cs3)), "cs3_open_share": cs3_open / len(cs3) if len(cs3) else np.nan,
                    "cs3_open_low": c_lo, "cs3_open_high": c_hi})
    res = pd.DataFrame(out).sort_values("expected_fg_allowed").reset_index(drop=True)
    res.attrs["league_expected_fg"] = league_q
    level = frame["contestLevel"].dropna().astype(str).str.lower()
    res.attrs["league_open_share"] = float(level.isin(OPEN_CONTEST_LEVELS).mean())
    return res


def describe_coverage(row: pd.Series) -> str:
    direction = "closer" if row["over_expected_ft"] < 0 else "farther"
    games = "one game" if row["games"] == 1 else f"{row['games']} games"
    return (f"{row['defense']}: nearest defender at the catch {abs(row['over_expected_ft']):.2f} ft {direction} "
            f"than the league gives the same receivers and situations (95% range {row['ci95_low']:+.2f} to "
            f"{row['ci95_high']:+.2f} ft, {row['catches']} catches). {row['reading']}. Seen in {games} "
            f"against {row['seen_against']} only, so part of this may be that opponent's offense.")

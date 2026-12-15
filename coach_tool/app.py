"""Coach dashboard: hot streaks, for pre-game reports and game decisions.

    streamlit run coach_tool/app.py

Pick an opponent in the sidebar; every tab answers for that team.

- *Is this defense reacting?* whether the opponent guards a player differently
  after recent makes: estimate, test-inversion interval, the largest tightening
  still allowed, and a reading fixed in advance (``defense_response``).
- *Is the streak real?* how often the opponent's shooters make 2-4 straight by
  luck alone, and whether each run of makes came on easy looks or hard shots
  (``scouting``).
- *How they guard the catch* the opponent's distance at the catch against the
  league expectation for the same receivers, and the shots it gives up
  (``scouting``).

Everything shown is computed from the local SkillCorner files by the existing
pipeline; nothing is downloaded.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

from coach_tool import scouting as sc  # noqa: E402
from coach_tool.defense_response import (HOT_RULES, METRICS, build_rows, defensive_response,  # noqa: E402
                                         load_shots, summarize_for_coaches, tightening_bound)
from coach_tool.figures import (coverage_forest, response_forest, shot_quality_bars,  # noqa: E402
                                streak_odds_chart)

N_PERMUTATIONS = 999
SEED = 2026

st.set_page_config(page_title="Hot streaks: scouting and game decisions", layout="wide")


@st.cache_resource
def _shots():
    return load_shots()


@st.cache_data(show_spinner="Running the permutation test (about a minute the first time)...")
def _test(metric_key: str, by: str, rule: str) -> pd.DataFrame:
    shots = _shots()
    rows = build_rows(METRICS[metric_key], shots)
    return defensive_response(rows, shots, METRICS[metric_key], by=by, rule=rule,
                              n_permutations=N_PERMUTATIONS, seed=SEED)


@st.cache_data
def _frame() -> pd.DataFrame:
    return sc.load_shot_frame()


@st.cache_data
def _calibration() -> pd.DataFrame:
    return sc.streak_calibration(_frame())


@st.cache_data
def _coverage():
    rows = sc.catch_coverage_rows(sc.load_touch_panel(), _frame(), sc.load_zone_ability())
    return sc.catch_coverage(rows), sc.coverage_by_game(rows)


@st.cache_data
def _allowed() -> pd.DataFrame:
    return sc.shots_allowed(_frame())


def _reading_badge(text: str) -> None:
    if text.startswith("Responds"):
        st.error(f"**Reading: {text}**")
    elif text.startswith("No change"):
        st.success(f"**Reading: {text}**")
    else:
        st.warning(f"**Reading: {text}**")


st.title("Hot streaks: what ten games can tell a coach")
st.caption("Ten ACB 2025-26 games, SkillCorner data only. Most teams appear in one game, so every number "
           "comes with its range and the opponent it was seen against.")

try:
    frame = _frame()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
teams = sorted(frame["offTeamName"].dropna().unique())

with st.sidebar:
    st.header("Opponent")
    team = st.selectbox("Scouting report for", teams)
    st.divider()
    st.header("Reaction test")
    metric_key = st.selectbox("Measure", list(METRICS), format_func=lambda k: METRICS[k].label)
    rule = st.selectbox("Hot means", list(HOT_RULES),
                        format_func=lambda k: HOT_RULES[k][0].replace("his ", "their "))
    st.caption(f"{N_PERMUTATIONS} within-player-game permutations, seed {SEED}.")

tab_react, tab_streak, tab_catch = st.tabs(
    ["Is this defense reacting?", "Is the streak real?", "How they guard the catch"])

# ------------------------------------------------------------ is this defense reacting?
with tab_react:
    metric = METRICS[metric_key]
    try:
        league = _test(metric_key, "league", rule).iloc[0]
        table = _test(metric_key, "defense", rule)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    hot_text = HOT_RULES[rule][0].lower().replace("his ", "their ")
    st.markdown(f"Does **{team}** guard a player differently once that player has **{hot_text}**? Each player "
                "is compared with the same player in the same game, and the permutation test removes the bias "
                "that streaks carry in short games.")
    st.caption(metric.note)
    mine = table[table["unit"] == team]
    unit_word = "pp" if metric.unit == "pp" else "ft"
    for label, row in ((team, mine.iloc[0] if not mine.empty else None), ("All ten games", league)):
        st.subheader(label)
        if row is None or not np.isfinite(row.get("estimate", np.nan)):
            st.write("No comparable possessions for this defense.")
            continue
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hot minus not hot", f"{row['estimate']:+.2f} {unit_word}")
        c2.metric("95% interval", f"{row['ci95_low']:+.1f} to {row['ci95_high']:+.1f}")
        c3.metric("Tightening still allowed", f"up to {tightening_bound(row, metric):.1f} {unit_word}",
                  help="One-sided 95% bound: the largest tightening the data do not rule out.")
        c4.metric("Detectable change", f"{row['mde_80']:.1f} {unit_word}",
                  help="The shift this test catches 80% of the time.")
        _reading_badge(row["verdict"])
        st.write(summarize_for_coaches(row, metric, rule,
                                       who_guards=team if label == team else "defenses"))

    st.subheader("Every defense")
    st.pyplot(response_forest(table, league, metric,
                              f"{metric.label}: {hot_text} vs not, by defense", highlight=team))
    with st.expander("Table"):
        show = table.assign(bound=[tightening_bound(r, metric) for _, r in table.iterrows()])[
            ["unit", "n_rows", "n_hot_rows", "estimate", "ci95_low", "ci95_high", "bound",
             "p_value", "p_holm", "mde_80", "verdict"]].rename(columns={
                "unit": "Defense", "n_rows": "Moments", "n_hot_rows": "Hot moments", "estimate": "Estimate",
                "ci95_low": "Low", "ci95_high": "High", "bound": "Tightening allowed", "p_value": "p",
                "p_holm": "Holm p", "mde_80": "Detectable", "verdict": "Reading"})
        st.dataframe(show.style.format({"Estimate": "{:+.2f}", "Low": "{:+.2f}", "High": "{:+.2f}",
                                        "Tightening allowed": "{:.2f}", "p": "{:.3f}", "Holm p": "{:.3f}",
                                        "Detectable": "{:.2f}"}),
                     use_container_width=True, hide_index=True)
    with st.expander("How to use this in game prep"):
        st.markdown(
            "- **Responds: guards tighter** (Holm p at or below 0.05 across all defenses). The defense shades "
            "toward a player once they hit. After their makes, use them as a decoy or screener and attack the "
            "defender who left.\n"
            "- **Responds: guards looser.** The defense does not chase hot shooters. Keep running their actions.\n"
            "- **No change detected.** The whole 95% interval sits inside 1 ft (10 points for contests): plan "
            "for this defense to guard the same way all game.\n"
            "- **Too little data to tell.** One or two games cannot separate a reaction from noise. Use "
            "*tightening still allowed* as the worst case to prepare for, and check it on film.\n"
            "- Across the ten games, making recent shots did not predict making the next one, so feeding a hot "
            "shooter is not supported on its own; a defensive reaction is the part to exploit."
        )

# ------------------------------------------------------------ is the streak real?
with tab_streak:
    cal = _calibration()
    st.markdown(
        "Runs happen even when every shot is independent. Before calling a timeout or switching coverage "
        "because a player is 'hot', check two things: **how often luck alone produces that run** for this "
        "shooter, and **whether the run came on easy looks**, which points at your coverage rather than "
        "the shooter."
    )
    st.info("League check on the ten games: " + sc.describe_calibration(cal) + " " + sc.calibration_verdict(cal))

    st.subheader(f"{team}: chance of a run from luck alone")
    card = sc.streak_card(frame, team=team)
    if card.empty:
        st.write("No shooters with season totals.")
    else:
        left, right = st.columns([1, 2])
        k = left.radio("Run length", [2, 3, 4], index=1, format_func=lambda x: f"{x}+ straight makes")
        override = left.slider("Shots per game for every shooter (0 keeps each player's median here)", 0, 20, 0)
        if override:
            card = card.assign(shots_per_game=override)
            for kk in (2, 3, 4):
                card[f"p_run{kk}"] = [sc.prob_run_at_least(p, kk, override) for p in card["season_fg_pct"]]
        left.caption("Season FG% comes from SkillCorner's season totals, so it is not a ten-game estimate. "
                     "Shots per game is the noisy input.")
        right.pyplot(streak_odds_chart(card, k, f"{team}: chance of {k}+ straight makes in a game with no hot hand"))

    ref = sc.made_shot_expectation(frame)
    st.subheader(f"{team}: easy looks or shot-making?")
    st.markdown(
        f"Each shot carries its expected make chance from SkillCorner's shot-quality score. Made shots league-wide "
        f"average **{100 * ref:.0f}%**; a run reads *easy looks* at {100 * (ref + sc.RUN_READING_MARGIN):.0f}% or "
        f"more and *tough shot-making* at {100 * (ref - sc.RUN_READING_MARGIN):.0f}% or less (fixed in advance)."
    )
    side = st.radio("Runs", ["offense", "defense"], horizontal=True,
                    format_func=lambda s: f"made by {team}" if s == "offense" else f"given up by {team}")
    runs = sc.make_runs(frame, team=team, side=side)
    if runs.empty:
        st.write("No runs of two or more straight makes.")
    else:
        pick = st.selectbox("Run", range(len(runs)), format_func=lambda i: (
            f"{runs.loc[i, 'player']}: {runs.loc[i, 'length']} straight vs {runs.loc[i, 'defTeamName']} "
            f"({runs.loc[i, 'reading'].lower()})"))
        r = runs.loc[pick]
        tl = sc.shot_quality_timeline(frame, int(r["gameId"]), int(r["canonical_player_id"]))
        st.pyplot(shot_quality_bars(tl, f"{r['player']}, game {r['gameId']}: "
                                        f"{sc.signed(tl['makes_above_expected'].iloc[-1])} makes above a typical shooter"))
        st.write(sc.describe_run(r))
        with st.expander("All runs"):
            st.dataframe(
                runs[["player", "defTeamName", "first_shot", "last_shot", "length", "expected_makes",
                      "mean_expected", "unrated_shots", "reading"]]
                .rename(columns={"player": "Player", "defTeamName": "Against", "first_shot": "From shot",
                                 "last_shot": "To shot", "length": "Straight makes",
                                 "expected_makes": "Typical shooter makes", "mean_expected": "Avg expected",
                                 "unrated_shots": "Unrated shots", "reading": "Reading"})
                .style.format({"Typical shooter makes": "{:.1f}", "Avg expected": "{:.0%}"}),
                use_container_width=True, hide_index=True)
    st.caption("Descriptive only: one or two games per player cannot make anyone a streak shooter.")

# ------------------------------------------------------------ how they guard the catch
with tab_catch:
    try:
        cov, by_game = _coverage()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    swing = sc.game_to_game_swing(by_game)
    st.markdown(
        "Nearest defender when a player receives the ball (tracking), against what the league gives **the same "
        "kind of receiver** (season share of attempts from three) **in the same situation** (live-ball start, "
        "part of the quarter). Each game's expectation is fit on the other nine."
    )
    mine = cov[cov["defense"] == team]
    allowed = _allowed()
    a = allowed[allowed["defense"] == team]
    if not mine.empty:
        m = mine.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Distance at the catch vs expected", f"{sc.signed(m['over_expected_ft'], 2)} ft",
                  help="Negative: tighter than the league gives the same catches.")
        c2.metric("95% range", f"{m['ci95_low']:+.1f} to {m['ci95_high']:+.1f} ft")
        if not a.empty:
            c3.metric("Expected FG% allowed", f"{100 * a.iloc[0]['expected_fg_allowed']:.0f}%",
                      f"{100 * (a.iloc[0]['expected_fg_allowed'] - allowed.attrs['league_expected_fg']):+.0f} pts vs league",
                      delta_color="inverse")
            c4.metric("Catch-and-shoot 3s left open", f"{100 * a.iloc[0]['cs3_open_share']:.0f}%",
                      f"of {a.iloc[0]['cs3_shots']} shots", delta_color="off")
        _reading_badge(m["reading"])
        st.write(sc.describe_coverage(m))
    st.warning(
        f"Most defenses appear in one game, so a number here mixes the defense with that opponent's offense. "
        f"The defenses seen twice moved by up to {swing:.1f} ft between games: read a single-game number "
        "inside that range as a film cue, not a tendency."
    )
    st.pyplot(coverage_forest(cov, "Distance at the catch vs league expectation, by defense", highlight=team))
    with st.expander("Shots given up, every defense"):
        st.markdown(
            f"Expected FG% allowed is the average make chance of the shots a defense gave up (league "
            f"{100 * allowed.attrs['league_expected_fg']:.0f}%): the looks, not whether they went in. Open counts "
            f"*open* and *light* contests (league {100 * allowed.attrs['league_open_share']:.0f}%)."
        )
        st.dataframe(
            allowed[["defense", "seen_against", "shots", "expected_fg_allowed", "exp_low", "exp_high",
                     "actual_fg_allowed", "open_share", "cs3_shots", "cs3_open_share"]]
            .rename(columns={"defense": "Defense", "seen_against": "Seen against", "shots": "Shots",
                             "expected_fg_allowed": "Expected FG% allowed", "exp_low": "Low", "exp_high": "High",
                             "actual_fg_allowed": "Actual FG% allowed", "open_share": "Open share",
                             "cs3_shots": "Catch-and-shoot 3s", "cs3_open_share": "C&S 3s open"})
            .style.format({c: "{:.0%}" for c in ["Expected FG% allowed", "Low", "High", "Actual FG% allowed",
                                                 "Open share", "C&S 3s open"]}),
            use_container_width=True, hide_index=True)
    with st.expander("Same defense, different games"):
        st.dataframe(by_game.rename(columns={"defense": "Defense", "gameId": "Game", "opponent": "Opponent",
                                             "catches": "Catches", "over_expected_ft": "Difference"})
                     .style.format({"Difference": "{:+.2f}"}), use_container_width=True, hide_index=True)
    with st.expander("How to use this in game prep"):
        st.markdown(
            "- **Tighter than expected** at the catch: this defense crowds receivers. Plan back-cuts, "
            "catch-and-drive actions and screens that make the closer defender choose.\n"
            "- **Looser than expected**: it sags. Get shooters catching in rhythm; expect help from the gap.\n"
            "- **Within normal range**: no usable lean. Prepare from film.\n"
            "- Readings are fixed in advance (95% range excluding zero). The range is a bootstrap over the "
            "receivers they guarded; it does not cover the opponent's scheme or the game script."
        )

"""Coach dashboard: hot streaks, for pre-game reports and game decisions.

    streamlit run coach_tool/app.py

Four tabs:

- *Does the defense react?* the permutation test of whether defenses guard a
  player differently after recent makes (``defense_response``).
- *Was the run easy?* each shot's expected make chance, so a run of makes can be
  read as open looks or shot-making (``scouting``).
- *Streaks happen anyway* how often runs come from luck alone (``scouting``).
- *How they guard the catch* each defense's distance at the catch against the
  league expectation for the same receivers (``scouting``).

Everything shown is computed from the local SkillCorner files by the existing
pipeline; nothing is downloaded.
"""
from __future__ import annotations

import os
import sys
import warnings

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

from coach_tool import scouting as sc  # noqa: E402
from coach_tool.defense_response import (HOT_RULES, METRICS, build_rows, defensive_response,  # noqa: E402
                                         load_shots, player_game_timeline, shot_markers,
                                         summarize_for_coaches)
from coach_tool.figures import (coverage_forest, response_forest, shot_quality_bars,  # noqa: E402
                                streak_odds_chart, timeline)

st.set_page_config(page_title="Hot streaks: scouting and game decisions", layout="wide")


@st.cache_resource
def _shots():
    return load_shots()


@st.cache_data
def _rows(metric_key: str) -> pd.DataFrame:
    return build_rows(METRICS[metric_key], _shots())


@st.cache_data
def _test(metric_key: str, by: str, rule: str, n_perm: int) -> pd.DataFrame:
    return defensive_response(_rows(metric_key), _shots(), METRICS[metric_key], by=by,
                              rule=rule, n_permutations=n_perm, seed=2026)


@st.cache_data
def _frame() -> pd.DataFrame:
    return sc.load_shot_frame()


@st.cache_data
def _calibration() -> pd.DataFrame:
    return sc.streak_calibration(_frame())


@st.cache_data
def _coverage():
    rows = sc.catch_coverage_rows(sc.load_touch_panel(), _frame(), sc.load_zone_ability())
    return rows, sc.catch_coverage(rows), sc.coverage_by_game(rows)


@st.cache_data
def _allowed() -> pd.DataFrame:
    return sc.shots_allowed(_frame())


st.title("Hot streaks: what ten games can tell a coach")
st.caption("Ten ACB 2025-26 games, SkillCorner data only. Read every number with its interval; "
           "most teams appear in one game.")

try:
    frame = _frame()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
teams = sorted(frame["offTeamName"].dropna().unique())

with st.sidebar:
    st.header("Scouting report")
    team = st.selectbox("Opponent", teams)
    st.divider()
    st.header("Defensive reaction test")
    metric_key = st.selectbox("Measure", list(METRICS), format_func=lambda k: METRICS[k].label)
    rule = st.selectbox("Hot means", list(HOT_RULES), format_func=lambda k: HOT_RULES[k][0])
    by = st.radio("Break down by", ["defense", "shooter"], format_func=str.capitalize)
    n_perm = st.select_slider("Permutations", options=[199, 499, 999, 1999], value=499,
                              help="More permutations give finer p-values and take longer.")

tab_react, tab_easy, tab_luck, tab_catch = st.tabs(
    ["Does the defense react?", "Was the run easy?", "Streaks happen anyway", "How they guard the catch"])

# ------------------------------------------------------------ defensive reaction
with tab_react:
    metric = METRICS[metric_key]
    st.info(metric.note)
    try:
        league = _test(metric_key, "league", rule, n_perm).iloc[0]
        table = _test(metric_key, by, rule, n_perm)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    st.subheader("League-wide")
    c1, c2, c3 = st.columns(3)
    c1.metric("Hot minus not hot", f"{league['estimate']:+.2f} {metric.unit}")
    c2.metric("95% null-based interval", f"[{league['ci95_low']:+.1f}, {league['ci95_high']:+.1f}]")
    c3.metric("Detectable change (80% power)", f"{league['mde_80']:.2f} {metric.unit}")
    st.write(summarize_for_coaches(league, metric, rule))

    st.subheader(f"By {by}")
    st.pyplot(response_forest(table, league, metric,
                              f"{metric.label}: {HOT_RULES[rule][0].lower()} vs not, by {by}"))
    show = table[["unit", "n_rows", "n_hot_rows", "estimate", "ci95_low", "ci95_high",
                  "p_value", "p_holm", "mde_80", "verdict"]].rename(columns={
        "unit": by.capitalize(), "n_rows": "Moments", "n_hot_rows": "Hot moments", "estimate": "Estimate",
        "ci95_low": "Low", "ci95_high": "High", "p_value": "p", "p_holm": "Holm p",
        "mde_80": "Detectable", "verdict": "Reading"})
    st.dataframe(show.style.format({"Estimate": "{:+.2f}", "Low": "{:+.2f}", "High": "{:+.2f}",
                                    "p": "{:.3f}", "Holm p": "{:.3f}", "Detectable": "{:.2f}"}),
                 use_container_width=True, hide_index=True)

    with st.expander("How to use this in game prep"):
        st.markdown(
            "- **Responds: guards tighter** (Holm p at or below 0.05). The defense shades toward a player once he "
            "hits. After his makes, use him as a decoy or screener and attack the defender who left his man.\n"
            "- **Responds: guards looser.** The defense does not chase hot shooters. Keep running his actions.\n"
            "- **No change detected.** The test could have seen a change of the size shown and did not. Plan "
            "for this defense to guard him the same way all game.\n"
            "- **Too little data to tell.** One or two games cannot separate a real response from noise. Treat "
            "the estimate as a scouting note to check on film, not a tendency.\n"
            "- Across this project's ten games, making recent shots did not predict making the next one. Feeding "
            "a hot shooter is not supported by these data on its own; defensive reactions are the exploitable part."
        )

    st.subheader("One player's game")
    rows = _rows(metric_key)
    games = sorted(rows["gameId"].unique())
    g = st.selectbox("Game", games, key="react_game")
    players = rows[rows["gameId"] == g].groupby(["canonical_player_id", "player_name", "offTeamName"]).size()
    players = players.sort_values(ascending=False).reset_index()
    pick = st.selectbox("Player", range(len(players)), key="react_player",
                        format_func=lambda i: f"{players.loc[i, 'player_name']} ({players.loc[i, 'offTeamName']})")
    pid = int(players.loc[pick, "canonical_player_id"])
    moments = player_game_timeline(rows, _shots(), g, pid, metric)
    st.pyplot(timeline(moments, shot_markers(_shots(), g, pid), metric,
                       f"{players.loc[pick, 'player_name']}, game {g}"))
    st.caption("Descriptive only: a single game is far too small to test.")

# ------------------------------------------------------------ was the run easy?
with tab_easy:
    ref = sc.made_shot_expectation(frame)
    st.markdown(
        "Each shot carries its **expected make chance** from SkillCorner's shot-quality score, checked on "
        "games it was not fit to. A run of makes on shots a typical shooter usually makes points at the "
        "coverage: fix the looks, not the shooter. A run on hard shots is shot-making, and these games give "
        f"no sign it predicts the next shot. The league's made shots average **{100 * ref:.0f}%** expected; a "
        f"run reads *easy looks* at {100 * (ref + sc.RUN_READING_MARGIN):.0f}% or more and *tough shot-making* "
        f"at {100 * (ref - sc.RUN_READING_MARGIN):.0f}% or less (rule fixed in advance)."
    )
    side = st.radio("Runs", ["offense", "defense"], horizontal=True,
                    format_func=lambda s: f"made by {team}" if s == "offense" else f"given up by {team}")
    runs = sc.make_runs(frame, team=team, side=side)
    if runs.empty:
        st.write("No runs of two or more straight makes.")
    else:
        st.dataframe(
            runs[["player", "offTeamName", "defTeamName", "first_shot", "last_shot", "length",
                  "expected_makes", "mean_expected", "unrated_shots", "reading"]]
            .rename(columns={"player": "Player", "offTeamName": "Offense", "defTeamName": "Defense",
                             "first_shot": "From shot", "last_shot": "To shot", "length": "Straight makes",
                             "expected_makes": "Typical shooter makes", "mean_expected": "Avg expected",
                             "unrated_shots": "Unrated shots", "reading": "Reading"})
            .style.format({"Typical shooter makes": "{:.1f}", "Avg expected": "{:.0%}"}),
            use_container_width=True, hide_index=True)
    st.subheader("Shot by shot")
    d = frame[frame["offTeamName" if side == "offense" else "defTeamName"] == team]
    pg = (d.groupby(["gameId", "canonical_player_id", "player_name", "offTeamName"]).size()
           .sort_values(ascending=False).reset_index(name="shots"))
    pick = st.selectbox("Player-game", range(len(pg)), key="easy_pick",
                        format_func=lambda i: f"{pg.loc[i, 'player_name']} ({pg.loc[i, 'offTeamName']}), "
                                              f"game {pg.loc[i, 'gameId']}, {pg.loc[i, 'shots']} shots")
    tl = sc.shot_quality_timeline(frame, int(pg.loc[pick, "gameId"]), int(pg.loc[pick, "canonical_player_id"]))
    st.pyplot(shot_quality_bars(tl, f"{pg.loc[pick, 'player_name']}, game {pg.loc[pick, 'gameId']}: "
                                    f"{sc.signed(tl['makes_above_expected'].iloc[-1])} makes above a typical shooter"))
    st.dataframe(tl.drop(columns=["run_id"]).rename(columns={"in_run_of_2plus": "in run"})
                 .style.format({"expected_make": "{:.0%}", "makes_above_expected": "{:+.1f}"}),
                 use_container_width=True, hide_index=True)
    st.caption("Descriptive only: one game per player is far too small to call anyone a streak shooter.")

# ------------------------------------------------------------ streaks happen anyway
with tab_luck:
    cal = _calibration()
    st.markdown(
        "If every shot were independent, with no hot hand at all, runs would still happen. This tab shows how "
        "often, using each shooter's **season FG%** (SkillCorner's season totals) and a typical number of shots."
    )
    st.info("League check on these ten games: " + sc.describe_calibration(cal) + " " + sc.calibration_verdict(cal))
    k = st.radio("Run length", [2, 3, 4], index=1, horizontal=True, format_func=lambda x: f"{x}+ straight makes")
    card = sc.streak_card(frame, team=team)
    if card.empty:
        st.write("No shooters with season totals.")
    else:
        override = st.slider("Shots per game for every shooter (0 keeps each player's median in these games)",
                             0, 20, 0)
        if override:
            card = card.assign(shots_per_game=override)
            for kk in (2, 3, 4):
                card[f"p_run{kk}"] = [sc.prob_run_at_least(p, kk, override) for p in card["season_fg_pct"]]
        st.pyplot(streak_odds_chart(card, k, f"{team}: chance of {k}+ straight makes in a game with no hot hand"))
        show = card.assign(how_often=[sc.one_game_in(p) for p in card[f"p_run{k}"]])
        st.dataframe(
            show[["player", "season_fg_pct", "season_attempts", "shots_per_game", f"p_run{k}", "how_often",
                  "games_in_sample", "longest_run_in_sample"]]
            .rename(columns={"player": "Player", "season_fg_pct": "Season FG%", "season_attempts": "Season FGA",
                             "shots_per_game": "Shots per game", f"p_run{k}": f"Chance of {k}+ in a row",
                             "how_often": "By luck alone", "games_in_sample": "Games here",
                             "longest_run_in_sample": "Longest run here"})
            .style.format({"Season FG%": "{:.0%}", f"Chance of {k}+ in a row": "{:.0%}"}),
            use_container_width=True, hide_index=True)
    with st.expander("How to use this in game prep"):
        st.markdown(
            "- Before calling a timeout or switching coverage because a player is 'hot', check how often a run "
            "like that comes from luck for this shooter. For a high-volume shooter, three in a row is routine.\n"
            "- Season FG% covers every shot type; a shooter whose shot diet changes in a game will drift from it.\n"
            "- Shots per game is the noisy input: it comes from one or two games here. Use the slider to plan "
            "for the volume you expect."
        )

# ------------------------------------------------------------ how they guard the catch
with tab_catch:
    try:
        cov_rows, cov, by_game = _coverage()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    swing = sc.game_to_game_swing(by_game)
    st.markdown(
        "Nearest defender when a player receives the ball (tracking), against what the league gives **the same "
        "kind of receiver** (season share of attempts from three) **in the same situation** (live-ball start, "
        "part of the quarter). The expectation for each game is fit on the other nine."
    )
    st.warning(
        f"Most defenses appear in one game, against one opponent, so a number here mixes the defense with "
        f"that opponent's offense. The same defense moved by up to {swing:.1f} ft between its two games; "
        "treat a single-game reading inside that range as a film cue, not a tendency."
    )
    st.pyplot(coverage_forest(cov, "Distance at the catch vs league expectation, by defense", highlight=team))
    mine = cov[cov["defense"] == team]
    if not mine.empty:
        st.write(sc.describe_coverage(mine.iloc[0]))
    st.dataframe(
        cov[["defense", "games", "seen_against", "catches", "mean_ft", "expected_ft", "over_expected_ft",
             "ci95_low", "ci95_high", "reading"]]
        .rename(columns={"defense": "Defense", "games": "Games", "seen_against": "Seen against",
                         "catches": "Catches", "mean_ft": "Distance", "expected_ft": "Expected",
                         "over_expected_ft": "Difference", "ci95_low": "Low", "ci95_high": "High",
                         "reading": "Reading"})
        .style.format({"Distance": "{:.1f}", "Expected": "{:.1f}", "Difference": "{:+.2f}", "Low": "{:+.2f}",
                       "High": "{:+.2f}"}),
        use_container_width=True, hide_index=True)
    with st.expander("Same defense, different games"):
        st.dataframe(by_game.rename(columns={"defense": "Defense", "gameId": "Game", "opponent": "Opponent",
                                             "catches": "Catches", "over_expected_ft": "Difference"})
                     .style.format({"Difference": "{:+.2f}"}), use_container_width=True, hide_index=True)

    st.subheader("Shots given up")
    allowed = _allowed()
    st.markdown(
        f"Expected FG% allowed is the average make chance of the shots a defense gave up (league "
        f"{100 * allowed.attrs['league_expected_fg']:.0f}%): it describes the looks, not whether they went in. "
        f"Open share counts *open* and *light* contests (league {100 * allowed.attrs['league_open_share']:.0f}%)."
    )
    st.dataframe(
        allowed[["defense", "seen_against", "shots", "expected_fg_allowed", "exp_low", "exp_high",
                 "actual_fg_allowed", "open_share", "cs3_shots", "cs3_open_share", "cs3_open_low", "cs3_open_high"]]
        .rename(columns={"defense": "Defense", "seen_against": "Seen against", "shots": "Shots",
                         "expected_fg_allowed": "Expected FG% allowed", "exp_low": "Low", "exp_high": "High",
                         "actual_fg_allowed": "Actual FG% allowed", "open_share": "Open share",
                         "cs3_shots": "Catch-and-shoot 3s", "cs3_open_share": "C&S 3s open",
                         "cs3_open_low": "C&S low", "cs3_open_high": "C&S high"})
        .style.format({c: "{:.0%}" for c in ["Expected FG% allowed", "Low", "High", "Actual FG% allowed",
                                             "Open share", "C&S 3s open", "C&S low", "C&S high"]}),
        use_container_width=True, hide_index=True)
    with st.expander("How to use this in game prep"):
        st.markdown(
            "- **Tighter than expected** at the catch: this defense crowds receivers. Plan back-cuts, "
            "catch-and-drive actions and screens that make the closer defender choose.\n"
            "- **Looser than expected**: it sags. Get shooters catching in rhythm; expect help to come from "
            "the gap.\n"
            "- **Within normal range**: no usable lean. Prepare from film.\n"
            "- Readings are fixed in advance (95% range excluding zero). The range is a bootstrap over the "
            "receivers they guarded; it does not cover the opponent's scheme or the game script."
        )

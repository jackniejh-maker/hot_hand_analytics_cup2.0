"""Pre-game scouting report for one opponent, without a browser.

    python -m coach_tool.scouting_report --team "Real Madrid"

Writes ``output/coach_tool/scouting/<team>.md`` and three figures next to it:
the chance of 3+ straight makes for the opponent's shooters, how each defense
guards the catch (opponent highlighted), and the shot-by-shot view of the
opponent's longest run of makes.
"""
from __future__ import annotations

import argparse
import os
import re

from coach_tool import scouting as sc
from coach_tool.figures import coverage_forest, shot_quality_bars, streak_odds_chart

OUT_DIR = os.path.join(sc.PROJECT_ROOT, "output/coach_tool", "scouting")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_report(team: str, out_dir: str = OUT_DIR) -> str:
    frame = sc.load_shot_frame()
    if team not in set(frame["offTeamName"]):
        raise SystemExit(f"Unknown team {team!r}. Teams: {', '.join(sorted(frame['offTeamName'].unique()))}")
    os.makedirs(out_dir, exist_ok=True)
    slug = _slug(team)
    lines = [f"# Scouting report: {team}", "",
             "Ten ACB 2025-26 games, SkillCorner data only. Most teams appear in one game here; every number "
             "below says which game it comes from.", ""]

    # --- streaks happen anyway
    cal = sc.streak_calibration(frame)
    card = sc.streak_card(frame, team=team)
    lines += ["## Streaks happen anyway", "",
              "League check: " + sc.describe_calibration(cal) + " " + sc.calibration_verdict(cal), "",
              "Chance of a run from luck alone, at each shooter's season FG% (SkillCorner season totals) and "
              "median shots per game in these games:", "",
              "| Player | Season FG% | Shots per game | 2+ in a row | 3+ in a row | 4+ in a row | Longest run here |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in card.itertuples():
        lines.append(f"| {r.player} | {100 * r.season_fg_pct:.0f}% | {r.shots_per_game} | {100 * r.p_run2:.0f}% | "
                     f"{100 * r.p_run3:.0f}% | {100 * r.p_run4:.0f}% | {r.longest_run_in_sample} |")
    if not card.empty:
        fig = streak_odds_chart(card, 3, f"{team}: chance of 3+ straight makes in a game with no hot hand")
        fig.savefig(os.path.join(out_dir, f"{slug}_streak_odds.png"), dpi=150)
        lines += ["", f"![Streak odds]({slug}_streak_odds.png)"]

    # --- was the run easy?
    ref = sc.made_shot_expectation(frame)
    lines += ["", "## Their runs of makes: easy looks or shot-making?", "",
              f"League made shots average {100 * ref:.0f}% expected make. A run reads *easy looks* at "
              f"{100 * (ref + sc.RUN_READING_MARGIN):.0f}%+ and *tough shot-making* at "
              f"{100 * (ref - sc.RUN_READING_MARGIN):.0f}% or less.", ""]
    for side, label in (("offense", f"Made by {team}"), ("defense", f"Given up by {team}")):
        runs = sc.make_runs(frame, team=team, side=side)
        lines += [f"**{label}** ({len(runs)} runs of 2+)", ""]
        for _, r in runs.head(6).iterrows():
            lines.append("- " + sc.describe_run(r))
        lines.append("")
    runs = sc.make_runs(frame, team=team, side="offense")
    if not runs.empty:
        top = runs.iloc[0]
        tl = sc.shot_quality_timeline(frame, int(top["gameId"]), int(top["canonical_player_id"]))
        fig = shot_quality_bars(tl, f"{top['player']}, game {top['gameId']}: "
                                    f"{sc.signed(tl['makes_above_expected'].iloc[-1])} makes above a typical shooter")
        fig.savefig(os.path.join(out_dir, f"{slug}_longest_run.png"), dpi=150)
        lines += [f"![Longest run]({slug}_longest_run.png)", ""]

    # --- how they guard the catch
    rows = sc.catch_coverage_rows(sc.load_touch_panel(), frame, sc.load_zone_ability())
    cov = sc.catch_coverage(rows)
    swing = sc.game_to_game_swing(sc.coverage_by_game(rows))
    allowed = sc.shots_allowed(frame).set_index("defense")
    lines += ["## How they guard the catch", ""]
    mine = cov[cov["defense"] == team]
    if not mine.empty:
        lines += [sc.describe_coverage(mine.iloc[0]), ""]
    lines += [f"For scale: the same defense moved by up to {swing:.1f} ft between its two games in this data.", ""]
    if team in allowed.index:
        a = allowed.loc[team]
        lines += [f"Shots given up: {a['shots']}, expected FG% allowed {100 * a['expected_fg_allowed']:.0f}% "
                  f"(95% range {100 * a['exp_low']:.0f}-{100 * a['exp_high']:.0f}%; league "
                  f"{100 * allowed.attrs['league_expected_fg']:.0f}%), actual {100 * a['actual_fg_allowed']:.0f}%. "
                  f"Open or light contests: {100 * a['open_share']:.0f}% (league "
                  f"{100 * allowed.attrs['league_open_share']:.0f}%). Catch-and-shoot threes open: "
                  f"{100 * a['cs3_open_share']:.0f}% of {a['cs3_shots']} "
                  f"(95% range {100 * a['cs3_open_low']:.0f}-{100 * a['cs3_open_high']:.0f}%).", ""]
    fig = coverage_forest(cov, "Distance at the catch vs league expectation, by defense", highlight=team)
    fig.savefig(os.path.join(out_dir, f"{slug}_catch_coverage.png"), dpi=150)
    lines += [f"![Catch coverage]({slug}_catch_coverage.png)", "",
              "## How to read this", "",
              "- Descriptive scouting, not tested tendencies: one or two games per team.",
              "- Making recent shots did not predict the next make in these games; plan from shot quality and "
              "coverage, not from who is hot.",
              "- Catch readings use a fixed rule (95% range excluding zero), with a bootstrap over the receivers "
              "guarded. The range does not cover the opponent's scheme or game script.", ""]
    path = os.path.join(out_dir, f"{slug}.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--team", required=True, help="Opponent team name, as in the data")
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()
    print(build_report(args.team, args.out))


if __name__ == "__main__":
    main()

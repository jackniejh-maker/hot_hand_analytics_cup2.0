# Coach tool: hot streaks for pre-game reports and game decisions

A scouting aid in four views. The first, built on the project's permutation
engine, tests whether defenses react to a hot shooter: for every defense (or
every shooter), it compares how a player is guarded after he has made his
recent shots with how he is guarded in his other possessions of the same game,
and says how large a change the data could have detected.

## Run it

Build the pipeline outputs first (see the main README), including the permutation stage
tracking panel, then either:

```powershell
streamlit run coach_tool/app.py
```

or, without a browser:

```powershell
python -m coach_tool.report --metric catch_defender_ft --rule streak2 --permutations 999
python -m coach_tool.scouting_report --team "Real Madrid"   # one opponent's pre-game report
```

The report writes a Markdown summary, a CSV and a figure to `output/coach_tool/`
(generated from the data; keep it out of git). Tests need no data:
`python -m pytest coach_tool/tests`.

## Measures

| Key | What it measures | Note |
|---|---|---|
| `catch_defender_ft` | Nearest defender when the player receives the ball (tracking) | Primary: taken before the shot choice |
| `shot_defender_ft` | Nearest defender at the shot (event data) | Mixes in the shooter's shot selection |
| `shot_contested` | Share of shots contested (event data, blocks excluded) | Coarse flag |

"Hot" is one of: made his last 2+ shots (default), last 3+, or his last shot.
Only earlier shots in the same game count.

## How it decides

- Estimate: hot minus not-hot, inside each player-game, precision-weighted
  across player-games, minus the permutation null mean (streak measures are
  biased in short games).
- p-value: rank-based, two-sided, with the +1 correction, from whole-shot
  re-orderings within each player-game. Holm across defenses or shooters.
- Detectable change: 2.8 x null SD, the response caught 80% of the time.
- Reading, fixed in advance: *Responds* if Holm p <= 0.05; *No change
  detected* if the detectable change is under 1 ft (10 points for contests);
  otherwise *Too little data to tell*.

`coach_tool/validate.py` checks the test on the real game structure (defender
distance at the catch, hot = 2+ straight makes, 199 permutations per run):

| Check | Result |
|---|---|
| Makes redrawn at expected-make probability, real distances kept (200 runs) | flagged 4.0% at the 5% level, 9.0% at 10% |
| Distances shuffled within player-game (100 runs) | flagged 9% at 5%, 16% at 10%; this null also removes in-game time trends, so it is stricter than the question asked |
| Planted 1.0 ft tighter on hot moments (40 runs) | detected 98% |
| Planted 0.5 ft tighter (40 runs) | detected 53% |

## What it shows on the ten provided games

League-wide, defenders at the catch were 0.10 ft farther from players who had
made their last two (95% null-based interval -0.42 to +0.61 ft, p = 0.74); a 0.73 ft
change would have been detected. Every single defense reads *Too little data to
tell*: one or two games per team cannot separate a reaction from noise. The
tool is built for a full season of tracking, where the same code gives
per-team answers.

## Scouting views (`coach_tool/scouting.py`)

Three more tabs, each built on single shots, season totals or league-wide
pooling, so ten games can support them. All three are descriptive.

| Tab | What the coach sees | Decision | Inputs |
|---|---|---|---|
| Was the run easy? | Each shot's expected make chance (Expected-make stage shot quality), and every run of 2+ straight makes as "a typical shooter makes X of these N" | Was a run open looks (fix the coverage) or shot-making? | hotness dataset |
| Streaks happen anyway | Chance of 2, 3 or 4 straight makes in a game from luck alone, at each shooter's season FG% and shot volume | Whether a "hot" run justifies a timeout or a coverage change | Season totals in the hotness stage dataset |
| How they guard the catch | Each defense's nearest-defender distance at the catch against the league expectation for the same receivers and situations; shots given up | Attack a crowding defense with cuts and drives, a sagging one with catch-and-shoot | permutation stage touch panel, hotness stage zone ability |

Rules fixed in advance:

- A run reads *easy looks* when its average expected make is 10 points or more
  above the league average on made shots (52%), *tough shot-making* when 10 or
  more below. 26 shots lack SkillCorner shot-quality fields and are flagged.
- Streak odds come from an exact calculation that assumes independent shots.
  League check on the ten games, using each shot's own expected make: 108
  player-games had 2+ straight makes against 119 predicted (95% range 107 to
  131), 48 had 3+ against 53 (42 to 64), 17 had 4+ against 21 (13 to 29). No
  sign of extra streaks.
- The catch expectation is a leave-one-game-out regression on the receiver's
  season share of attempts from three, live-ball starts and part of the quarter.
  A defense reads *tighter* or *looser* only when its 95% range (bootstrap over
  the receivers it guarded) excludes zero. On the ten games, BAXI Manresa (vs
  Coviran Granada) and Valencia BC (vs Malaga) read tighter, the other 15
  within normal range. Fourteen defenses appear in one game, and the three seen
  twice moved by up to 0.8 ft between games, so these are single-game cues to
  check on film, not tendencies.

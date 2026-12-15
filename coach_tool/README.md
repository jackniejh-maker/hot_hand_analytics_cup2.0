# Coach tool: hot streaks for pre-game reports and game decisions

A Streamlit dashboard and two command-line reports. Pick an opponent and every
tab answers for that team:

| Tab | What the coach sees | Decision it informs |
|---|---|---|
| Is this defense reacting? | How the opponent guards a player after 2+ straight makes vs the rest of that player's game: estimate, 95% interval, the largest tightening the data still allow, detectable size and a fixed reading | Whether to use a hot shooter as a decoy, or plan for unchanged coverage |
| Is the streak real? | How often each opponent shooter makes 2-4 straight by luck alone; every run of makes shown shot by shot as easy looks or shot-making | Whether a "hot" run justifies a timeout or a coverage change |
| How they guard the catch | The opponent's distance at the catch against the league expectation for the same receivers, and the shots it gives up | Attack a crowding defense with cuts and drives, a sagging one with catch-and-shoot |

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

- Statistic: hot minus not-hot, inside each player-game, precision-weighted
  across player-games.
- Null: whole-shot re-orderings within each player-game, as in the
  permutation stage. Touch measures stay in their moment and only the hot flag
  changes; shot measures (defender at the shot, contest) travel with their
  shot, as shot attributes do in the permutation stage.
- p-value: rank-based, two-sided, +1 corrected. Holm across defenses.
- Estimate and 95% interval: inversion of the same permutation test for a
  constant shift on hot moments (the confidence set is every shift the test
  does not reject). It carries the short-sequence bias correction without a
  normal approximation and is wider than the older null-spread interval for
  small samples (Barcelona: -4.2 against -2.3 ft at the lower limit).
- Tightening still allowed: the one-sided 95% limit in the tightening direction.
- Detectable change: 2.8 null SD divided by the share of a planted shift the
  statistic recovers, the shift caught 80% of the time.
- Reading, fixed in advance: *Responds* if Holm p <= 0.05; *No change
  detected* if the whole 95% interval lies within 1 ft (10 points for
  contests); otherwise *Too little data to tell*.

`coach_tool/validate.py` checks the test on the real game structure (defender
distance at the catch, hot = 2+ straight makes, 199 permutations per run; these checks are about p-values, which the interval change leaves untouched):

| Check | Result |
|---|---|
| Makes redrawn at expected-make probability, real distances kept (200 runs) | flagged 4.0% at the 5% level, 9.0% at 10% |
| Distances shuffled within player-game (100 runs) | flagged 9% at 5%, 16% at 10%; this null also removes in-game time trends, so it is stricter than the question asked |
| Planted 1.0 ft tighter on hot moments (40 runs) | detected 98% |
| Planted 0.5 ft tighter (40 runs) | detected 53% |

## What it shows on the ten provided games

League-wide, defenders at the catch were 0.09 ft farther from players who had
made their last two (95% interval -0.42 to +0.58 ft, p = 0.74; 1,999
permutations): at most 0.33 ft tighter, and a 0.73 ft change would have been
caught. Every single defense reads *Too little data to tell*: one or two games
per team cannot separate a reaction from noise, and the tightening still
allowed runs from none (Andorra) to 6 ft (Murcia). With shot measures
travelling with their shot, defenders at the shot were 0.32 ft farther (-0.29
to +0.86; at most 0.17 ft tighter) and contests 1.0 points less frequent (-8.8
to +7.6; at most 5.8 points more). The validation above is unaffected: catch
distance is a touch measure, so its p-values are unchanged.

## Scouting views (`coach_tool/scouting.py`)

The second and third tabs are descriptive and built on single shots, season
totals or league-wide pooling, so ten games can support them. Rules fixed in
advance:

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

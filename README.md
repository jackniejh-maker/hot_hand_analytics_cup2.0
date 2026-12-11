# Hot hand or hot take? What ten ACB games can and cannot tell a coach

**Question.** When an ACB player makes a few shots in a row, does he become more likely to make the next one, and do defenses and teammates change what they do?

**Answer in one line.** Ten 2025-26 games show no hot-hand shooting effect and no defensive reaction, but they could only have seen very large effects: a 10-point jump in make rate after a make would still be missed about one time in four.

**Why.** Coaches act on streaks every night. Tracking data lets us ask whether anyone on the floor actually behaves differently, and ten games make any answer easy to oversell, so calibration is part of the contribution.

## Data

SkillCorner ACB 2025-26 events and 25 fps tracking for the 10 provided games (1,459 attempts, 216 player-games), plus season aggregates for player ability. Nothing else. The code streams the files from SkillCorner's public GitHub at a pinned commit, checking sizes and hashes: no download step, no data in this repository.

## Method

1. **Shot table** (`ingest`). One row per attempt, in game order.
2. **Expected make** (`expected_make`). SkillCorner's shot-quality score, validated leave-one-game-out (calibration slope 0.985).
3. **Hotness** (`hotness`). Six measures (streaks, recent FG%, difficulty-adjusted versions) from strictly earlier shots.
4. **Within-player-game permutation engine** (`permutation`). Short sequences bias any regression on past makes. We re-order each player's shots within the game, recompute every exposure, refit, and report the estimate minus the null mean, a rank-based p-value (+1 corrected) and a null-spread interval.
5. **Frozen scenario tests** (`scenarios`). Six scenarios (for example *delayed defensive recognition*), with components, directions and Holm families fixed in a hashed specification before the confirmatory run.
6. **Gravity** (`gravity`). Leave-one-game-out expected defensive pressure from 5 fps tracking, so excess attention is measured against the situation.
7. **Power** (`power`). Minimum detectable effects (MDE) from planted simulations.

Only two tests are confirmatory: previous make against previous miss, and the 21 primary defence components of step 5.

## Results

**Figure 1. A single power curve for the confirmatory make-after-make test.** 

![Power curve for the make-after-make test](figures/power_curve_make_miss.png)

We planted effects in 500 simulated replays of the ten games that keep the real players, games and shot order. A make-after-make jump of 10 percentage points is detected 78% of the time, 6 points 38% and 4 points 19%. The bias-corrected statistic recovers only about 64% of what was planted. Under the simulated null the test rejects 5.8% of the time. The observed estimate is -1.6 pp (95% interval -6.5 to +3.3): inconclusive, not evidence of no hot hand.

**Figure 2. Every tested effect against the smallest effect ten games detect 80% of the time.** 

![Every tested effect against what ten games can detect](figures/estimates_vs_detectable.png)

- **Defence (confirmatory, scenario tests).** None of 21 primary components is significant after Holm. Detecting a change would take about 3.8 ft of defender distance at the shot, or about 11 pp of denial or shot quality; five far-above-form components are never detected in the simulated range. Single components reject 2.5% to 9% of the time under the null, and the Holm family 5%.
- **Defender distance at the catch (coach tool).** +0.10 ft (-0.42 to +0.61) after two straight makes; 0.73 ft would have been seen.
- **Gravity and passes to the hot player.** Thirty gravity tests, all Holm p >= 0.15; pass odds ratios 0.99 to 1.01 per SD. Detecting a change would take about 0.08 SD more defensive attention or 0.09 SD more help per SD of hotness, or a pass odds ratio of about 1.19 (any pass) or 1.27 (receiver choice) per SD.
- **Shot selection (exploratory).** Hot players take more dribble pull-ups (odds ratio 1.50, 1.12 to 2.00) and fewer drives (0.70, 0.52 to 0.95). Both sit below their Holm-corrected detectable sizes (1.67 and 0.59) and shrink when shots are re-ordered only within each half (1.33, p = 0.031; 0.79, p = 0.10), so part of the pattern is in-game drift.

## Coach tool: is this defense reacting?

`coach_tool/` turns the engine into a scouting aid (Streamlit dashboard or command-line report). For each defense or shooter it returns the change in how a hot player is guarded, its interval, a Holm-corrected p-value and the smallest detectable change, read by a fixed rule: *responds*, *no change detected* or *too little data to tell*. Simulated null: 4% false alarms at the 5% level.

League-wide: no change, and 0.7 ft would have been seen. Per team: too little data from one or two games. With a season of tracking the same code answers per team; a defense that tightens after makes turns the shooter into a decoy.

Three scouting tabs lean on single shots, season totals or league-wide pooling, so ten games can support them; all are descriptive, with rules fixed in advance.

- **Was the run easy?** Rates every run of two or more makes by its shots' expected make chance, so a coach can tell open looks (fix the coverage) from shot-making.
- **Streaks happen anyway.** The chance of 2, 3 or 4 straight makes from luck alone at each shooter's season FG% and volume. League check: 108 player-games had 2+ straight makes against 119 predicted (95% range 107 to 131), so no excess streaks.
- **How they guard the catch.** Each defense's distance at the catch against a leave-one-game-out league expectation for the same receivers and situations. Two of 17 defenses read tighter, but these are single-game cues to check on film, not tendencies.

## Limitations

About 7 shots per player-game; associations are observational. The simulator draws outcomes independently apart from the planted effect, so MDEs are optimistic. Help defense is a proximity proxy.

## Reproduce

Tested with Python 3.14; no proprietary software and no data download.

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py            # every stage in order; --quick for a smoke run
python -m power.readme_figures  # README figures; needs the power study output
python -m pytest
streamlit run coach_tool/app.py
```

Seeds and permutation counts are fixed in each runner. The power study (`python run_all.py --with-power`) takes several hours; `robustness/` holds the half-blocked and artifact checks.

## Open source

MIT licence (`LICENSE.md`). The permutation engine, frozen-spec verdicts, gravity model and coach tool are separate modules reusable on any SkillCorner basketball release. Libraries: numpy, pandas, scipy, scikit-learn, matplotlib, streamlit. AI coding assistants were used to write and review code; the author checked every result.

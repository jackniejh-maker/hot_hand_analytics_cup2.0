# Hot hand or hot take? What ten ACB games can and cannot tell a coach

**Question.** When an ACB player makes several shots in a row, do they become more likely to make the next one, and do opponents and teammates react?

**Answer.** Across ten ACB games we find no detectable make-after-make advantage and no systematic defensive response. Power simulations show that ten games cannot reliably identify smaller effects, so uncertainty is part of the answer, not a footnote.

## Dataset and motivation

SkillCorner ACB 2025-26 events and 25 fps tracking for the ten provided games (1,459 attempts, 216 player-games), plus season aggregates for player ability. Nothing else is used. The code streams the files from SkillCorner's public GitHub at a pinned commit. Coaches act on streaks every night, and tracking lets us ask whether anyone on the floor actually behaves differently. With about seven shots per player-game, any answer is easy to oversell, so we report what the data could have detected next to what it found.

## Methodology

We ask three questions:

1. **Does recent performance predict the next shot?** We compare make rates after a make and after a miss.
2. **Does unexpectedly strong performance change how opponents defend or teammates share the ball?** Hotness is measured as makes above SkillCorner's shot-quality expectation. We test six scenarios (for example *delayed defensive recognition*) with 21 primary components: 9 defensive (defender distance, pressure, denial) and 12 offensive (shot quality, self-created shots, ball access). Their directions were frozen in a hashed specification before the confirmatory run. Gravity, which is defensive attention beyond a leave-one-game-out expectation from tracking, and passing are tested separately.
3. **Does recent performance relate to shot selection?**

Short sequences bias any regression on past makes. Every test therefore re-orders each player's shots within the game, recomputes hotness and refits. We report the estimate minus the permutation-null mean, a rank-based p-value and a **95% null-based interval** (estimate ± 1.96 null SDs). The last is not a validated confidence interval for the effect.

Only two analyses are confirmatory: the make-after-make test, and the six preregistered scenarios. Everything else is exploratory.

## Primary shooting result and power

![Power curve for the make-after-make test](figures/power_curve_make_miss.png)

**Figure 1.** Power of the make-after-make test.

The estimate is -1.6 percentage points (95% null-based interval -6.5 to +3.3, p = 0.51): inconclusive, not evidence of no hot hand.

To measure power we replayed the ten games 500 times with the real players, shots and order. Each shot is made with probability *p̂ₜ + δ(yₜ₋₁ − p̂ₜ₋₁)*, where *p̂* is SkillCorner's expected make. The effect parameter δ is therefore the planted gap, in percentage points, between make rates after a make and after a miss. A 10-point gap is detected 78% of the time, 6 points 38% and 4 points 19%. The bias-corrected estimate recovers about 64% of δ. Under the null the test rejects 5.8% of the time.

## Defensive response and gravity

![Every tested effect against what ten games can detect](figures/estimates_vs_detectable.png)

**Figure 2.** Every estimate against the smallest effect ten games detect 80% of the time.

**Confirmatory scenarios.** Two separate Holm corrections apply.

- **Component level:** across the 21 primary components, a component *contradicts* its scenario when its Holm-adjusted p is at most 0.05. None does.
- **Scenario level:** each scenario's p is the largest p among its primary components (an intersection-union test), with Holm across the six scenarios. All six are *inconclusive*.

Under 200 simulated null datasets, neither level fired once.

**Component power.** The power study planted each scenario's directional components (shifts in SD, log-odds or log-rate in the comparison group) and judged detection with normal-approximation p-values, Holm across the 12 directional components. The full six-scenario verdict rule was not simulated; that joint analysis is an option in the code. A detectable change would take about 3.8 ft of defender distance at the shot, or about 11 points of denial or shot quality. Six far-above-form components are never detected in the simulated range.

**Exploratory.**

- **Catch distance:** defender distance at the catch moved +0.10 ft (95% null-based interval -0.42 to +0.61) after two straight makes; 0.73 ft would have been seen.
- **Gravity:** thirty gravity tests all have Holm p ≥ 0.15.
- **Passing:** pass odds ratios are 0.99 to 1.01 per SD of hotness. Detection would need about 0.08 SD more attention or a pass odds ratio of 1.2 to 1.3.

## Shot selection and coach tool

**Shot selection (exploratory).** Hot players take more dribble pull-ups (odds ratio 1.50, 95% null-based 1.12 to 2.00) and fewer drives (0.70). Both sit below their Holm-corrected detectable sizes and shrink when shots are re-ordered only within each half, so part of the pattern is drift within games.

**Coach tool.** `coach_tool/` (Streamlit or command line) asks whether a defense reacts to a hot shooter. It reads each defense by a fixed rule as *responds*, *no change detected* or *too little data*, and gives 4% false alarms under simulation. Three descriptive tabs work at ten-game scale:

- **Was the run easy?** Separates open looks from shot-making.
- **Streaks happen anyway.** Shows how often streaks arise by luck. Across the league, 108 player-games had two straight makes against 119 predicted.
- **How they guard the catch.** Compares each defense with the league expectation, as a cue to check on film.

## Limitations

The associations are observational. The simulator draws outcomes independently apart from the planted effect, so the detectable sizes are optimistic. Help defense is a proximity proxy. Most team-level readings need a season of tracking.

## Reproducibility and open source

Tested with Python 3.14; no proprietary software and no data download.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt && pip install --no-deps -e .
python run_all.py --quick        # smoke run, about 20 minutes
python run_all.py                # all results; fixed seeds and permutation counts
python run_all.py --with-power   # also the power studies: tens of hours on 4 cores
python -m power.readme_figures   # Figures 1-2, from the power output
python -m pytest
streamlit run coach_tool/app.py
```

`run_all.py` reproduces every estimate and p-value. `--with-power` adds the planted simulations behind Figure 1, Figure 2 and every detectable size. `requirements.lock.txt` pins exact versions, and `pyproject.toml` gives minimum ranges. The permutation engine, frozen-spec verdicts, gravity model and coach tool are reusable on any SkillCorner basketball release. MIT licence. Libraries: numpy, pandas, scipy, scikit-learn, matplotlib and streamlit. AI coding assistants helped write and review the code; the author checked every result.

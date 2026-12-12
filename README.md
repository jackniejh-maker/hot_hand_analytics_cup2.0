# Hot hand or hot take? What ten ACB games can and cannot tell a coach

**When a player gets hot, who on the floor actually changes?** There are three candidates: the shooter (do they make more?), the defense (do they guard the hot player differently?) and the teammates (do they feed the hot player?).

**Answer.** Across ten ACB games we find no detectable make-after-make advantage, no systematic defensive response and no change in passing. Power simulations show that this dataset cannot reliably identify smaller effects, so uncertainty is part of the answer. The one signal is exploratory: hot players may change their own shot selection.

## Dataset and motivation

We use SkillCorner ACB 2025-26 events and 25 fps tracking for the ten provided games (1,459 attempts, 216 player-games), plus season aggregates. Nothing else. Coaches act on streaks every night, and tracking lets us check whether anyone on the floor actually behaves differently. With about seven shots per player-game, any answer is easy to oversell, so next to each finding we report what the data could have detected.

## Methodology

A player who makes several shots in a row is not necessarily performing better than expected: the shots may simply have been easy. We therefore measure **hotness as makes above expectation** over the player's earlier shots in the game. The expectation comes from SkillCorner's shot-quality probability, which 26 shots lack; those shots count as makes or misses but add nothing to the expectation.

Short sequences produce streaks by chance and bias any regression on past makes. Every test therefore **re-orders each player's shots within the game**, recomputes hotness and refits. We report the bias-corrected estimate, a rank-based p-value and a **95% null-based interval** (estimate ± 1.96 null SDs, not a validated confidence interval). **Planted-effect simulations** then give the smallest effect each test detects 80% of the time.

Two analyses are **confirmatory**:

1. The make-after-make test.
2. Six offensive and defensive scenarios (21 primary components), whose directions were frozen in a hashed specification before the run.

Everything else is exploratory. Formulas, scenario definitions and model specifications are in [`docs/TECHNICAL.md`](docs/TECHNICAL.md) and [`docs/SCENARIO_SPEC.md`](docs/SCENARIO_SPEC.md).

## Does the shooter get better? (confirmatory)

![Power curve for the make-after-make test](figures/power_curve_make_miss.png)

**Figure 1.** Power of the make-after-make test.

After a make, players shot 1.6 percentage points worse than after a miss (95% null-based interval -6.5 to +3.3, p = 0.51). That is inconclusive: absence of evidence, not evidence of absence.

In simulation, each shot is made with its expected probability plus δ times the previous shot's surprise, so δ is the planted gap between make rates after a make and after a miss. A true 10-point gap would still be missed about one time in four, and a 4-point gap four times in five.

## Does the defense react?

![Every tested effect against what ten games can detect](figures/estimates_vs_detectable.png)

**Figure 2.** Every estimate against the smallest effect ten games detect 80% of the time.

**Confirmatory: no detectable response across the six scenarios.**

- **Component level:** no primary component contradicts its scenario after Holm across all 21.
- **Scenario level:** every scenario is inconclusive after Holm across the six scenario-level tests.

**Power.** Component-level power, with Holm across the 12 directional components, shows that a detectable change would need about 3.8 ft of defender distance at the shot. The full verdict rule was not simulated.

**Exploratory: catch distance.** The nearest defender at the catch was 0.10 ft farther away after two straight makes (95% null-based interval -0.42 to +0.61). A change of 0.73 ft would have been detected.

## Do teammates or defenders shift attention? (exploratory)

**Gravity** is our measure of *excess* defensive attention. We take tracked pressure from all five defenders and subtract what a model fitted on the other games expects from the player's position and situation. It is not simple proximity to defenders. All 30 gravity tests have Holm-adjusted p ≥ 0.15. Passing does not change either: the odds ratio is 1.01 for any pass and 0.99 for receiver choice, per SD of hotness.

## Do shooters change their own decisions? (exploratory)

Hot players take more dribble pull-ups (odds ratio 1.50 per SD of hotness, 95% null-based 1.12 to 2.00) and fewer drives (0.70). Both are below their detectable sizes. They also shrink when shots are re-ordered only within each half, so part of the pattern is drift within games.

## What it means

The data does not establish that hot players change how anyone else behaves. It does suggest that a player's own decisions may change, and that a larger sample is needed to separate meaningful effects from noise.

## From research to coaching

`coach_tool/` (a Streamlit dashboard or command-line report) asks whether a given defense reacts to hot shooters. Each defense is read by a fixed rule as ***responds***, ***no change detected*** or ***too little data to tell***, rather than forced into yes or no. Simulated false alarms are 4%. On ten games every team reads *too little data*; a season of tracking would answer per team.

Three descriptive tabs work at this scale:

- **Was the run easy?** Open looks or shot-making?
- **Streaks happen anyway.** 108 player-games had two straight makes against 119 predicted by chance.
- **How they guard the catch.** Each defense against the league expectation.

See [`coach_tool/README.md`](coach_tool/README.md).

## Limitations

The associations are observational. Simulated outcomes are independent apart from the planted effect, so the detectable sizes are optimistic. Help defense is a proximity proxy.

## Reproducibility and open source

Tested with Python 3.14; no proprietary software and no data download (files stream from SkillCorner's GitHub at a pinned commit).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt && pip install --no-deps -e .
python run_all.py --quick        # smoke run, about 20 minutes
python run_all.py                # every estimate and p-value
python run_all.py --with-power   # adds the power simulations: tens of hours on 4 cores
python -m power.readme_figures   # Figures 1-2 from the power output
python -m pytest
streamlit run coach_tool/app.py
```

`requirements.lock.txt` pins exact versions; `pyproject.toml` gives ranges. The permutation engine, frozen-spec verdicts, gravity model and coach tool work on any SkillCorner basketball release. MIT licence. Libraries: numpy, pandas, scipy, scikit-learn, matplotlib, streamlit. AI coding assistants helped write and review the code; the author checked every result.

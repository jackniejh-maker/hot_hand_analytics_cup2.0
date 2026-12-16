# Hot Hand or Hot Take? What Ten ACB Games Can and Cannot Tell a Coach

**When a player gets hot, who on the floor actually changes?** We examine three possibilities: the shooter shoots better, the defense guards them differently, or teammates pass to them more often.

**Finding.** Across ten ACB games, we find no detectable make-after-make advantage, systematic defensive response, or change in passing. Power simulations show that this sample cannot reliably identify smaller effects, but the data do cap how large a response could be: a make lifts the next shot's make rate by at most about 3 points, and the nearest defender at the catch closes in by at most a third of a foot. One exploratory signal remains: hot players take more pull-ups and fewer drives.

## Data and Motivation

We use SkillCorner ACB 2025–26 event and 25 fps tracking data for ten games (1,459 shots across 216 player-games), alongside season aggregates.

Shooting streaks happen, and we explore how players and opponents react. With ~7 shots per player-game, we report what the data shows and what it can reliably detect.

## How We Tested It

We measure hotness as **makes above expectation** over a player's earlier shots in the game. Expected make probabilities come from SkillCorner's shot-quality score, validated against outcomes. Twenty-six shots lack a score and contribute no expected-shot residual.

To establish a baseline, we repeatedly shuffle makes and misses within each player's game, preserving their overall shooting results while changing their order. We recompute hotness and rerun the relevant tests for each randomized sequence. Comparing the observed results with this permutation distribution lets us correct for baseline bias and calculate empirical p-values and null-based intervals. Planted-effect simulations show the smallest effect each test detects 80% of the time, and inverting the tests and simulations gives one-sided 95% upper bounds: the largest effect the data still allow.

The make-after-make test and six offensive and defensive scenarios with 21 primary components are **confirmatory**: hypotheses and procedures were fixed and hashed before the run. Everything else, including shot selection, is **exploratory** and generates hypotheses rather than confirming them.

See [`docs/TECHNICAL.md`](docs/TECHNICAL.md) and [`docs/SCENARIO_SPEC.md`](docs/SCENARIO_SPEC.md) for formulas and specifications.

## Does the Shooter Get Better?

![Power curve for the make-after-make test](figures/power_curve_make_miss.png)

**Figure 1.** Detection power for the make-after-make test; grey: effects the estimate rules out.

To simulate, each shot's make probability shifts with the surprise of the previous outcome. A planted 10-point conditional make-rate gap was detected 78% of the time; a 4-point gap, only 19%. Thus, even a 10-point effect would be missed about one time in four.

What we detected in the data was that after a make, players shot 1.6 percentage points worse than after a miss (p = 0.51; 95% null-based interval −6.5 to +3.3): an inconclusive result. It does exclude a large hot hand: a make lifts the next shot by at most 3.2 points (one-sided 95%, shaded).

## What Changes When a Player Gets Hot?

![Every tested effect against what ten games can detect](figures/estimates_vs_detectable.png)

**Figure 2.** Main findings across shooting, shot selection, defensive attention and passing. Open circles repeat the shot-quality tests with shot distance held fixed.

Each row is one measure: the dot is the estimated change, the line its 95% null-based interval, and the grey band the change this dataset detects 80% of the time (hatched: never reached). No estimate reaches its band.

### Do Defenses React?

We tested six possible ways defenses and offenses might respond to a hot player. After accounting for the number of tests, none of the six scenarios was confirmed, nor did any individual result clearly contradict its predicted pattern.

We find no reliable evidence that defenses adjust their coverage when a player gets hot. However, the sample could only reliably detect relatively large changes. For example, a change of about 3.8 ft in defender distance at the shot would have been needed for reliable detection. The bounds are tighter where the data are richest: after two straight makes, the nearest defender at the catch moves at most 0.33 ft closer. A late-recognition tightening at the shot of up to 1.5 ft, or 5 points more denial, cannot be excluded.

### Does the Hot Player Draw More Attention?

To measure defensive attention, we tracked the positions of all five defenders and compared their combined pressure with what we would expect given the player's position and the situation, trained on all players in the other 9 games. We found no clear increase in extra defensive attention. 
Teammates were similarly no more likely to pass to a player simply because they had been shooting above expectation, tracked by number of passes and likelihood of receiving a pass when open. Per SD of hotness, the data rule out extra pressure worth more than about 0.2 ft of defender distance, and pass odds more than about 10% higher.

### Do Shooters Change Their Own Decisions?

An exploratory pattern appeared in shot selection: hot players had 50% higher odds of taking a pull-up and 30% lower odds of driving. However, both effects weaken when comparing shots within each half of a game, so there may be an effect related to time.

Shot quality (the expected make rate of the shot taken) only ever drops after a streak, and longer shots explain most of that drop. After three or more makes, shots are 3.5 ft longer (at least 1.4 ft, one-sided 95%), and after a single make 1.1 ft longer. Holding shot distance fixed shrinks the quality drop after 3+ makes from −4.1 to −1.2 pp, and in the shot-context model from −0.73 to −0.06 pp per SD of streak (distance and shot clock held fixed), about 90% explained. In scenario E it explains about a third (−4.2 to −2.9 pp). None of these drops is significant once distance is held fixed (Figure 2, open circles).

## From Research to Coaching

`coach_tool/` provides a dashboard and CLI report classifying results as **responds**, **no change detected**, or **too little data to tell** (4% false-alarm rate in null tests).

Descriptive scouting views include evaluating run shot quality, streak statistical significance, and individual defender catch coverage versus league expectations.

## Limitations

The results are observational. Simulated outcomes are independent apart from the planted effect, so detectable sizes may be optimistic if real outcomes are correlated. Help defense is measured by proximity, not defensive intent. The coach tool's per-team intervals use the null spread and are somewhat narrow for single teams; test-inversion bounds per team are in [`docs/TECHNICAL.md`](docs/TECHNICAL.md).

## Reproducibility and open source

Tested with Python 3.14

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt && pip install --no-deps -e .
python run_all.py --quick        # smoke run, about 20 minutes
python run_all.py                # full analysis
python run_all.py --with-power   # power simulations and the bounds built on them; tens of hours on 4 cores
python -m power.readme_figures --from-results   # Figures 1–2 from the committed results/ tables, no rerun
python -m pytest
streamlit run coach_tool/app.py
```

`requirements.lock.txt` pins versions; `pyproject.toml` specifies dependency ranges. The permutation engine, frozen-spec verdicts, gravity model and coach tool are designed for compatible SkillCorner basketball releases. Code is MIT-licensed. Libraries: NumPy, pandas, SciPy, scikit-learn, matplotlib and Streamlit. AI coding assistants helped write code; I checked the results.

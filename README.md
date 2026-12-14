# Hot Hand or Hot Take? What Ten ACB Games Can and Cannot Tell a Coach

**When a player gets hot, who on the floor actually changes?** We examine three possibilities: the shooter shoots better, the defense guards them differently, or teammates pass to them more often.

**Finding.** Across ten ACB games, we find no detectable make-after-make advantage, systematic defensive response, or change in passing. Power simulations show that this sample size cannot reliably identify smaller effects. One exploratory signal remains: hot players take more pull-ups and fewer drives.

## Data and Motivation

We use SkillCorner ACB 2025–26 event and 25 fps tracking data for ten games (1,459 shots across 216 player-games), alongside season aggregates.

Shooting streaks happen, and we explore how players and opponents react. With ~7 shots per player-game, we report what the data shows and what it can reliably detect.

## How We Tested It

We measure hotness as **makes above expectation** over a player's earlier shots in the game. Expected make probabilities come from calibrating SkillCorner's shot-quality score against outcome. Twenty-six shots lack a score and contribute no expected-shot residual.

To establish a baseline, we repeatedly shuffle makes and misses within each player's game, preserving their overall shooting results while changing their order. We recompute hotness and rerun the relevant tests for each randomized sequence. Comparing the observed results with this permutation distribution lets us correct for baseline bias and calculate empirical p-values and null-based intervals. Additionally, planted-effect simulations show the smallest effects each test can detect 80% of the time. 

The make-after-make test and six preregistered offensive and defensive scenarios with 21 primary components are **confirmatory**, testing hypotheses and statistical procedures specified before examining the results. Other investigations, including shot selection, are **exploratory**: they examine additional patterns that can generate hypotheses for future research, but are not treated as confirmation of a pre-specified effect.

See [`docs/TECHNICAL.md`](docs/TECHNICAL.md) and [`docs/SCENARIO_SPEC.md`](docs/SCENARIO_SPEC.md) for formulas and specifications.

## Does the Shooter Get Better?

![Power curve for the make-after-make test](figures/power_curve_make_miss.png)

**Figure 1.** Detection power for the make-after-make test.

The curve shows the chance of detecting a sizable effect, based on simulations. To simulate, each shot's baseline make probability shifts according to the surprise of the previous outcome. A planted 10-point conditional make-rate gap was detected 78% of the time; a 4-point gap, only 19%. Thus, even a 10-point effect would be missed about one time in four.

What we detected in the data was that after a make, players shot 1.6 percentage points worse than after a miss (p = 0.51; 95% null-based interval −6.5 to +3.3): an inconclusive result.

## What Changes When a Player Gets Hot?

![Every tested effect against what ten games can detect](figures/estimates_vs_detectable.png)

**Figure 2.** Main findings across shooting, shot selection, defensive attention and passing.

Each row represents something we measured. The dot shows the estimated change, and the horizontal line shows its uncertainty based on the randomized comparisons. The grey band marks changes large enough for this dataset to detect 80% of the time; hatched areas indicate tests where that threshold was never reached in simulations.

**Main Takeaway:** None of the observed changes reach the threshold this sample could reliably detect. Smaller real-world effects cannot be distinguished from chance in ten games.

### Do Defenses React?

We tested six possible ways defenses and offenses might respond to a hot player. After accounting for the number of tests, none of the six scenarios was confirmed, nor did any individual result clearly contradict its predicted pattern.

Also, in these games, we find no reliable evidence that defenses adjust their coverage when a player gets hot. However, the sample could only reliably detect relatively large changes. For example, a change of about 3.8 ft in defender distance at the shot would have been needed for reliable detection.

### Does the Hot Player Draw More Attention?

We also examined whether hot players attract more defensive attention or receive the ball more often.

To measure defensive attention, we tracked the positions of all five defenders and compared their combined pressure with what we would expect given the player's position and the situation, trained on all players in the other 9 games. We found no clear increase in extra defensive attention. 
Teammates were similarly no more likely to pass to a player simply because they had been shooting above expectation, tracked by number of passes and likelihood of receiving a pass when open.

### Do Shooters Change Their Own Decisions?

An exploratory pattern appeared in shot selection: hot players had 50% higher odds of taking a pull-up and 30% lower odds of driving. However, both effects weaken when comparing shots within each half of a game, so there may be an effect related to time.

## From Research to Coaching

`coach_tool/` provides a dashboard and CLI report classifying results as **responds**, **no change detected**, or **too little data to tell** (4% false-alarm rate in null tests).

Descriptive scouting views include evaluating run shot quality, streak statistical significance, and individual defender catch coverage versus league expectations.

## Limitations

The results are observational. Simulated outcomes are independent apart from the planted effect, so detectable sizes may be optimistic if real outcomes are correlated. Help defense is measured by proximity, not defensive intent.

## Reproducibility and open source

Tested with Python 3.14

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt && pip install --no-deps -e .
python run_all.py --quick        # smoke run, about 20 minutes
python run_all.py                # full analysis
python run_all.py --with-power   # power simulations; tens of hours on 4 cores
python -m power.readme_figures   # generate Figures 1–2
python -m pytest
streamlit run coach_tool/app.py
```

`requirements.lock.txt` pins versions; `pyproject.toml` specifies dependency ranges. The permutation engine, frozen-spec verdicts, gravity model and coach tool are designed for compatible SkillCorner basketball releases. Code is MIT-licensed. Libraries: NumPy, pandas, SciPy, scikit-learn, matplotlib and Streamlit. AI coding assistants helped write code; I checked the results.

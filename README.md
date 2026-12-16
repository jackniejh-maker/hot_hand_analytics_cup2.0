# Hot hand or hot take? What ten ACB games can and cannot tell a coach

**When a player gets hot, who changes: the shooter, defense or teammates?** Across ten ACB 2025–26 games, we are able to constrain some large league-wide responses: one-sided 95% bounds limit the next-shot make-rate change after a make to −8.7 to +3.2 percentage points, and catch-distance tightening after two makes to at most 0.33 ft. One exploratory pattern also appears: hot players take more pull-ups and fewer drives.

## Data

SkillCorner event data and 25 fps tracking from ten games: 1,459 shots across 216 player-games (about seven attempts each), plus season aggregates for player context.

## Method

Hotness measures **makes above expectation** over a player's earlier shots in the game. Expected make probabilities come from SkillCorner's shot-quality score, validated against outcomes. Twenty-six shots lack a score and contribute no expected-shot residual.

To establish a baseline, we repeatedly shuffle shots within each player-game, then recompute hotness and rerun the relevant tests for each randomized sequence. Comparing observed results with this permutation distribution lets us correct for baseline bias and calculate empirical p-values and null-based intervals.

**Detection and bounds.** We plant effects of known size into simulated copies of the data (for example, a make raising the next shot's make rate by 4 points) and count how often the analysis finds them. The 80% detection threshold is the smallest effect found in at least 80% of simulations. Bounds reverse the question: a candidate effect is ruled out (one-sided 95%) if fewer than 5% of simulations with it are as compatible with the observed estimate. The smallest and largest remaining effects are the bounds, set separately for each measure.

Analysis include confirmatory tests, where procedures were frozen and hashed before analysis. Shot selection, gravity, passing and shot distance are exploratory, generating hypotheses but were not predetermined. See [`docs/TECHNICAL.md`](docs/TECHNICAL.md) and [`docs/SCENARIO_SPEC.md`](docs/SCENARIO_SPEC.md).

## Does the “hot hand” exist?

![Power curve for the make-after-make test](figures/power_curve_make_miss.png)

**Figure 1.** Detection power for planted make-after-make effects. The band shows simulation uncertainty; red marks the observed estimate. Shading marks increases above the one-sided 95% upper bound.

After a make, players shot 1.6 percentage points worse than after a miss (p = 0.51; 95% null-based interval −6.5 to +3.3), with bounds −8.7 to +3.2 points, indicating no significant advantage in make-rate after a make. A 10-point effect would be detected only 78% of the time.

![Selected tested effects against what ten games can detect](figures/estimates_vs_detectable.png)

**Figure 2.** Dots: estimates; solid lines: 95% null-based intervals; grey bands: effects detectable 80% of the time; hatched areas: thresholds not reached. Red ticks: one-sided 95% bounds. Open circles and dashed lines: shot-quality estimates with distance held fixed. Blue: defense; black: shooter or teammate. No band means no power simulation was run.

**Defense.** No defensive measure changed by more than chance; none of the confirmatory defensive tests survives Holm correction. The bounds give the range of responses the data still allow. Three rows of Figure 2 carry the main findings:

- **Coach tool: defender distance at the catch**: +0.09 ft; bounds −0.33 to +0.50 ft. This bounds the defensive reaction at the point of receiving the ball
- **Coach tool: defender distance at the shot**: +0.30 ft; bounds −0.16 to +0.78 ft. This bounds the defensive change at the moment of the shot
- **Denial of the hot player** (share of time a defender sits in the passing lane while a teammate holds the ball): +0.1 points; bounds −7.1 to +5.0 points.

Contests and touches tell the same story. Ten games rule out a large league-wide tightening at the catch, but not a modest one at the shot.

**Attention and passing.** Gravity is the pressure from all five defenders minus what the player's position and situation predict, using a model fit on the other nine games. Extra gravity is at most 0.006–0.009 pressure units per SD of hotness.

Teammates were similarly no more likely to pass to a player simply because they had been shooting above expectation, tracked by number of passes and likelihood of receiving a pass when open. Bounds on pass-receipt and receiver-choice odds ratios are 0.92–1.09 and 0.89–1.09.

**Shooter decisions and shot distance.** An exploratory pattern appeared in shot selection: hot players had 50% higher odds of taking a pull-up and 30% lower odds of driving. However, both effects weaken when comparing shots within each half of a game, so there may be an effect related to time.

Shot quality drops after a streak, mostly because shots get longer. After three or more makes, shots are 3.5 ft longer (at least 1.4 ft, one-sided 95%), and after a single make 1.1 ft longer. Holding distance fixed shrinks the quality drop after 3+ makes from −4.1 to −1.2 pp. We conclude hot shooters take longer shots, even though defense is not tighter.

## From research to coaching

`coach_tool/` provides a Streamlit dashboard and CLI to test defensive responses after consecutive makes and classify them as **responds**, **no change detected**, or **too little data to tell**. With one or two games per team, results are too uncertain for team-specific conclusions. Scouting views distinguish easy looks from tough shot-making and compare streaks with independent-shooting expectations.

## Limitations

The data are observational. Simulations assume independent outcomes apart from the planted effect, so serial correlation could make bounds optimistic. Inversion assumes a constant shift on hot moments; team-specific responses can be diluted in league-wide estimates. Gravity measures proximity-based pressure, not intent.

## Reproduce

Tested with Python 3.14. Data are read from a pinned SkillCorner public-repository commit and verified by file size and hash; data and generated outputs are not committed.

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.lock.txt && pip install --no-deps -e .
python run_all.py --quick        # smoke run; not for reporting
python run_all.py                # full analysis
python run_all.py --with-power   # power simulations and bounds; long-running
python -m power.readme_figures --from-results --out-dir figures
python -m pytest
streamlit run coach_tool/app.py
```

`requirements.lock.txt` pins versions; `pyproject.toml` specifies ranges. MIT-licensed; libraries: NumPy, pandas, SciPy, scikit-learn, matplotlib and Streamlit. AI coding assistants helped write code; I checked the results.

Aggregate results: [`results/`](results/), including [`results/readme/results_summary.csv`](results/readme/results_summary.csv).

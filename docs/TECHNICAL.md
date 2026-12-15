# Technical notes

This file holds the detail that the README and the video leave out: definitions, the permutation procedure, the frozen scenario rules, the gravity model, the power simulations and the robustness checks. Every number here is produced by `python run_all.py` (estimates) or `python run_all.py --with-power` (power). Module paths are given so each claim can be checked in the code.

Related documents:

- [`docs/SCENARIO_SPEC.md`](SCENARIO_SPEC.md): the frozen scenario specification (SHA-256 `11ca4599…065e0`, checked by `scenarios.spec.spec_hash()`).
- [`coach_tool/README.md`](../coach_tool/README.md): coach tool rules and validation.
- [`scripts/robustness/README.md`](../scripts/robustness/README.md): robustness scripts.

## 1. Data and the shot table (`ingest`)

The data is SkillCorner ACB 2025-26 events and 25 fps tracking for the ten open-data games, plus season aggregates. The files are streamed from SkillCorner's public GitHub repository at a pinned commit. Each file's size and hash is checked against `ingest/opendata_manifest.json`.

The shot table has one row per field-goal attempt in game order: 1,459 attempts in 216 player-games, about 7 per player-game.

## 2. Expected make (`expected_make`)

The expected-make probability is *p̂ = shotQuality / 100*, where shotQuality is SkillCorner's own score. A leave-one-game-out check gives a calibration slope of 0.985.

26 attempts have no SkillCorner shot record and therefore no *p̂*. They keep their place in the sequence and count as makes or misses. They add nothing to any expectation-based quantity.

## 3. Hotness (`hotness`, `scenarios.anomaly`)

Every hotness value for a shot uses only that player's strictly earlier shots in the same game. Tests in `tests/test_hotness.py` and `tests/test_permutation.py` check this row by row.

**Performance above expectation (primary).** For a reference point *k* (a shot, touch or chance start):

  *z = Σᵢ₍ᵢ<ₖ₎ (yᵢ − p̂ᵢ) / √(Σᵢ₍ᵢ<ₖ₎ p̂ᵢ(1 − p̂ᵢ))*

Tiers are half-open intervals of *z*, set only after at least 3 earlier shots:

| Tier | Range of *z* |
|---|---|
| reference | *z* < 0 |
| ordinary | 0 ≤ *z* < 1 |
| moderate | 1 ≤ *z* < 2 |
| far | *z* ≥ 2 |

A sensitivity version replaces *p̂* with the player's leave-this-game-out season FG% by zone.

**Observable measures.** These are the current make streak, FG% over the last 3 and 5 shots, and difficulty-adjusted versions. They are what a coach on the bench can see.

## 4. Permutation inference (`permutation`, `make_miss`)

**Why permute.** In sequences of about 7 shots, a regression on past makes is biased even when nothing depends on streaks. An early run of makes leaves fewer makes for the remaining shots, so Wald p-values are wrong.

**Procedure.** Within each player-game, whole shots are re-ordered: the outcome, *p̂* and every shot attribute move together. Slot attributes stay in place: period, clock segment, minutes played and player ability. For each permutation:

1. Hotness is recomputed from the permuted order.
2. Every model is refitted with the same estimator.

For each estimate we report:

- the observed value;
- the null mean, which is the built-in bias;
- the **bias-corrected estimate**, observed minus null mean;
- the null SD;
- a two-sided rank p-value with the +1 correction;
- a **95% null-based interval**, corrected estimate ± 1.96 null SD.

The null-based interval describes the spread of the null. It is not a validated confidence interval for the effect.

**Make-vs-miss test (confirmatory).** The statistic is *T = P(make | previous make) − P(make | previous miss)*, pooled over consecutive pairs within player-games (537 after a make, 706 after a miss). Outcomes are permuted within player-game, B = 10,000. Observed *T* is −2.0 pp. The null mean is −0.4 pp, so the corrected estimate is −1.6 pp. The null SD is 2.5 pp, the 95% null-based interval is −6.5 to +3.3 pp, and p = 0.51.

**Limitation.** Exchangeability also removes real serial dependence in shot characteristics, such as consecutive shots from similar spots.

## 5. Scenario tests (`scenarios`, confirmatory)

Six scenarios describe ways that opponents and the shooter could respond to a hot streak. Each primary component compares one measure between two hotness groups and has a frozen predicted direction.

| Scenario | Comparison | Primary components (defensive / offensive) |
|---|---|---|
| A Ordinary hot streak | ordinary vs reference | 4 (2 / 2) |
| B Unexpected breakout | far vs reference | 4 (2 / 2) |
| C Delayed defensive recognition | early vs reference; late vs early | 4 (2 / 2) |
| D Defensive overreaction | moderate vs reference | 2 (1 / 1) |
| E Confidence without improved efficiency | streak with low *z* vs no streak | 3 (1 / 2) |
| F Successful defensive adaptation | far vs reference | 4 (1 / 3) |

The 21 primary components are 9 defensive and 12 offensive:

- **Defensive:** defender distance, pressure, pick coverage and denial.
- **Offensive:** shot quality, self-created shots, catch-and-shoot, catch distance and ball access.

Equivalence margins are 0.10 outcome SD for continuous measures and odds or rate ratios of 0.80 to 1.25 otherwise. Each component is fitted with the controls and fixed effects registered in the specification, with B = 1,000 permutations.

**Two separate Holm corrections** (`src/scenarios/verdict.py`):

1. **Component level.** Holm runs across the contradiction p-values of all 21 primary components. A component *contradicts* its scenario when its adjusted p ≤ 0.05.
2. **Scenario level.** Each scenario's p is the largest support p among its primary components, which makes it an intersection-union test. Holm then runs across the six scenario p-values.

A scenario is *supported* if its adjusted p ≤ 0.05. It is *contradicted* if any of its primary components contradicts, and *inconclusive* otherwise.

**Result.** All six scenarios are inconclusive and no component contradicts. One component passes on its own: lower shot quality after a streak at low *z*, in scenario E. That is not enough to support its scenario. Secondary components are exploratory and enter neither correction.

## 6. Gravity and passing (`gravity`, exploratory)

**Defensive pressure.** Tracking is sampled every 5th frame (5 fps) in live play. For an offensive player:

  *pressure = Σ over the five defenders of exp(−d / 6 ft)*

Help pressure is the same sum over the four defenders other than the assigned one.

**Expected pressure and gravity.**

- *Expected pressure* comes from a ridge regression (α = 1) on situation only. The inputs are player and ball positions, distance to the ball, teammate spacing, game and shot clock, on-ball and transition flags, possession phase, current action, chance start type and period.
- It is fitted leaving out the game being predicted, with at most 13,500 training frames per game.
- **Gravity** is observed minus expected pressure: excess defensive attention beyond what the position and situation would draw. It is not simple proximity.
- Frames are averaged to one value per player per chance.

Gravity and help gravity are regressed on each hotness measure, with Holm within each family. Across 30 tests every Holm-adjusted p is at least 0.15.

**Passing.** Two analyses:

- *Any pass received* per player-chance.
- A conditional-logit *receiver choice* among teammates on completed passes.

Both use B = 999. The odds ratios are 1.01 and 0.99 per SD of hotness.

## 7. Shot selection (`selection`, exploratory)

There are six registered models. All absorb player-game fixed effects and control for minutes played, period and clock segment. The reported p-values are unadjusted. The detectable sizes use Bonferroni across the six models, which equals Holm for a single planted test.

| Shot type | Odds ratio per SD of hotness | 95% null-based interval | Detectable size (Bonferroni, 6 models) |
|---|---|---|---|
| Dribble pull-ups | 1.50 | 1.12 to 2.00 | 1.67 |
| Drives | 0.70 | 0.52 to 0.95 | 0.59 |

**Robustness.** When permutations stay within each half, both associations shrink: pull-ups to 1.33 (p = 0.031) and drives to 0.79 (p = 0.10). So part of the pattern is drift within games.

## 8. Power simulations (`power`, `python run_all.py --with-power`)

**Make-vs-miss.** The real players, shots and order are kept. Each shot is made with probability

  *pₜ = p̂ₜ + δ (yₜ₋₁ − p̂ₜ₋₁)*, clipped to (0.0001, 0.9999)

where the 26 shots without *p̂* use the mean *p̂*. The make rate after a make is raised by δ(1 − p̂) and after a miss lowered by δp̂, so **δ is the planted gap in percentage points between the two make rates**.

The grid is ±2, 4, 6, 8 and 10 pp, with 500 replications × 2,000 permutations.

| Planted δ | 4 pp | 6 pp | 10 pp |
|---|---|---|---|
| Power | 19% | 38% | 78% |

80% power is not reached within the grid. The corrected estimate recovers about 64% of δ. The null rejection rate is 5.8%.

**Scenario components.**

- **Null datasets.** Shots are re-ordered within player-game and redrawn as Bernoulli(*p̂*). Every other outcome is redrawn from its family (gaussian, binomial or Poisson) with the real mean or rate and per-player effects, on the real rows.
- **Effect parameter.** It shifts the comparison group of each directional primary component of one scenario, in the predicted direction. The shift is in outcome SDs for continuous measures, in log-odds for binary and in log-rate for counts. The grid runs from 0 to 3, with 200 null and 100 alternative replications, B = 300.
- **Detection.** A normal-approximation p (*z* = estimate / null SD), with Holm across the 12 directional components. Components predicted *no change* or *not lower* cannot be supported at this sample size and are left out.

This is component-level power. Power under the full six-scenario verdict rule was **not** simulated; `src/power/power.py --joint-verdict` is an option for that.

Detectable sizes (80% power after Holm, on the planted scale):

| Measure | Detectable size |
|---|---|
| Defender distance, late vs early | 3.8 ft |
| Denial share | 10.8 pp |
| Shot quality after a streak | 10.9 pp |
| Six far-tier components | not reached within the grid |

The recovery ratio is 0.46 to 1.53 depending on the measure. Under the null, single components reject 2.5% to 9% of the time and the Holm family 5%. Neither verdict-level Holm correction fired in any of the 200 null datasets.

**Gravity and passing** (`src/power/gravity_pass_power.py`). 100 replications, B = 100. Detectable sizes after Holm:

| Measure | Detectable size |
|---|---|
| Gravity | 0.080 SD per SD of hotness |
| Help gravity | 0.094 SD per SD of hotness |
| Any pass | odds ratio 1.19 |
| Receiver choice | odds ratio 1.27 |

Null rejection is 0% to 5% and recovery 0.78 to 0.91.

**Shot selection.** A log-odds shift per SD of hotness is planted, keeping each player-game's base rate. The detectable sizes are odds ratios of 1.67 (pull-ups) and 0.59 (drives).

**Caveat.** Apart from the planted effect, simulated outcomes are independent. Real outcomes are likely correlated, so every detectable size is optimistic.

## 9. Robustness and withdrawn results

- **Rolling adjusted-residual slopes (withdrawn).** These are the make-vs-miss secondary slopes over the last 3, 5 and 7 shots and an exponentially weighted average. They are an artifact: permuting outcomes while *p̂* stays fixed rejects 60% to 87% of the time on null data (`scripts/robustness/make_miss_rolling_artifact.py`). They are not reported.
- **Half-blocked permutations.** The half-blocked checks for the shot-level models and the shot-selection models are in `scripts/robustness/`.

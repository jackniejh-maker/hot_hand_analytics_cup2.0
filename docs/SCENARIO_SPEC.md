# Stage 4.6 pre-registered scenario specification

Rendered by `stage46.spec.render_scenario_spec()` from the frozen objects in `stage46.spec`, without loading any data. The SHA-256 of this file is the specification hash recorded in `stage46_status.json` and `STAGE46_SCENARIO_REPORT.md`; changing any anomaly definition, group, scenario, component, direction, margin, measure or mechanism signature changes it.

## Performance anomaly and tiers

A row's anomaly uses only the player's shots in the game strictly before the row's reference point:

```text
z = sum(y - p) / sqrt(sum(p * (1 - p)))
```

where y is the 0/1 make indicator and p the shot's expected-make probability.

| Anomaly | Expected-make probability p | Run |
|---|---|---|
| `z_q` | `p_primary` | primary |
| `z_season` | `zone_ability_fg_pct` | sensitivity |

| Tier | z range |
|---|---|
| `reference` | `z < 0` |
| `ordinary` | `0 <= z < 1` |
| `moderate` | `1 <= z < 2` |
| `far` | `z >= 2` |

A row has a tier only when it has at least 3 prior shots in the player-game and a positive variance sum; otherwise its tier is undefined and the row is in no group. A z within 1e-09 of a threshold counts as on it, and a threshold belongs to the tier above it.

`prior_makes` counts every make among the prior shots in the game, from the player's first shot with no run start. `prior_make_streak` counts the consecutive makes immediately before the reference point and is reset to 0 by a miss.

## Groups

Each component compares a comparison group with a baseline group. Membership is read from each row's anomaly columns `tier`, `prior_makes`, `prior_make_streak`; a row with a missing value is in no group.

| Group | Definition | Comparison in | Baseline in |
|---|---|---|---|
| `reference` | `tier == reference` | - | A, B, C, D, F |
| `ordinary` | `tier == ordinary` | A | - |
| `moderate` | `tier == moderate` | D | - |
| `far` | `tier == far` | B, F | - |
| `early` | `tier in {moderate, far} and prior_makes >= 2 and prior_makes <= 3` | C | C |
| `late` | `tier in {moderate, far} and prior_makes >= 4` | C | - |
| `reference_no_streak` | `tier == reference and prior_make_streak < 2` | - | E |
| `streak_low_z` | `tier in {reference, ordinary} and prior_make_streak >= 2` | E | - |

Every component's comparison and baseline groups are disjoint (checked at import).

## Scenarios

| Scenario | Name | Group condition | Primary | Secondary |
|---|---|---|---|---|
| A | Ordinary hot streak | ordinary tier (0 <= z < 1) vs reference tier (z < 0) | 4 | 0 |
| B | Unexpected breakout | far tier (z >= 2) vs reference tier (z < 0) | 4 | 0 |
| C | Delayed defensive recognition | early = moderate or far tier with 2-3 prior makes, vs reference tier (z < 0); late = moderate or far tier with at least 4 prior makes, vs early. Moderate- or far-tier rows with fewer than 2 prior makes are in neither group. | 4 | 0 |
| D | Defensive overreaction | moderate tier (1 <= z < 2) vs reference tier (z < 0) | 2 | 6 |
| E | Confidence without improved efficiency | streak_low_z = reference or ordinary tier (z < 1) with a prior make streak of at least 2, vs reference_no_streak = reference tier (z < 0) with a prior make streak below 2. The groups are disjoint. | 3 | 1 |
| F | Successful defensive adaptation | far tier (z >= 2) vs reference tier (z < 0) | 4 | 0 |
| Total |  |  | 21 | 7 |

Pre-registered primary components: A 4, B 4, C 4, D 2, E 3, F 4 (21 in total), checked at import. Primary components decide their scenario's verdict. Secondary components are exploratory: they are reported with their estimates and unadjusted p-values and take no part in the verdicts or in either Holm family.

## Components

A component id is `scenario.measure.comparison_vs_baseline`. The direction is the predicted change of the comparison group relative to the baseline, and m is the measure's margin.

| Component | Scenario | Role | Primary/secondary | Measure | Comparison | Baseline | Direction | Margin m | Scale |
|---|---|---|---|---|---|---|---|---|---|
| `A.touch_defender_distance.ordinary_vs_reference` | A | defense | primary | `touch_defender_distance` | `ordinary` | `reference` | no_change | 0.1 | outcome SD |
| `A.aggressive_pick_coverage.ordinary_vs_reference` | A | defense | primary | `aggressive_pick_coverage` | `ordinary` | `reference` | no_change | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) |
| `A.p_primary.ordinary_vs_reference` | A | offense | primary | `p_primary` | `ordinary` | `reference` | no_change | 0.1 | outcome SD |
| `A.self_created.ordinary_vs_reference` | A | offense | primary | `self_created` | `ordinary` | `reference` | no_change | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) |
| `B.touch_defender_distance.far_vs_reference` | B | defense | primary | `touch_defender_distance` | `far` | `reference` | no_change | 0.1 | outcome SD |
| `B.n_def_within_6ft_start.far_vs_reference` | B | defense | primary | `n_def_within_6ft_start` | `far` | `reference` | no_change | 0.22314355131420976 | log-rate (IRR 0.80 to 1.25) |
| `B.self_created.far_vs_reference` | B | offense | primary | `self_created` | `far` | `reference` | increase | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) |
| `B.p_primary.far_vs_reference` | B | offense | primary | `p_primary` | `far` | `reference` | decrease | 0.1 | outcome SD |
| `C.shot_defender_distance.early_vs_reference` | C | defense | primary | `shot_defender_distance` | `early` | `reference` | not_lower | 0.1 | outcome SD |
| `C.shot_defender_distance.late_vs_early` | C | defense | primary | `shot_defender_distance` | `late` | `early` | decrease | 0.1 | outcome SD |
| `C.p_primary.early_vs_reference` | C | offense | primary | `p_primary` | `early` | `reference` | not_lower | 0.1 | outcome SD |
| `C.contested.late_vs_early` | C | offense | primary | `contested` | `late` | `early` | increase | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) |
| `D.denial_share.moderate_vs_reference` | D | defense | primary | `denial_share` | `moderate` | `reference` | increase | 0.1 | outcome SD |
| `D.any_touch.moderate_vs_reference` | D | offense | primary | `any_touch` | `moderate` | `reference` | decrease | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) |
| `D.touch_count.moderate_vs_reference` | D | offense | secondary | `touch_count` | `moderate` | `reference` | decrease | 0.22314355131420976 | log-rate (IRR 0.80 to 1.25) |
| `D.touches_per_100_poss.moderate_vs_reference` | D | offense | secondary | `touches_per_100_poss` | `moderate` | `reference` | decrease | 0.22314355131420976 | log-rate (IRR 0.80 to 1.25) |
| `D.first_touch_hazard.moderate_vs_reference` | D | offense | secondary | `first_touch_hazard` | `moderate` | `reference` | decrease | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) |
| `D.passes_received.moderate_vs_reference` | D | offense | secondary | `passes_received` | `moderate` | `reference` | decrease | 0.22314355131420976 | log-rate (IRR 0.80 to 1.25) |
| `D.release_time.moderate_vs_reference` | D | offense | secondary | `release_time` | `moderate` | `reference` | decrease | 0.1 | outcome SD |
| `D.passed_out.moderate_vs_reference` | D | offense | secondary | `passed_out` | `moderate` | `reference` | increase | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) |
| `E.touch_defender_distance.streak_low_z_vs_reference_no_streak` | E | defense | primary | `touch_defender_distance` | `streak_low_z` | `reference_no_streak` | no_change | 0.1 | outcome SD |
| `E.self_created.streak_low_z_vs_reference_no_streak` | E | offense | primary | `self_created` | `streak_low_z` | `reference_no_streak` | increase | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) |
| `E.p_primary.streak_low_z_vs_reference_no_streak` | E | offense | primary | `p_primary` | `streak_low_z` | `reference_no_streak` | decrease | 0.1 | outcome SD |
| `E.current_residual.streak_low_z_vs_reference_no_streak` | E | offense | secondary | `current_residual` | `streak_low_z` | `reference_no_streak` | not_higher | 0.1 | outcome SD |
| `F.touch_defender_distance.far_vs_reference` | F | defense | primary | `touch_defender_distance` | `far` | `reference` | decrease | 0.1 | outcome SD |
| `F.catch_and_shoot.far_vs_reference` | F | offense | primary | `catch_and_shoot` | `far` | `reference` | increase | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) |
| `F.self_created.far_vs_reference` | F | offense | primary | `self_created` | `far` | `reference` | decrease | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) |
| `F.catch_dist_to_hoop.far_vs_reference` | F | offense | primary | `catch_dist_to_hoop` | `far` | `reference` | increase | 0.1 | outcome SD |

## Directions and margins

| Direction | Prediction |
|---|---|
| increase | the comparison group is higher than the baseline |
| decrease | the comparison group is lower than the baseline |
| no_change | equivalence: the difference lies inside (-m, m) |
| not_lower | non-inferiority: the comparison group is not lower than the baseline by m or more |
| not_higher | non-superiority: the comparison group is not higher than the baseline by m or more |

The margin m applies to no_change, not_lower and not_higher. It is in outcome-SD units for gaussian measures and on the log-odds (binomial) or log-rate (poisson) scale for binary and count measures, where it bounds the odds or rate ratio between exp(-m) and exp(m). Family defaults: binomial 0.22314355131420976 log-odds (OR 0.80 to 1.25); poisson 0.22314355131420976 log-rate (IRR 0.80 to 1.25); gaussian 0.1 outcome SD. A measure may set its own margin.

## Measure registry

A measure's name is its outcome column on its panel. Controls are continuous columns and factors categorical columns of the same panel, and the player effect is absorbed in every model.

| Measure | Panel | Family | Controls | Factors | Margin m | Scale | Offset | Tracking |
|---|---|---|---|---|---|---|---|---|
| `catch_and_shoot` | shot | binomial | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third` | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) | - | no |
| `contested` | shot | binomial | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third` | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) | - | no |
| `current_residual` | shot | gaussian | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third` | 0.1 | outcome SD | - | no |
| `p_primary` | shot | gaussian | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third` | 0.1 | outcome SD | - | no |
| `self_created` | shot | binomial | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third` | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) | - | no |
| `shot_defender_distance` | shot | gaussian | `player_prior_fg_pct`, `shooter_minutesPlayedBefore`, `distance`, `shotClock` | `gameId`, `period`, `quarter_third` | 0.1 | outcome SD | - | yes |
| `aggressive_pick_coverage` | touch | binomial | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third`, `chance_startType` | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) | - | no |
| `catch_dist_to_hoop` | touch | gaussian | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third`, `chance_startType` | 0.1 | outcome SD | - | no |
| `n_def_within_6ft_start` | touch | poisson | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third`, `chance_startType` | 0.22314355131420976 | log-rate (IRR 0.80 to 1.25) | - | yes |
| `passed_out` | touch | binomial | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third`, `chance_startType` | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) | - | no |
| `release_time` | touch | gaussian | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third`, `chance_startType` | 0.1 | outcome SD | - | no |
| `touch_defender_distance` | touch | gaussian | `player_prior_fg_pct`, `shooter_minutesPlayedBefore` | `gameId`, `period`, `quarter_third`, `chance_startType` | 0.1 | outcome SD | - | yes |
| `any_touch` | opportunity | binomial | `minutesPlayedBefore`, `follow_up_same_possession` | `gameId`, `period`, `quarter_third`, `chance_startType`, `transition` | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) | - | no |
| `denial_share` | opportunity | gaussian | `minutesPlayedBefore`, `follow_up_same_possession` | `gameId`, `period`, `quarter_third`, `chance_startType`, `transition` | 0.1 | outcome SD | - | yes |
| `passes_per_open_second` | opportunity | poisson | `minutesPlayedBefore`, `follow_up_same_possession` | `gameId`, `period`, `quarter_third`, `chance_startType`, `transition` | 0.22314355131420976 | log-rate (IRR 0.80 to 1.25) | `log(open_seconds)` | yes |
| `passes_received` | opportunity | poisson | `minutesPlayedBefore`, `follow_up_same_possession` | `gameId`, `period`, `quarter_third`, `chance_startType`, `transition` | 0.22314355131420976 | log-rate (IRR 0.80 to 1.25) | - | no |
| `touch_count` | opportunity | poisson | `minutesPlayedBefore`, `follow_up_same_possession` | `gameId`, `period`, `quarter_third`, `chance_startType`, `transition` | 0.22314355131420976 | log-rate (IRR 0.80 to 1.25) | - | no |
| `touches_per_100_poss` | player_possession | poisson | `minutesPlayedBefore` | `gameId`, `period`, `quarter_third`, `chance_startType`, `transition` | 0.22314355131420976 | log-rate (IRR 0.80 to 1.25) | - | no |
| `first_touch_hazard` | person_second | binomial | `minutesPlayedBefore`, `follow_up_same_possession` | `gameId`, `period`, `quarter_third`, `chance_startType`, `transition`, `time_bin` | 0.22314355131420976 | log-odds (OR 0.80 to 1.25) | - | no |

Tracking measures are computed from tracking frames. They are fit on usable chances (qualityIndex >= 3) in the primary run and on all chances in the all-chances sensitivity run; event-derived measures always use all chances.

No measure controls for `p_primary`. `teammate_usage` (summed season usage of the other four on-court offensive players) is reserved for the mechanism diagnostic.

### Measure definitions

- `catch_and_shoot` (shot): 1 if the shot is catch-and-shoot (shots.catchAndShoot).
- `contested` (shot): 1 if the contest level is average or plus (shots.contested); blocked shots are missing because a block is always a miss.
- `current_residual` (shot): Y_raw - p_primary of the shot itself (Stage 4 residual_primary); a shot attribute that moves with its shot under permutation.
- `p_primary` (shot): Expected-make probability of the shot (frozen Stage 3 model, vendor shotQuality / 100).
- `self_created` (shot): 1 if the shot is not catch-and-shoot and its complexShotType is dribblePullUp, stepback, shakeAndRaise or offMove, or its touch includes an isolation or a drive with category iso.
- `shot_defender_distance` (shot): Tracked distance (ft) from the shooter to the nearest defender at the shot start (Stage 4.5 tracking_defender_distance_start), controlling for shot distance and shot clock.
- `aggressive_pick_coverage` (touch): 1 if a pick on the touch has the player as ball handler and bhrDefType is blitz or scrDefType is blitz or show.
- `catch_dist_to_hoop` (touch): Distance (ft) from the touch start location to the fitted offensive hoop, on frontcourt touches only: a touch is in the frontcourt when its event-table start location has x < 0 (the offensive half; the fitted hoop is at about (-40.75, 0)). Touches that start in the backcourt (x >= 0) or have no location are missing and drop out of the model.
- `n_def_within_6ft_start` (touch): Number of defenders within 6 ft of the player at the touch start.
- `passed_out` (touch): 1 if the touch outcomes include a pass and no shot.
- `release_time` (touch): Seconds from the touch start to the release of the shot taken on the touch (shots.releaseTime); touches carry no release-time field, so touches without a shot are missing.
- `touch_defender_distance` (touch): Tracked distance (ft) from the player to the nearest defender at the touch start.
- `any_touch` (opportunity): 1 if the player touched the ball during the chance; zero-touch player-chances are kept.
- `denial_share` (opportunity): Share of once-per-second samples, while a teammate holds the ball, in which a defender within 6 ft is between the player and the ball holder.
- `passes_per_open_second` (opportunity): Completed passes received during open seconds (a count, the design's passes_while_open), modelled as a rate with offset log(open_seconds); rows with open_seconds = 0 are excluded.
- `passes_received` (opportunity): Completed passes whose receiverId is the player, self-passes excluded.
- `touch_count` (opportunity): Number of the player's touches during the chance.
- `touches_per_100_poss` (player_possession): The player's touches in the possession, summed over its chances (a count per on-court possession; reported per 100 possessions).
- `first_touch_hazard` (person_second): 1 in the 1-second bin that contains the player's first touch of the chance, else 0; touchless chances are censored at the chance end. The time factor time_bin is the bin index capped at 24 (FIBA shot clock): levels 0 to 23 are single seconds and level 24 pools seconds 24+.

## Access-mechanism diagnostic

The diagnostic runs when `any_touch` or `touches_per_100_poss` shows a change, a two-sided permutation p (`p_two_sided`) <= 0.05, for the `moderate` or `far` tier vs the reference tier. It is reported beside the scenario verdicts and is not part of them; its contrasts are in neither Holm family.

| Mechanism | access | off_ball_pressure | passes_per_open_second | access_after_lineup |
|---|---|---|---|---|
| `restriction`: defenders restrict the player's access | decrease | increase | no_change | stays |
| `teammate_choice`: teammates choose not to pass | decrease | no_change | decrease | stays |
| `fewer_opportunities`: fewer opportunities from lineup or role changes | decrease | no_change | no_change | shrinks_half |

The columns `access`, `off_ball_pressure`, `passes_per_open_second` are tier-vs-reference contrasts of `any_touch`, `denial_share` and `passes_per_open_second`. A column reads `increase` when the one-sided permutation p `p_increase` <= 0.05, `decrease` when the one-sided permutation p `p_decrease` <= 0.05, and `no_change` when it is not significant: the two-sided permutation p `p_two_sided` > 0.05. `no_change` is not an equivalence test and uses no margin. A column that reads none of these, or whose contrast is insufficient, is unresolved and matches no signature.

`shrinks_half` means the access contrast with the `teammate_usage` control is at most half the magnitude of the access contrast without it (bias-corrected estimates); `stays` means it is not. A mechanism is attributed only when every column matches its signature; otherwise the result is mixed or unresolved.

# Committed results

Summary tables from the full run (`python run_all.py --with-power`), committed so reviewers can check every reported number and redraw the README figures without rerunning the pipeline:

    python -m power.readme_figures --from-results --out-dir figures

Only aggregate results are here: estimates, intervals, p-values, verdicts, power and detectable-size tables, and bounds. Row-level panels, permutation null draws and tracking-derived data stay in the gitignored `output/`. A fresh run writes the same files to `output/<folder>/`.

| Folder | Files | What they hold |
|---|---|---|
| `readme/` | `results_summary.csv` | One row per measure in Figures 1 and 2: estimate, 95% null-based interval, null SD, 80% detectable size, lower and upper bounds (each one-sided 95%) |
| `make_miss/` | `stage5_summary.json`, `stage5_primary_observed_statistic.json` | Make-after-make test |
| `scenarios/` | `scenario_verdicts.csv`, `component_estimates.csv`, `sensitivity_comparison.csv` | Six scenario verdicts and their 21 components |
| `permutation_tracking/` | `tracking_primary_streak_estimates.csv`, `tracking_model_estimates.csv` | Defender-distance and touch models |
| `gravity/` | `gravity_permutation_estimates.csv`, `pass_access_estimates.csv` | Gravity and passing |
| `selection/` | `shot_selection_estimates.csv` | Pull-ups and drives |
| `power/`, `power_gravity_pass/` | `mde_table.csv`, `power_summary.csv` (+ `null_calibration.csv`) | Power curves and detectable sizes |
| `upper_bounds/` | five tables | Lower and upper bounds, each one-sided 95% (see `docs/TECHNICAL.md` section 9) |
| `coach_tool/` | `defense_catch_defender_ft_streak2.csv` | Coach report: catch distance after 2+ makes, per defense |

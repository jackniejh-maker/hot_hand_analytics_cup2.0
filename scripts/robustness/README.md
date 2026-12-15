# Robustness checks

These checks were added during the submission review. They decide how each result is classified. Run them from the repository root after the main pipeline:

| Script | Question | Usage |
| --- | --- | --- |
| `make_miss_rolling_artifact.py` | Are the make-vs-miss stage rolling adjusted-residual slopes an artifact of permuting outcomes while `p_hat` stays fixed? | `python scripts/robustness/make_miss_rolling_artifact.py 200 500` (replications, permutations) |
| `permutation_half_blocked.py` | Do the permutation stage shot-level models survive when permutations stay within each player-game half? | `python scripts/robustness/permutation_half_blocked.py 1000` |
| `selection_half_blocked.py` | Do the shot-selection stage selection models survive the same half-blocked null? | `python scripts/robustness/selection_half_blocked.py 4999` |

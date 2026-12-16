"""Test-inversion bounds on shot quality after streaks, before and after removing shot distance.

Shot quality is the expected make of the shot taken (p_primary, pp). The distance-adjusted
version subtracts a league-wide fit of p_primary on shot distance (cubic) and the three-point
flag, so what is left is quality *for that distance*. Both use the hot-minus-not-hot statistic
and permutation test inversion of offense_bounds.py (1,999 reorderings, values travel with their
shot). Writes output/upper_bounds/shot_quality_distance_inversion.csv.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT, HERE]

from coach_bounds import SEED  # noqa: E402
from coach_tool.defense_response import load_shots  # noqa: E402
from offense_bounds import B, run_shot_metric  # noqa: E402

OUT = os.path.join(ROOT, "output", "upper_bounds")


def distance_adjusted(f: pd.DataFrame) -> np.ndarray:
    p = 100 * f["p_primary"].to_numpy(float)
    d = pd.to_numeric(f["distance"], errors="coerce").to_numpy(float)
    three = f["three"].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy(float)
    ok = np.isfinite(p) & np.isfinite(d)
    X = np.column_stack([np.ones(len(d)), d, d ** 2, d ** 3, three])
    beta, *_ = np.linalg.lstsq(X[ok], p[ok], rcond=None)
    out = np.full(len(p), np.nan)
    out[ok] = p[ok] - X[ok] @ beta
    r2 = 1 - np.var(out[ok]) / np.var(p[ok])
    print(f"distance + three-point flag explain {r2:.0%} of the variance in shot quality")
    return out


def main() -> None:
    shots = load_shots()
    rng = np.random.default_rng(SEED)
    perms = [shots.draw(rng) for _ in range(B)]
    flat_obs = shots.flat_exposures(None)
    flat_perm = [{k: v for k, v in shots.flat_exposures(q).items() if k in ("prior_make_streak", "prev_shot_make")}
                 for q in perms]
    f = shots.frame
    metrics = {"shot_quality": 100 * f["p_primary"].to_numpy(float),
               "shot_quality_distance_adjusted": distance_adjusted(f),
               "shot_distance": pd.to_numeric(f["distance"], errors="coerce").to_numpy(float)}
    rows = []
    for name, values in metrics.items():
        unit = "ft" if name == "shot_distance" else "pp"
        for rule in ("streak2", "streak3", "prev_make"):
            rows.append(run_shot_metric(name, values, unit, rule, shots, perms, flat_obs, flat_perm))
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "shot_quality_distance_inversion.csv"), index=False)
    cols = ["measure", "hot_rule", "estimate_bias_corrected", "inv_ci95_low", "inv_ci95_high",
            "inv_one_sided95_low", "inv_one_sided95_high"]
    print(df[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

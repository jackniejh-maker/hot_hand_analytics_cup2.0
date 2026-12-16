"""Does the drop in shot quality after a streak come from longer shots?

Refits the shot-quality (p_primary) scenario components with shot distance added as a
control (distance travels with its shot under permutation, as every shot attribute does),
then with distance and shot clock. Same seed, permutations and estimator as the frozen run;
only the control set changes. Writes output/upper_bounds/shot_quality_distance.csv.

    python scripts/upper_bounds/shot_quality_distance.py [--permutations 1000]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

from scenarios.contrasts import build_component_inputs, run_component  # noqa: E402
from scenarios.spec import COMPONENTS  # noqa: E402

OUT = os.path.join(ROOT, "output", "upper_bounds")
Z95, Z90 = 1.959963984540054, 1.6448536269514722
CONTROL_SETS = {"frozen": (), "distance": ("distance",), "distance_and_clock": ("distance", "shotClock")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--permutations", type=int, default=1000)
    a = p.parse_args()
    inputs = build_component_inputs(os.path.join(ROOT, "output", "scenarios"), panel_names=("shot",))
    # Outcome SD as the power study converts it (std of p_primary in the shot panel), in pp.
    panel = pd.read_csv(os.path.join(ROOT, "output", "scenarios", "shot_panel.csv"), usecols=["p_primary"])
    sd_pp = 100 * float(np.nanstd(panel["p_primary"].to_numpy(float)))
    rows = []
    for comp in [c for c in COMPONENTS if c.measure == "p_primary" and c.primary]:
        for label, extra in CONTROL_SETS.items():
            res, draws = run_component(comp, inputs, n_permutations=a.permutations, extra_controls=extra)
            r = res.__dict__ if hasattr(res, "__dict__") else dict(res._asdict())
            est, nsd = float(r["estimate"]), float(r["null_sd"])
            rows.append(dict(component=comp.id, controls=label, status=r.get("status"), n=r.get("n"),
                             estimate_sd=est, null_sd_sd=nsd, p_two_sided=r.get("p_two_sided"),
                             ci95_low_sd=est - Z95 * nsd, ci95_high_sd=est + Z95 * nsd,
                             ci90_low_sd=est - Z90 * nsd, ci90_high_sd=est + Z90 * nsd))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    for col in ("estimate", "ci95_low", "ci95_high", "ci90_low", "ci90_high"):
        df[f"{col}_pp"] = df[f"{col}_sd"] * sd_pp
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "shot_quality_distance.csv"), index=False)


if __name__ == "__main__":
    main()

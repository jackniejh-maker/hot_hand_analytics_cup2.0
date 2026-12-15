"""Run the pre-registered scenario analysis and optional sensitivities."""
from __future__ import annotations
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)

import argparse
import os
import sys
from typing import Optional, Sequence

from scenarios.contrasts import DEFAULT_SEED
from scenarios.coverage import OUTPUT_DIR
from scenarios.pipeline import run_scenarios_analysis, write_sensitivity_comparison


def _sensitivity_label(anomaly: str, population: str, clock: str) -> str:
    parts = []
    if anomaly != "q":
        parts.append(f"anomaly-{anomaly}")
    if population != "usable":
        parts.append("all-chances")
    if clock != "chance_start":
        parts.append("frontcourt-clock")
    return "_".join(parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--hotness", default=None, help="hotness CSV (defaults to the local pipeline output).")
    parser.add_argument("--tracking-dir", default=None)
    parser.add_argument("--events-dir", default=None)
    parser.add_argument("--aggregates-path", default=None)
    parser.add_argument("--anomaly", choices=("q", "season"), default="q")
    parser.add_argument("--all-chances", action="store_true",
                        help="Include non-usable chances for tracking-derived measures.")
    parser.add_argument("--frontcourt-clock", action="store_true",
                        help="Use frontcourtFrame as the first-touch hazard clock.")
    args = parser.parse_args(argv)

    output_dir = os.path.abspath(args.output_dir)
    anomaly = args.anomaly
    population = "all" if args.all_chances else "usable"
    clock = "frontcourt" if args.frontcourt_clock else "chance_start"
    label = _sensitivity_label(anomaly, population, clock)
    common = {
        "n_permutations": args.permutations,
        "seed": args.seed,
        "hotness": args.hotness,
        "tracking_dir": args.tracking_dir,
        "events_dir": args.events_dir,
        "aggregates_path": args.aggregates_path,
    }

    if not label:
        run_scenarios_analysis(output_dir, anomaly=anomaly, population=population, clock=clock, **common)
        return 0

    primary_status = os.path.join(output_dir, "stage46_status.json")
    if not os.path.isfile(primary_status):
        print("No primary run found; creating it before the requested sensitivity run.", flush=True)
        run_scenarios_analysis(
            output_dir, anomaly="q", population="usable", clock="chance_start", **common,
        )

    sensitivity_dir = os.path.join(output_dir, "sensitivities", label)
    run_scenarios_analysis(
        sensitivity_dir, anomaly=anomaly, population=population, clock=clock, **common,
    )
    write_sensitivity_comparison(output_dir, sensitivity_dir, label, output_dir)
    print(f"Sensitivity comparison written to {os.path.join(output_dir, 'sensitivity_comparison.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

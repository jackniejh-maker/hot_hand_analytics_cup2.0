"""Run the shot-selection and shot-type streak analysis."""
from __future__ import annotations
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)

import argparse
import os
import sys

from selection.shot_selection import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PERMUTATIONS,
    DEFAULT_SEED,
    run_shot_selection_analysis,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--hotness", default=None, help="Local hotness CSV.")
    parser.add_argument("--events-dir", default=None)
    parser.add_argument("--anomaly", choices=("q", "season"), default="q")
    args = parser.parse_args(argv)
    paths = run_shot_selection_analysis(
        output_dir=os.path.abspath(args.output_dir),
        hotness=args.hotness,
        events_dir=args.events_dir,
        n_permutations=args.permutations,
        seed=args.seed,
        anomaly=args.anomaly,
    )
    print(f"Shot-selection report written to {paths['report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

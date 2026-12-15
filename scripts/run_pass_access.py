"""Run chance-level pass-access and completed-pass receiver-choice analysis."""
from __future__ import annotations
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)

import argparse
import os
import sys

from gravity.pass_access import (
    DEFAULT_PERMUTATIONS,
    DEFAULT_SEED,
    run_pass_access_analysis,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", default="output/gravity")
    parser.add_argument("--hotness", default=None, help="Local hotness CSV.")
    parser.add_argument("--tracking-dir", default=None)
    parser.add_argument("--events-dir", default=None)
    parser.add_argument("--anomaly", choices=("q", "season"), default="q")
    args = parser.parse_args(argv)
    paths = run_pass_access_analysis(
        output_dir=os.path.abspath(args.output_dir),
        hotness=args.hotness,
        tracking_dir=args.tracking_dir,
        events_dir=args.events_dir,
        n_permutations=args.permutations,
        seed=args.seed,
        anomaly=args.anomaly,
    )
    print(f"Pass-access report written to {paths['report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

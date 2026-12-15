"""Run the tracking-based defensive gravity and hotness analysis."""
from __future__ import annotations
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)

import argparse
import os
import sys

from gravity.gravity import (
    DEFAULT_PERMUTATIONS,
    DEFAULT_SEED,
    run_gravity_analysis,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sample-stride", type=int, default=5)
    parser.add_argument("--output-dir", default="output/gravity")
    parser.add_argument("--hotness", default=None, help="Local hotness CSV.")
    parser.add_argument("--tracking-dir", default=None)
    parser.add_argument("--events-dir", default=None)
    args = parser.parse_args(argv)

    def report_progress(done: int, total: int) -> None:
        print(f"Permutation inference: {done}/{total}")

    paths = run_gravity_analysis(
        output_dir=os.path.abspath(args.output_dir),
        hotness=args.hotness,
        tracking_dir=args.tracking_dir,
        events_dir=args.events_dir,
        n_permutations=args.permutations,
        seed=args.seed,
        sample_stride=args.sample_stride,
        progress=report_progress,
    )
    print(f"Gravity report written to {paths['report']}")
    print(f"Validation report written to {paths['validation_report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

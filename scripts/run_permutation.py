#!/usr/bin/env python
"""Run the permutation stage behavior-mechanism analysis."""
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)
import argparse
import os

from permutation.pipeline import run_permutation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=os.path.join("output/hotness", "stage4_hotness_dataset.csv"),
        help="hotness dataset CSV",
    )
    parser.add_argument("--output-dir", default="output/permutation")
    parser.add_argument(
        "--permutations", type=int, default=1000,
        help="Within-player-game permutations per model (default 1000)",
    )
    parser.add_argument("--seed", type=int, default=20260918)
    args = parser.parse_args()
    result = run_permutation(
        args.input, args.output_dir,
        n_permutations=args.permutations, seed=args.seed,
    )
    print(result["coverage"].to_string(index=False))
    print(f"\nModels fitted: {(result['estimates']['status'] == 'ok').sum()}")
    print(f"Report written to: {args.output_dir}")


if __name__ == "__main__":
    main()

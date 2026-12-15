#!/usr/bin/env python3
"""
Reproducible command to run the hotness stage (player ability + hotness construction
+ descriptive analysis) end-to-end.

Usage:
    python scripts/run_hotness.py [--output-dir OUTPUT_DIR]
"""
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)
import argparse

from hotness.pipeline import run_hotness


def main():
    parser = argparse.ArgumentParser(description="Run the hotness stage ability/hotness/descriptive pipeline.")
    parser.add_argument("--output-dir", default="output/hotness")
    args = parser.parse_args()

    result = run_hotness(output_dir=args.output_dir)

    print("=" * 70)
    print("HOTNESS RESULT")
    print("=" * 70)
    b = result["baseline"]
    print(f"Total shots: {b['total_shots']}  FG%: {b['fg_pct']}  mean p_hat: {b['mean_p_hat']}")
    print(f"Valid ability prior: {b['n_valid_ability_prior']} shots "
          f"({result['ability_validation']['pct_shots_with_valid_ability_prior']}%)")
    print(f"Valid prior3 window: {b['n_valid_prior3']}  Valid prior5 window: {b['n_valid_prior5']}")
    print("\nPrev make vs. prev miss:")
    print(result["prev_tbl"].to_string(index=False))
    print("\nMake-streak analysis:")
    print(result["make_streak_tbl"].to_string(index=False))
    print(f"\nOutput written to: {args.output_dir}/")


if __name__ == "__main__":
    main()

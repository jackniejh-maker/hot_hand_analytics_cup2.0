#!/usr/bin/env python3
"""
Reproducible command to run the make-vs-miss stage (within-player/game permutation test)
end-to-end.

Usage:
    python scripts/run_make_miss.py [--output-dir OUTPUT_DIR] [--permutations B] [--seed SEED]
"""
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)
import argparse

from make_miss.pipeline import run_make_miss


def main():
    parser = argparse.ArgumentParser(description="Run the make-vs-miss stage permutation test.")
    parser.add_argument("--output-dir", default="output/make_miss")
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260917)
    args = parser.parse_args()

    result = run_make_miss(output_dir=args.output_dir, B=args.permutations, seed=args.seed)

    print("=" * 70)
    print("MAKE-VS-MISS RESULT")
    print("=" * 70)
    print(f"Player-games: {result['shot_count_report']['n_player_games']} "
          f"({result['shot_count_report']['n_player_games_contributing_pairs']} contribute pairs)")
    print(f"Pairs: {result['shot_count_report']['n_pairs_total']}")
    print("\nPRIMARY (raw previous-make effect):")
    for k, v in result["primary_summary"].items():
        print(f"  {k}: {v}")
    print(f"  classification: {result['primary_classification']}")
    print("\nSECONDARY (adjusted-residual previous-make effect):")
    for k, v in result["adjusted_summary"].items():
        print(f"  {k}: {v}")
    print(f"  classification: {result['adjusted_classification']}")
    print("\nSynthetic null calibration check:")
    print(f"  well_calibrated: {result['synthetic_check']['well_calibrated']}")
    print(f"  fraction p<0.05 (raw): {result['synthetic_check']['raw_fraction_below_0.05']}")
    print(f"  KS test p-value (raw): {result['synthetic_check']['raw_ks_pvalue']}")
    print(f"\nOutput written to: {args.output_dir}/")


if __name__ == "__main__":
    main()

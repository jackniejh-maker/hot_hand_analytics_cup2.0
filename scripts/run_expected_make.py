#!/usr/bin/env python3
"""
Reproducible command to run the expected-make stage end-to-end.

Usage:
    python scripts/run_expected_make.py [--output-dir OUTPUT_DIR] [--ingest-path PATH]
"""
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)
import argparse
import sys

from expected_make.pipeline import run_expected_make


def main():
    parser = argparse.ArgumentParser(description="Run expected-make modeling & validation.")
    parser.add_argument("--output-dir", default="output/expected_make")
    parser.add_argument("--ingest-path", default=None, help="Explicit path to stage1_shots.pkl")
    args = parser.parse_args()

    result = run_expected_make(output_dir=args.output_dir, ingest_path=args.ingest_path)

    print("=" * 70)
    print("EXPECTED-MAKE RESULT")
    print("=" * 70)
    r = result["readiness"]
    print(f"Games available:       {r['n_games']}")
    print(f"LOGO CV feasible:      {r['logo_cv_feasible']}")
    print(f"CV scheme used:        {result['cv_scheme_used']}")
    print(f"Primary model:         {result['primary_model_col']}")
    print("\nModel comparison (out-of-fold):")
    print(result["comparison"].to_string())
    print(f"\nExpected-make gates satisfied (COMPLETE): {result['gating']['complete']}")
    print(f"Output written to: {args.output_dir}/")

    if not result["gating"]["complete"]:
        print("\n*** EXPECTED-MAKE STAGE IS NOT COMPLETE. See stage3_gating_status.json for why. ***")
        sys.exit(1)


if __name__ == "__main__":
    main()

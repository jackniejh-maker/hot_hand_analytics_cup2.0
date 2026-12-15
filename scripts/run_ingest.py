#!/usr/bin/env python3
"""
Reproducible command to run the ingest stage end-to-end.

Usage:
    python scripts/run_ingest.py [--output-dir OUTPUT_DIR] [--raw-dir RAW_DIR]

By default, writes all deliverables to ./output and auto-discovers raw
per-game and reference files from ./Data/data (see ingest/config.py).
Pass --raw-dir to add another local directory to search first.
"""
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)
import argparse
import sys

from ingest.pipeline import run_ingest


def main():
    parser = argparse.ArgumentParser(description="Run the ingest stage data construction & validation.")
    parser.add_argument("--output-dir", default="output/ingest", help="Directory to write ingest stage outputs to.")
    parser.add_argument("--raw-dir", action="append", default=None,
                         help="Additional directory to search for per-game/reference files "
                              "(highest priority; can be passed multiple times).")
    args = parser.parse_args()

    result = run_ingest(output_dir=args.output_dir, extra_raw_dirs=args.raw_dir)

    report = result["report"]
    print("=" * 70)
    print("INGEST COMPLETE")
    print("=" * 70)
    print(f"Games processed:      {report['games_discovered']}")
    print(f"Total shot rows:      {report['uniqueness']['n_rows']}")
    print(f"Unique shot_uid:      {report['uniqueness']['n_unique_shot_uid']}")
    print(f"Duplicate shot rows:  {report['uniqueness']['n_duplicate_shot_uid_rows']}")
    print(f"Distinct players:     {report['counts_by_player']['n_distinct_players']}")
    print(f"Non-monotonic games:  {report['ordering']['non_monotonic_games']}")
    print(f"Output written to:    {args.output_dir}/")
    print("See stage1_validation_report.json for the full report.")

    if report["uniqueness"]["n_duplicate_shot_uid_rows"] > 0 or report["ordering"]["non_monotonic_games"]:
        print("\n*** VALIDATION WARNINGS DETECTED -- see report before trusting this dataset. ***")
        sys.exit(1)


if __name__ == "__main__":
    main()

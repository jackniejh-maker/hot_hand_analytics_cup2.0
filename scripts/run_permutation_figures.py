#!/usr/bin/env python
"""Regenerate every permutation stage figure from saved outputs (no permutations are rerun).

Needs the files written by ``run_permutation.py`` and ``run_permutation_tracking.py``:
estimate tables and permutation draws in both output folders.
"""
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)
import argparse

from permutation.null_figures import build_permutation_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot-dir", default="output/permutation")
    parser.add_argument("--tracking-dir", default="output/permutation_tracking")
    args = parser.parse_args()
    for name, path in build_permutation_figures(args.shot_dir, args.tracking_dir).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()

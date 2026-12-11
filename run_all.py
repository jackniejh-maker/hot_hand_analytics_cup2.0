#!/usr/bin/env python
"""Run the whole pipeline in order, from SkillCorner's public data to the figures.

No download is needed: the data is read straight from GitHub (see
ingest/opendata.py). Outputs go to output/<step>/, which is gitignored.

    python run_all.py               # full run, default permutation counts
    python run_all.py --quick       # smoke run with few permutations
    python run_all.py --from make_miss # resume from one step
    python run_all.py --with-power  # also run the power study (several hours)
"""
import argparse
import subprocess
import sys
import time

# (name, command, permutation flag used by --quick or None)
STEPS = [
    ("ingest", ["run_ingest.py"], None),
    ("expected_make", ["run_expected_make.py"], None),
    ("hotness", ["run_hotness.py"], None),
    ("permutation", ["run_permutation.py"], "--permutations"),
    ("permutation_tracking", ["run_permutation_tracking.py"], "--permutations"),
    ("scenarios", ["run_scenarios.py"], "--permutations"),
    ("gravity", ["run_gravity.py"], "--permutations"),
    ("pass_access", ["run_pass_access.py"], "--permutations"),
    ("selection", ["run_selection.py"], "--permutations"),
    ("make_miss", ["run_make_miss.py"], "--permutations"),
    ("permutation_figures", ["run_permutation_figures.py"], None),
    ("scenarios_figures", ["run_scenarios_figures.py"], None),
    ("hotness_defender_distance", ["run_hotness_defender_distance.py"], None),
    ("coach_tool", ["-m", "coach_tool.report"], "--permutations"),
]
POWER = [("power", ["run_power.py"], None),
         ("power_gravity_pass", ["-m", "power.gravity_pass_power"], None)]
QUICK_PERMUTATIONS = "99"


def main() -> int:
    names = [s[0] for s in STEPS + POWER]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help=f"Use {QUICK_PERMUTATIONS} permutations everywhere (results not for reporting).")
    p.add_argument("--from", dest="start", choices=names, help="Skip the steps before this one.")
    p.add_argument("--with-power", action="store_true", help="Also run the power study (several hours on 4 cores).")
    args = p.parse_args()

    steps = STEPS + (POWER if args.with_power or args.start in [s[0] for s in POWER] else [])
    if args.start:
        steps = steps[[s[0] for s in steps].index(args.start):]

    for name, cmd, perm_flag in steps:
        full = [sys.executable] + cmd
        if args.quick and perm_flag:
            full += [perm_flag, QUICK_PERMUTATIONS]
        print(f"\n=== {name}: {' '.join(full[1:])}", flush=True)
        t0 = time.time()
        rc = subprocess.call(full)
        if rc != 0:
            print(f"Step {name} failed with exit code {rc}. Fix it, then rerun with --from {name}.")
            return rc
        print(f"=== {name} done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

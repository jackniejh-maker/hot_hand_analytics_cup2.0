#!/usr/bin/env python
"""Run the tracking-enabled permutation stage panel construction and inference."""
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)
import argparse
import json
import os
import sys

import pandas as pd

from permutation.null_figures import build_permutation_figures
from permutation.tracking import build_tracking_panels, run_tracking_inference
from permutation.tracking_report import write_tracking_report
from ingest.config import MATCHES_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hotness",
        default=os.path.join("output/hotness", "stage4_hotness_dataset.csv"),
        help="hotness dataset",
    )
    parser.add_argument("--tracking-dir", default=MATCHES_DIR)
    parser.add_argument("--events-dir", default=MATCHES_DIR)
    parser.add_argument(
        "--shot-estimates",
        default=os.path.join("output/permutation", "stage45_model_estimates.csv"),
        help="Shot-only permutation stage estimates to combine with tracking results",
    )
    parser.add_argument("--output-dir", default="output/permutation_tracking")
    parser.add_argument(
        "--permutations", type=int, default=1000,
        help="Within-player-game permutations per model (default 1000)",
    )
    parser.add_argument("--seed", type=int, default=20260919)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    hotness = pd.read_csv(args.hotness)
    panels = build_tracking_panels(
        tracking_dir=args.tracking_dir,
        dynamic_events_dir=args.events_dir,
    )
    for name, df in panels.items():
        out_name = "tracking_coverage.csv" if name == "coverage" else f"{name}.csv"
        df.to_csv(os.path.join(args.output_dir, out_name), index=False)

    def progress(panel, done, total):
        print(f"  {panel}: permutations {done}/{total}", file=sys.stderr, flush=True)

    estimates, draws = run_tracking_inference(
        panels, hotness, n_permutations=args.permutations, seed=args.seed,
        progress=progress, return_null=True,
    )
    estimates.to_csv(os.path.join(args.output_dir, "tracking_model_estimates.csv"), index=False)
    draws.to_csv(os.path.join(args.output_dir, "tracking_null_draws.csv"), index=False)

    primary = estimates[estimates["exposure"] == "prior_make_streak"]
    primary.to_csv(os.path.join(args.output_dir, "tracking_primary_streak_estimates.csv"), index=False)

    figure_paths = build_permutation_figures(
        os.path.dirname(os.path.abspath(args.shot_estimates)), args.output_dir
    )
    figure_path = figure_paths["mechanism_summary"]

    chance, touch, shot = panels["chance_panel"], panels["touch_panel"], panels["shot_panel"]
    summary = {
        "n_tracking_files": int(len(panels["coverage"])),
        "n_chance_player_rows": int(len(chance)),
        "n_touch_rows": int(len(touch)),
        "n_shot_rows": int(len(shot)),
        "n_makes": int(shot["made"].sum()),
        "n_misses": int((1 - shot["made"]).sum()),
        "chance_touch_rate": float(chance["offense_touch"].mean()),
        "chance_mean_tracking_defender_distance": float(chance["tracking_defender_distance_mean"].mean()),
        "touch_mean_tracking_defender_distance": float(touch["tracking_defender_distance_start"].mean()),
        "shot_mean_tracking_defender_distance": float(shot["tracking_defender_distance_start"].mean()),
        "tracking_models": int(len(estimates)),
        "tracking_models_ok": int((estimates["status"] == "ok").sum()),
        "n_permutations": int(args.permutations),
        "permutation_seed": int(args.seed),
        "integrated_figure": os.path.basename(figure_path),
        "coverage": panels["coverage"].to_dict(orient="records"),
    }
    with open(os.path.join(args.output_dir, "tracking_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    write_tracking_report(
        estimates, summary,
        {"n_permutations": args.permutations, "seed": args.seed},
        os.path.basename(figure_path),
        os.path.join(args.output_dir, "STAGE45_TRACKING_REPORT.md"),
        extra_figures=[
            ("Permutation null against the observed value (prior make streak)",
             os.path.basename(figure_paths["null_distributions"])),
            ("All hotness measures against all outcomes (permutation z)",
             os.path.basename(figure_paths["exposure_heatmap"])),
        ],
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "coverage"}, indent=2))


if __name__ == "__main__":
    main()

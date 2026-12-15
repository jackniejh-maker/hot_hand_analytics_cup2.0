#!/usr/bin/env python
"""Run the separate prior-game shooting percentage / defender-distance analysis."""
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from hotness.defender_distance_side_analysis import build_defender_distance_analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=os.path.join("output/hotness", "stage4_hotness_dataset.csv"),
        help="hotness dataset CSV",
    )
    parser.add_argument("--output-dir", default="output/hotness")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.input)
    shots, summary, stats = build_defender_distance_analysis(df)
    shots.to_csv(os.path.join(args.output_dir, "defender_distance_prior_fg_shots.csv"), index=False)
    summary.to_csv(os.path.join(args.output_dir, "defender_distance_prior_fg_summary.csv"), index=False)
    with open(os.path.join(args.output_dir, "defender_distance_prior_fg_summary.json"), "w") as f:
        json.dump({"stats": stats, "groups": summary.to_dict(orient="records")}, f, indent=2)

    by_band = summary[summary["analysis"] == "prior_game_fg_pct_band"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(
        by_band["group"],
        by_band["mean_closest_defender_distance"],
        yerr=[
            by_band["mean_closest_defender_distance"] - by_band["distance_ci_lo"],
            by_band["distance_ci_hi"] - by_band["mean_closest_defender_distance"],
        ],
        fmt="o-",
        capsize=4,
        color="#2c6fbb",
    )
    for _, row in by_band.iterrows():
        ax.annotate(f"n={int(row['n'])}", (row["group"], row["mean_closest_defender_distance"]),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xlabel("Player's FG% on earlier shots in the same game")
    ax.set_ylabel("Current shot: nearest defender distance (feet)")
    ax.set_title("Defender distance vs. prior in-game shooting percentage")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "defender_distance_vs_prior_game_fg_pct.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(stats, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

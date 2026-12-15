"""Command-line scouting report: does each defense react to hot shooters?

    python -m coach_tool.report --metric catch_defender_ft --rule streak2 --permutations 999

Writes a Markdown report, a CSV of every defense and a figure to ``--out``.
Run the pipeline first (the ingest, expected-make and hotness stages and the permutation tracking panel).
"""
from __future__ import annotations

import argparse
import os
import warnings

import pandas as pd

from .defense_response import (HOT_RULES, METRICS, build_rows, defensive_response,
                               load_shots, summarize_for_coaches, tightening_bound)
from .figures import response_forest

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output/coach_tool")


def run(metric_key: str, rule: str, n_permutations: int, seed: int, out_dir: str, by: str = "defense") -> dict:
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    metric = METRICS[metric_key]
    shots = load_shots()
    rows = build_rows(metric, shots)
    league = defensive_response(rows, shots, metric, by="league", rule=rule,
                                n_permutations=n_permutations, seed=seed).iloc[0]
    table = defensive_response(rows, shots, metric, by=by, rule=rule,
                               n_permutations=n_permutations, seed=seed)
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{by}_{metric_key}_{rule}"
    csv_path = os.path.join(out_dir, f"{stem}.csv")
    table.to_csv(csv_path, index=False)
    fig = response_forest(table, league, metric,
                          f"{metric.label}: hot ({HOT_RULES[rule][0].lower()}) vs not hot, by {by}")
    png_path = os.path.join(out_dir, f"{stem}.png")
    fig.savefig(png_path, dpi=160)

    counts = table["verdict"].str.split(" \\(").str[0].value_counts()
    lines = [
        f"# Defensive response to hot shooters: {metric.label}",
        "",
        f"Hot means: {HOT_RULES[rule][0].lower().replace('his ', 'their ')} in the same game. "
        f"{n_permutations} within-player-game permutations, seed {seed}.",
        "",
        "## League-wide",
        "",
        summarize_for_coaches(league, metric, rule),
        "",
        f"## By {by}",
        "",
        "Verdict counts: " + ", ".join(f"{k}: {v}" for k, v in counts.items()) + ".",
        "",
        "| Unit | Moments (hot) | Estimate | 95% interval | Tightening still allowed | p | Holm p | Detectable change | Reading |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in table.iterrows():
        if pd.isna(r["estimate"]):
            lines.append(f"| {r['unit']} | {r['n_rows']} ({r['n_hot_rows']}) | | | | | | | {r['verdict']} |")
            continue
        lines.append(
            f"| {r['unit']} | {r['n_rows']} ({r['n_hot_rows']}) | {r['estimate']:+.2f} {metric.unit} | "
            f"{r['ci95_low']:+.2f} to {r['ci95_high']:+.2f} | {tightening_bound(r, metric):.2f} | {r['p_value']:.3f} | {r['p_holm']:.3f} | "
            f"{r['mde_80']:.2f} {metric.unit} | {r['verdict']} |"
        )
    lines += [
        "",
        "## How to read this",
        "",
        f"- {metric.note}",
        "- Estimates compare a player with the same player in the same game. Estimate and 95% interval "
        "come from inverting the permutation test, which carries the correction for the bias streak "
        "measures have in short games.",
        "- 'Tightening still allowed' is the one-sided 95% bound: the largest tightening the data do not rule out.",
        f"- 'Detectable change' is the response this test would catch 80% of the time. "
        f"*No change detected* needs the whole interval inside {metric.practical_change:g} {metric.unit}.",
        "- Holm p corrects for testing every defense at once. Read a single team's raw p as a lead, not a finding.",
        "- Associations only: a response could reflect a lineup change or game state rather than a "
        "decision about the shooter.",
    ]
    md_path = os.path.join(out_dir, f"{stem}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return {"markdown": md_path, "csv": csv_path, "figure": png_path}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metric", choices=sorted(METRICS), default="catch_defender_ft")
    p.add_argument("--rule", choices=sorted(HOT_RULES), default="streak2")
    p.add_argument("--by", choices=["defense", "shooter"], default="defense")
    p.add_argument("--permutations", type=int, default=999)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default=DEFAULT_OUT)
    a = p.parse_args(argv)
    paths = run(a.metric, a.rule, a.permutations, a.seed, a.out, a.by)
    for k, v in paths.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

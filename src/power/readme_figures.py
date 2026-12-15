"""Candidate README exhibits built from the power study outputs.

    python -m power.readme_figures [--power-dir output/power] [--out-dir output/readme]

Writes:
  power_curve_make_miss.png      one power curve: the make-after-make test
  estimates_vs_detectable.png every tested effect next to the smallest effect
                              ten games detect 80% of the time (null-SD units)
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#1f2933"
MUTED = "#7b8794"
BLUE = "#1f5fa8"
BAND = "#e4e7eb"
RED = "#c0392b"
XLIM = 6.5

# test_id -> plain-English label, family
ROWS = [
    ("stage5.previous_make_vs_miss", "Make rate after a make vs a miss", "Shooter"),
    ("stage48.dribble_pull_up", "More pull-ups when hot*", "Shooter"),
    ("stage48.drive_to_shot", "Fewer drives when hot*", "Shooter"),
    ("C.shot_defender_distance.late_vs_early", "Defender distance at the shot", "Defence"),
    ("C.contested.late_vs_early", "Shot contested", "Defence"),
    ("D.denial_share.moderate_vs_reference", "Denial of the hot player", "Defence"),
    ("D.any_touch.moderate_vs_reference", "Hot player gets a touch", "Defence"),
    ("E.self_created.streak_low_z_vs_reference_no_streak", "Self-created shot after a streak", "Shooter"),
    ("E.p_primary.streak_low_z_vs_reference_no_streak", "Shot quality after a streak", "Shooter"),
    ("B.p_primary.far_vs_reference", "Shot quality, far above form", "Shooter"),
    ("B.self_created.far_vs_reference", "Self-created, far above form", "Shooter"),
    ("F.touch_defender_distance.far_vs_reference", "Defender distance at the catch, far above form", "Defence"),
    ("F.catch_and_shoot.far_vs_reference", "Catch-and-shoot, far above form", "Shooter"),
    ("F.catch_dist_to_hoop.far_vs_reference", "Catch distance to hoop, far above form", "Shooter"),
]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def power_curve(summary: pd.DataFrame, mde: pd.DataFrame, out_path: str,
                upper_bound: float | None = None) -> str:
    """Power curve; ``upper_bound`` (pp) shades the planted effects the data rule out (one-sided 95%)."""
    d = summary[summary.test_id == "stage5.previous_make_vs_miss"].sort_values("effect_size")
    x = d.effect_size.to_numpy() * 100
    y = d.power_unadjusted.to_numpy()
    lo, hi = d.power_unadjusted_lo.to_numpy(), d.power_unadjusted_hi.to_numpy()
    # Make-vs-miss stage rows hold the raw statistic; report it bias-corrected like every other estimate.
    obs = float(mde.loc[mde.test_id == "stage5.previous_make_vs_miss", "observed_recovered_model"].iloc[0]) * 100

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.15, lw=0)
    ax.plot(x, y, color=BLUE, lw=2.2, marker="o", ms=4.5)
    ax.axhline(0.8, color=MUTED, ls=":", lw=1)
    ax.axhline(0.05, color=MUTED, ls=":", lw=1)
    ax.text(0, 0.81, "80% power", ha="center", va="bottom", color=MUTED, fontsize=8.5)
    ax.text(4.5, 0.065, "5% false alarms", ha="center", va="bottom", color=MUTED, fontsize=8.5)
    if upper_bound is not None and np.isfinite(upper_bound):
        ax.axvspan(upper_bound, x.max() + 0.5, color=MUTED, alpha=0.12, lw=0)
        ax.text(upper_bound + 0.25, 0.72, f"Ruled out by the estimate\n(above {upper_bound:+.1f} pp,\none-sided 95%)",
                color=INK, fontsize=8.5, va="top")
    ax.axvline(obs, color=RED, lw=1.4)
    ax.text(obs + 0.3, 0.95, f"Estimate: {obs:+.1f} pp", color=RED, fontsize=8.5, va="top")
    for xi, yi in zip(x, y):
        if abs(xi) in (6, 10):
            ax.annotate(f"{yi:.0%}", (xi, yi), textcoords="offset points", xytext=(-14 if xi > 0 else 14, 4),
                        ha="center", fontsize=8.5, color=INK)
    ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels([f"{t:.0%}" for t in ax.get_yticks()])
    ax.set_xlabel("True change in make rate after a make (percentage points, planted)")
    ax.set_ylabel("Chance ten games detect it")
    title = ("Ten games often miss a hot hand, but this estimate makes one above 3 points unlikely"
             if upper_bound is not None and np.isfinite(upper_bound)
             else "A real 10-point hot hand would still be missed one time in four")
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color=BAND, lw=0.8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


GRAVITY_ROWS = [
    ("stage47.gravity_all.z_q", "Extra defensive attention (gravity)*", "Defence"),
    ("stage47.help_gravity_offball.z_q", "Help defence toward the hot player*", "Defence"),
    ("stage47.any_pass_received", "Hot player receives a pass*", "Shooter"),
    ("stage47.receiver_choice_all_sets", "Passer picks the hot player*", "Shooter"),
]


def _gravity_rows(gravity_mde: pd.DataFrame | None) -> list[dict]:
    if gravity_mde is None:
        return []
    rows = []
    for tid, label, fam in GRAVITY_ROWS:
        m = gravity_mde[gravity_mde.test_id == tid]
        if m.empty:
            continue
        m = m.iloc[0]
        sd = float(m.null_sd_model)
        reached = m.mde_family_80_status in ("ok", "censored_low")
        mde = float(m.mde_family_80_model) if reached else XLIM * sd
        rows.append(dict(label=label, family=fam, z=m.observed_effect_model / sd,
                         lo=m.observed_ci_low_model / sd, hi=m.observed_ci_high_model / sd,
                         mde=mde / sd, reached=reached))
    return rows


def estimates_vs_detectable(summary: pd.DataFrame, mde: pd.DataFrame, coach: dict | None, out_path: str,
                            gravity_mde: pd.DataFrame | None = None) -> str:
    rows = []
    for tid, label, fam in ROWS:
        m = mde[mde.test_id == tid].iloc[0]
        sd = float(m.null_sd_model)
        est = float(m.observed_recovered_model if tid.startswith("stage5") else m.observed_effect_model)
        lo, hi = m.observed_ci_low_model, m.observed_ci_high_model
        if pd.isna(lo):
            lo, hi = est - 1.96 * sd, est + 1.96 * sd
        mde_model = m.mde_family_80_model if m.mde_family_80_status == "ok" else np.nan
        if pd.isna(mde_model) and tid.startswith("stage5"):
            mde_model = m.mde_unadjusted_80_model
        reached = not pd.isna(mde_model)
        if not reached:
            mde_model = summary.loc[summary.test_id == tid, "effect_size"].abs().max()
        rows.append(dict(label=label, family=fam, z=est / sd, lo=lo / sd, hi=hi / sd,
                         mde=float(mde_model) / sd, reached=reached))
    if coach:
        rows.insert(3, dict(label="Coach tool: defender distance at the catch*", family="Defence",
                            z=coach["estimate"] / coach["null_sd"], lo=coach["lo"] / coach["null_sd"],
                            hi=coach["hi"] / coach["null_sd"], mde=coach["mde"] / coach["null_sd"], reached=True))
    rows[8:8] = _gravity_rows(gravity_mde)
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(df) + 1.3), dpi=200)
    yy = np.arange(len(df))[::-1]
    for y, r in zip(yy, df.itertuples()):
        if r.reached:
            ax.add_patch(plt.Rectangle((-r.mde, y - 0.32), 2 * r.mde, 0.64, color=BAND, lw=0))
        else:
            ax.add_patch(plt.Rectangle((-XLIM, y - 0.32), 2 * XLIM, 0.64, facecolor="white",
                                       edgecolor=BAND, hatch="////", lw=0))
        ax.plot([r.lo, r.hi], [y, y], color=INK if r.family == "Shooter" else BLUE, lw=1.4)
        ax.plot(r.z, y, "o", color=INK if r.family == "Shooter" else BLUE, ms=5)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels(df.label, fontsize=8.5)
    ax.set_xlabel("Effect in null SDs (dot: estimate; line: 95% null-based interval)")
    ax.set_xlim(-XLIM, XLIM)
    fig.suptitle("No estimate reaches the size ten games detect reliably",
                 x=0.02, ha="left", fontsize=11, color=INK)
    fig.text(0.02, 0.01, "Grey: smallest effect detected 80% of the time (Holm-adjusted within its family). "
                         "Hatched: never reached in the simulated range.\nBlue: defence; black: shooter or teammates. "
                         "*Exploratory; unstarred rows are confirmatory. Every interval is the estimate \u00b11.96 null SD.", fontsize=7.5, color=MUTED,
             ha="left", va="bottom")
    _style(ax)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def coach_league(n_permutations: int = 999) -> dict | None:
    try:
        from coach_tool.defense_response import METRICS, build_rows, defensive_response, load_shots
    except ImportError:
        return None
    shots = load_shots()
    metric = METRICS["catch_defender_ft"]
    res = defensive_response(build_rows(metric, shots), shots, metric, by="league", rule="streak2",
                             n_permutations=n_permutations)
    r = res.iloc[0]
    return dict(estimate=float(r.estimate), lo=float(r.ci95_low), hi=float(r.ci95_high),
                mde=float(r.mde_80), null_sd=float(r.mde_80) / 2.8)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--power-dir", default="output/power")
    p.add_argument("--gravity-power-dir", default="output/power_gravity_pass")
    p.add_argument("--bounds-dir", default="output/upper_bounds")
    p.add_argument("--out-dir", default="output/readme")
    p.add_argument("--no-coach", action="store_true", help="Skip the coach-tool row (saves a permutation run).")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    summary = pd.read_csv(os.path.join(a.power_dir, "power_summary.csv"))
    mde = pd.read_csv(os.path.join(a.power_dir, "mde_table.csv"))
    bound_path = os.path.join(a.bounds_dir, "offense_simulation_bounds.csv")
    bound = None
    if os.path.exists(bound_path):
        b = pd.read_csv(bound_path).set_index("test")
        bound = float(b.loc["stage5.previous_make_vs_miss", "ney_one_sided95_high"])
    print(power_curve(summary, mde, os.path.join(a.out_dir, "power_curve_make_miss.png"), bound))
    coach = None if a.no_coach else coach_league()
    gravity_path = os.path.join(a.gravity_power_dir, "mde_table.csv")
    gravity_mde = pd.read_csv(gravity_path) if os.path.exists(gravity_path) else None
    print(estimates_vs_detectable(summary, mde, coach, os.path.join(a.out_dir, "estimates_vs_detectable.png"),
                                  gravity_mde))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

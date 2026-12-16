"""Candidate README exhibits built from the power study outputs.

    python -m power.readme_figures [--power-dir output/power] [--out-dir output/readme]
    python -m power.readme_figures --from-results   # redraw from the committed results/ tables

Writes:
  results_summary.csv          one row per reported measure; the only source of numbers for both figures
                              (plus the power-curve points for Figure 1)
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


def power_curve(summary: pd.DataFrame, table: pd.DataFrame, out_path: str) -> str:
    """Figure 1: the power curve from the simulations; estimate and bound come from the results table."""
    d = summary[summary.test_id == "stage5.previous_make_vs_miss"].sort_values("effect_size")
    x = d.effect_size.to_numpy() * 100
    y = d.power_unadjusted.to_numpy()
    lo, hi = d.power_unadjusted_lo.to_numpy(), d.power_unadjusted_hi.to_numpy()
    row = table.set_index("test_id").loc["stage5.previous_make_vs_miss"]
    obs = float(row.estimate_model) * 100  # bias-corrected, like every other estimate
    lower_bound = float(row.get("bound95_lower", np.nan))
    upper_bound = float(row.get("bound95_upper", np.nan))

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.15, lw=0)
    ax.plot(x, y, color=BLUE, lw=2.2, marker="o", ms=4.5)
    ax.axhline(0.8, color=MUTED, ls=":", lw=1)
    ax.axhline(0.05, color=MUTED, ls=":", lw=1)
    ax.text(0, 0.81, "80% power", ha="center", va="bottom", color=MUTED, fontsize=8.5)
    ax.text(4.5, 0.065, "5% false alarms", ha="center", va="bottom", color=MUTED, fontsize=8.5)
    if np.isfinite(upper_bound):
        ax.axvspan(upper_bound, x.max() + 0.5, color=MUTED, alpha=0.12, lw=0)
        ax.text(upper_bound + 0.25, 0.72, f"Ruled out:\nhot hand above\n{upper_bound:+.1f} pp",
                color=INK, fontsize=8.5, va="top")
    if np.isfinite(lower_bound) and lower_bound > x.min() - 0.5:
        ax.axvspan(x.min() - 0.5, lower_bound, color=MUTED, alpha=0.12, lw=0)
        ax.text(lower_bound + 0.25, 0.97, f"\u2190 Ruled out: cold hand\nbelow {lower_bound:+.1f} pp",
                color=INK, fontsize=8.5, va="top", ha="left")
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
    if np.isfinite(upper_bound) and np.isfinite(lower_bound):
        title = (f"Ten games often miss a hot hand, but the data bound it: {lower_bound:+.1f} to "
                 f"{upper_bound:+.1f} points")
    elif np.isfinite(upper_bound):
        title = "Ten games often miss a hot hand, but this estimate makes one above 3 points unlikely"
    else:
        title = "A real 10-point hot hand would still be missed one time in four"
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

COACH_ID = "coach.catch_defender_ft.streak2"
# Coach-tool league rows (after 2+ makes), from output/upper_bounds/coach_bounds.csv: metric, test_id, label.
COACH_ROWS = [
    ("catch_defender_ft", COACH_ID, "Coach tool: defender distance at the catch*"),
    ("shot_defender_ft", "coach.shot_defender_ft.streak2", "Coach tool: defender distance at the shot*"),
]

def _load_bounds(bounds_dir: str | None) -> dict:
    """test_id -> bounds on both sides, from output/upper_bounds.

    Each value is a dict: estimate (natural units), lower / upper (one-sided 95% limits, natural
    units), lower_model / upper_model (the same on the model scale used by Figure 2), unit and the
    route behind each limit. Together the two limits are the bound pair: the smallest and largest
    change the data still allow, each at one-sided 95%.
    """
    out = {}
    if not bounds_dir or not os.path.isdir(bounds_dir):
        return out

    def read(name):
        p = os.path.join(bounds_dir, name)
        return pd.read_csv(p) if os.path.exists(p) else None

    def entry(est, lo, hi, lo_m, hi_m, unit, route_lo, route_hi):
        return dict(estimate=float(est), lower=float(lo), upper=float(hi), lower_model=float(lo_m),
                    upper_model=float(hi_m), unit=unit, route_lower=route_lo, route_upper=route_hi)

    off = read("offense_simulation_bounds.csv")
    if off is not None:
        for r in off.itertuples():
            lo, hi = r.ney_one_sided95_low, r.ney_one_sided95_high
            if str(r.test).startswith("stage5"):     # percentage points; model scale is a proportion
                lo_m, hi_m = lo / 100.0, hi / 100.0
            else:                                    # odds ratios; model scale is log odds
                lo_m, hi_m = np.log(lo), np.log(hi)
            route = "power-simulation inversion"
            out[r.test] = entry(r.estimate, lo, hi, lo_m, hi_m, r.unit, route, route)
    for name in ("scenario_bounds.csv", "gravity_pass_bounds.csv"):
        d = read(name)
        if d is None or "bound95_lower" not in d:
            continue
        for r in d.itertuples():
            out[r.test] = entry(r.estimate, r.bound95_lower, r.bound95_upper, r.bound95_lower_model,
                                r.bound95_upper_model, r.unit, r.bound_route_lower, r.bound_route_upper)
    coach = read("coach_bounds.csv")
    if coach is not None:
        for metric, tid, _ in COACH_ROWS:
            c = coach[(coach.unit == "All games") & (coach.metric == metric) & (coach.hot_rule == "streak2")]
            if c.empty:
                continue
            c = c.iloc[0]
            route = "permutation test inversion"
            out[tid] = entry(c.estimate_bias_corrected, c.inv_one_sided95_low, c.inv_one_sided95_high,
                             c.inv_one_sided95_low, c.inv_one_sided95_high, "feet", route, route)
    return out


def results_table(summary: pd.DataFrame, mde: pd.DataFrame, coach: dict | None = None,
                  gravity_mde: pd.DataFrame | None = None, bounds_dir: str | None = None) -> pd.DataFrame:
    """One row per reported measure: the single source of numbers for both README figures.

    Model-scale columns (estimate, 95% null-based interval, null SD, 80% detectable size) come from the
    power study's MDE tables; the bounds (lower and upper one-sided 95% limits, natural and model
    scale) and the estimate in natural units come from output/upper_bounds when it exists. Figure 2
    plots model-scale values divided by the null SD.
    """
    bounds = _load_bounds(bounds_dir)
    rows = []
    for tid, label, fam in ROWS:
        m = mde[mde.test_id == tid].iloc[0]
        sd = float(m.null_sd_model)
        est = float(m.observed_recovered_model if tid.startswith("stage5") else m.observed_effect_model)
        lo, hi = m.observed_ci_low_model, m.observed_ci_high_model
        if pd.isna(lo):
            lo, hi = est - 1.96 * sd, est + 1.96 * sd
        mde_model, mde_nat = m.mde_family_80_model, m.mde_family_80_natural
        if m.mde_family_80_status != "ok":
            mde_model = mde_nat = np.nan
        if pd.isna(mde_model) and tid.startswith("stage5"):
            mde_model, mde_nat = m.mde_unadjusted_80_model, m.mde_unadjusted_80_natural
        reached = not pd.isna(mde_model)
        if not reached:
            mde_model = summary.loc[summary.test_id == tid, "effect_size"].abs().max()
        rows.append(dict(test_id=tid, label=label, family=fam, model_unit=m.natural_unit,
                         estimate_model=est, ci95_low_model=float(lo), ci95_high_model=float(hi), null_sd_model=sd,
                         mde80_model=float(mde_model), mde80_reached=reached,
                         mde80_natural=float(mde_nat) if reached else np.nan))
    if coach:
        rows[3:3] = [dict(test_id=tid, label=label, family="Defence", model_unit="feet",
                          estimate_model=c["estimate"], ci95_low_model=c["lo"], ci95_high_model=c["hi"],
                          null_sd_model=c["null_sd"], mde80_model=c["mde"], mde80_reached=True, mde80_natural=c["mde"])
                     for tid, label, c in coach]
    grav = []
    if gravity_mde is not None:
        for tid, label, fam in GRAVITY_ROWS:
            g = gravity_mde[gravity_mde.test_id == tid]
            if g.empty:
                continue
            g = g.iloc[0]
            sd = float(g.null_sd_model)
            reached = g.mde_family_80_status in ("ok", "censored_low")
            grav.append(dict(test_id=tid, label=label, family=fam, model_unit=g.unit,
                             estimate_model=float(g.observed_effect_model), ci95_low_model=float(g.observed_ci_low_model),
                             ci95_high_model=float(g.observed_ci_high_model), null_sd_model=sd,
                             mde80_model=float(g.mde_family_80_model) if reached else XLIM * sd, mde80_reached=reached,
                             mde80_natural=float(g.mde_family_80_natural) if reached else np.nan))
    rows[8:8] = grav
    df = pd.DataFrame(rows)
    df.insert(3, "evidence", np.where(df.label.str.endswith("*"), "exploratory", "confirmatory"))
    df["label"] = df.label.str.rstrip("*")
    numeric = {"estimate_natural": "estimate", "bound95_lower": "lower", "bound95_upper": "upper",
               "bound95_lower_model": "lower_model", "bound95_upper_model": "upper_model"}
    text = {"natural_unit": "unit", "bound_route_lower": "route_lower", "bound_route_upper": "route_upper"}
    for col, key in {**numeric, **text}.items():
        default = np.nan if col in numeric else ""
        df[col] = [bounds[t][key] if t in bounds else default for t in df.test_id]
    return add_distance_check(df, bounds_dir)


DISTANCE_ADJ_LABEL = "shot distance held fixed"
_SQ_ID = "E.p_primary.streak_low_z_vs_reference_no_streak"


def add_distance_check(df: pd.DataFrame, bounds_dir: str | None) -> pd.DataFrame:
    """Does the drop in shot quality come from longer shots? Rows and overlays for Figure 2.

    From output/upper_bounds: the scenario-E shot-quality component refitted with shot distance
    as a control (``shot_quality_distance.csv``) becomes an overlay on its row, and the test-inversion
    results after 3+ makes (``shot_quality_distance_inversion.csv``) add two exploratory rows,
    shot quality (overlay: distance-adjusted) and shot distance. These rows have no power study,
    so no detectable-size band.
    """
    for col in ("adj_estimate_model", "adj_ci95_low_model", "adj_ci95_high_model"):
        if col not in df:
            df[col] = np.nan
    if "adj_label" not in df:
        df["adj_label"] = ""
    if not bounds_dir:
        return df
    refit = os.path.join(bounds_dir, "shot_quality_distance.csv")
    if os.path.exists(refit):
        r = pd.read_csv(refit)
        r = r[(r.component == _SQ_ID) & (r.controls == "distance")]
        if not r.empty and (df.test_id == _SQ_ID).any():
            r = r.iloc[0]
            i = df.index[df.test_id == _SQ_ID][0]
            df.loc[i, ["adj_estimate_model", "adj_ci95_low_model", "adj_ci95_high_model", "adj_label"]] = [
                r.estimate_sd, r.ci95_low_sd, r.ci95_high_sd, DISTANCE_ADJ_LABEL]
    inv_path = os.path.join(bounds_dir, "shot_quality_distance_inversion.csv")
    if not os.path.exists(inv_path) or (df.test_id == "inversion.shot_quality.streak3").any():
        return df
    inv = pd.read_csv(inv_path).set_index(["measure", "hot_rule"])
    rows = []
    for measure, label, unit in (("shot_quality", "Shot quality after 3+ makes", "pp"),
                                 ("shot_distance", "Shot distance after 3+ makes", "ft")):
        r = inv.loc[(measure, "streak3")]
        est, sd = float(r.estimate_bias_corrected), float(r.null_sd)
        row = dict(test_id=f"inversion.{measure}.streak3", label=label, family="Shooter", evidence="exploratory",
                   model_unit=unit, estimate_model=est, ci95_low_model=est - 1.96 * sd, ci95_high_model=est + 1.96 * sd,
                   null_sd_model=sd, mde80_model=np.nan, mde80_reached=False, mde80_natural=np.nan,
                   estimate_natural=est, natural_unit=unit,
                   bound95_lower=float(r.inv_one_sided95_low), bound95_upper=float(r.inv_one_sided95_high),
                   bound95_lower_model=float(r.inv_one_sided95_low), bound95_upper_model=float(r.inv_one_sided95_high),
                   bound_route_lower="permutation test inversion", bound_route_upper="permutation test inversion",
                   adj_estimate_model=np.nan, adj_ci95_low_model=np.nan, adj_ci95_high_model=np.nan, adj_label="")
        if measure == "shot_quality":
            a = inv.loc[("shot_quality_distance_adjusted", "streak3")]
            a_est, a_sd = float(a.estimate_bias_corrected), float(a.null_sd)
            row.update(adj_estimate_model=a_est, adj_ci95_low_model=a_est - 1.96 * a_sd,
                       adj_ci95_high_model=a_est + 1.96 * a_sd, adj_label=DISTANCE_ADJ_LABEL)
        rows.append(row)
    at = int(df.index[df.test_id == _SQ_ID][0]) + 1 if (df.test_id == _SQ_ID).any() else len(df)
    return pd.concat([df.iloc[:at], pd.DataFrame(rows), df.iloc[at:]], ignore_index=True)


def estimates_vs_detectable(table: pd.DataFrame, out_path: str) -> str:
    """Figure 2, drawn only from the results table."""
    df = pd.DataFrame(dict(
        label=table.label + np.where(table.evidence == "exploratory", "*", ""), family=table.family,
        z=table.estimate_model / table.null_sd_model, lo=table.ci95_low_model / table.null_sd_model,
        hi=table.ci95_high_model / table.null_sd_model,
        mde=np.where(table.mde80_reached, table.mde80_model / table.null_sd_model, XLIM),
        has_mde=table.mde80_model.notna().to_numpy(),
        a_z=table.get("adj_estimate_model", pd.Series(np.nan, index=table.index)) / table.null_sd_model,
        a_lo=table.get("adj_ci95_low_model", pd.Series(np.nan, index=table.index)) / table.null_sd_model,
        a_hi=table.get("adj_ci95_high_model", pd.Series(np.nan, index=table.index)) / table.null_sd_model,
        reached=table.mde80_reached.astype(bool),
        b_lo=table.get("bound95_lower_model", pd.Series(np.nan, index=table.index)) / table.null_sd_model,
        b_hi=table.get("bound95_upper_model", pd.Series(np.nan, index=table.index)) / table.null_sd_model))

    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(df) + 1.3), dpi=200)
    yy = np.arange(len(df))[::-1]
    for y, r in zip(yy, df.itertuples()):
        if not r.has_mde:
            pass  # not in the power study: no band
        elif r.reached:
            ax.add_patch(plt.Rectangle((-r.mde, y - 0.32), 2 * r.mde, 0.64, color=BAND, lw=0))
        else:
            ax.add_patch(plt.Rectangle((-XLIM, y - 0.32), 2 * XLIM, 0.64, facecolor="white",
                                       edgecolor=BAND, hatch="////", lw=0))
        ax.plot([r.lo, r.hi], [y, y], color=INK if r.family == "Shooter" else BLUE, lw=1.4)
        ax.plot(r.z, y, "o", color=INK if r.family == "Shooter" else BLUE, ms=5)
        if np.isfinite(r.a_z):  # same test with shot distance held fixed
            ax.plot([r.a_lo, r.a_hi], [y - 0.22, y - 0.22], color=MUTED, lw=1.1, ls=(0, (2, 1.5)))
            ax.plot(r.a_z, y - 0.22, "o", mfc="white", mec=INK, ms=5, mew=1.2)
        for b, inside, edge in ((r.b_lo, "|", "<"), (r.b_hi, "|", ">")):
            if not np.isfinite(b):
                continue
            if abs(b) <= XLIM:
                ax.plot(b, y, marker=inside, color=RED, ms=9, mew=1.6)
            else:  # beyond the axis: arrow at the edge
                ax.plot(np.sign(b) * (XLIM - 0.12), y, marker=edge, color=RED, ms=5)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels(df.label, fontsize=8.5)
    ax.set_xlabel("Effect in null SDs (dot: estimate; line: 95% null-based interval)")
    ax.set_xlim(-XLIM, XLIM)
    fig.suptitle("No estimate reaches the size ten games detect reliably",
                 x=0.02, ha="left", fontsize=11, color=INK)
    fig.text(0.02, 0.01, "Grey: smallest effect detected 80% of the time (Holm-adjusted within its family). "
                         "Hatched: never reached in the simulated range.\nBlue: defence; black: shooter or teammates. "
                         "*Exploratory; unstarred rows are confirmatory. Every interval is the estimate \u00b11.96 null SD.\n"
                         "Red ticks: bounds, the smallest and largest true change the data allow (each one-sided 95%); "
                         "arrow: beyond the axis.\nOpen circle, dashed: the same test with shot distance held fixed. "
                         "No band: not in the power study.", fontsize=7.5, color=MUTED,
             ha="left", va="bottom")
    _style(ax)
    fig.tight_layout(rect=(0, 0.085, 1, 0.97))
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def coach_league(bounds_dir: str) -> list | None:
    """League-wide coach-tool rows (after 2+ makes) from coach_bounds.csv: estimate, 95% null-based
    interval, null SD and detectable size, as (test_id, label, values)."""
    path = os.path.join(bounds_dir, "coach_bounds.csv")
    if not os.path.exists(path):
        return None
    cb = pd.read_csv(path)
    out = []
    for metric, tid, label in COACH_ROWS:
        c = cb[(cb.unit == "All games") & (cb.metric == metric) & (cb.hot_rule == "streak2")]
        if c.empty:
            continue
        c = c.iloc[0]
        out.append((tid, label, dict(estimate=float(c.estimate_bias_corrected), lo=float(c.nullspread_ci95_low),
                                     hi=float(c.nullspread_ci95_high), null_sd=float(c.null_sd),
                                     mde=float(c.mde80_planted))))
    return out or None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--power-dir", default="output/power")
    p.add_argument("--gravity-power-dir", default="output/power_gravity_pass")
    p.add_argument("--bounds-dir", default="output/upper_bounds")
    p.add_argument("--out-dir", default="output/readme")
    p.add_argument("--no-coach", action="store_true", help="Leave out the coach-tool rows.")
    p.add_argument("--from-results", action="store_true",
                   help="Redraw both figures from the committed results/ tables, without running anything.")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    if a.from_results:
        summary = pd.read_csv(os.path.join("results", "power", "power_summary.csv"))
        table = pd.read_csv(os.path.join("results", "readme", "results_summary.csv"))
        print(power_curve(summary, table, os.path.join(a.out_dir, "power_curve_make_miss.png")))
        print(estimates_vs_detectable(table, os.path.join(a.out_dir, "estimates_vs_detectable.png")))
        return 0
    summary = pd.read_csv(os.path.join(a.power_dir, "power_summary.csv"))
    mde = pd.read_csv(os.path.join(a.power_dir, "mde_table.csv"))
    coach = None if a.no_coach else coach_league(a.bounds_dir)
    gravity_path = os.path.join(a.gravity_power_dir, "mde_table.csv")
    gravity_mde = pd.read_csv(gravity_path) if os.path.exists(gravity_path) else None
    table = results_table(summary, mde, coach, gravity_mde, a.bounds_dir)
    table_path = os.path.join(a.out_dir, "results_summary.csv")
    table.to_csv(table_path, index=False)
    print(table_path)
    table = pd.read_csv(table_path)  # the figures read only what was written
    print(power_curve(summary, table, os.path.join(a.out_dir, "power_curve_make_miss.png")))
    print(estimates_vs_detectable(table, os.path.join(a.out_dir, "estimates_vs_detectable.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

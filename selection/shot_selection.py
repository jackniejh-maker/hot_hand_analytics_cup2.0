"""Within-player-game hotness and shot-selection analysis (Shot-selection stage)."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ingest import opendata
from ingest.config import MATCHES_DIR, discover_paths
from permutation.permutation import ModelSpec, Panel, ShotTable, fit_model
from scenarios.anomaly import ANOMALY_DEFINITIONS, anomaly_at, flat_anomaly
from scenarios.opportunity import load_game_events, load_shot_table
from make_miss.inference import summarize_null


DEFAULT_OUTPUT_DIR = "output/selection"
DEFAULT_PERMUTATIONS = 999
DEFAULT_SEED = 48
DRIVE_SHOT_END_TYPES = frozenset({"pullup", "shotNearBasket"})
SELECTION_TYPES = ("catch_and_shoot", "drive_to_shot", "dribble_pull_up")
RESIDUAL_TYPES = SELECTION_TYPES
MIN_SPLIT_GAMES = 2
Z95 = 1.959963984540054


def build_shot_selection_panel(
    shots: ShotTable,
    events: Mapping[int, Mapping[str, list]],
    anomaly: str = "q",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label shot types, conservatively link drives, and attach prior hotness."""
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(f"Unknown anomaly {anomaly!r}; expected one of {tuple(ANOMALY_DEFINITIONS)}.")
    frame = shots.frame.copy().reset_index(drop=True)
    required = (
        "shotId", "gameId", "period", "chanceId", "possessionId", "touchId",
        "startFrame", "shooterId", "canonical_player_id", "Y_raw", "p_primary",
        "catchAndShoot", "complexShotType", "shooter_minutesPlayedBefore",
        "quarter_third", "residual_primary",
    )
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Shot-selection analysis needs shot columns {missing}.")
    if frame["shotId"].duplicated().any():
        raise ValueError("shotId repeats in the shot-selection panel.")
    absent = sorted(set(frame["gameId"].astype(int)) - {int(game) for game in events})
    if absent:
        raise ValueError(f"No dynamic events were given for games {absent}.")

    catch = _parse_flag_column(frame["catchAndShoot"], "catchAndShoot")
    complex_type = frame["complexShotType"].to_numpy(dtype=object)
    stepback = np.array([
        np.nan if _is_missing(value) else float(value == "stepback")
        for value in complex_type
    ])
    dribble_pull_up = np.array([
        np.nan if _is_missing(value) else float(value == "dribblePullUp")
        for value in complex_type
    ])
    drive_to_shot, drive_counts = _link_drive_shots(frame, events)

    y = pd.to_numeric(frame["Y_raw"], errors="coerce").to_numpy(float)
    p = pd.to_numeric(frame["p_primary"], errors="coerce").to_numpy(float)
    residual = y - p
    recorded_residual = pd.to_numeric(frame["residual_primary"], errors="coerce").to_numpy(float)
    if not np.array_equal(np.isnan(residual), np.isnan(recorded_residual)):
        raise ValueError("Y_raw - p_primary has a different missing pattern from residual_primary.")
    known = np.isfinite(residual) & np.isfinite(recorded_residual)
    if known.any() and np.max(np.abs(residual[known] - recorded_residual[known])) > 1e-9:
        raise ValueError("Y_raw - p_primary disagrees with residual_primary.")

    flat = flat_anomaly(shots, ANOMALY_DEFINITIONS[anomaly])
    flat_index = shots.offsets[shots.group_of] + shots.slot
    exposure = anomaly_at(flat, flat_index)
    panel = pd.DataFrame({
        "shotId": frame["shotId"],
        "gameId": frame["gameId"].astype(int),
        "period": frame["period"],
        "chanceId": frame["chanceId"],
        "possessionId": frame["possessionId"],
        "touchId": frame["touchId"],
        "startFrame": frame["startFrame"].astype(int),
        "shooterId": frame["shooterId"].astype(int),
        "canonical_player_id": frame["canonical_player_id"].astype(int),
        "complexShotType": frame["complexShotType"],
        "catch_and_shoot": catch,
        "stepback": stepback,
        "dribble_pull_up": dribble_pull_up,
        "drive_to_shot": drive_to_shot,
        "drive_touch_match_count": drive_counts["touch_match_count"],
        "drive_same_player_count": drive_counts["same_player_count"],
        "drive_context_match_count": drive_counts["context_match_count"],
        "drive_shot_event_count": drive_counts["shot_event_count"],
        "Y_raw": y,
        "p_primary": p,
        "current_residual": residual,
        "shooter_minutesPlayedBefore": pd.to_numeric(
            frame["shooter_minutesPlayedBefore"], errors="coerce"
        ),
        "quarter_third": frame["quarter_third"],
        "group": shots.group_of,
        "k": shots.slot,
        "z": exposure["z"],
        "tier": exposure["tier"],
        "n_prior": exposure["n_prior"],
    })
    coverage = _shot_selection_coverage(panel)
    coverage = coverage.merge(drive_counts["coverage"], on="gameId", how="left")
    return panel, coverage


def run_shot_selection_inference(
    panel: pd.DataFrame,
    shots: ShotTable,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    anomaly: str = "q",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate selection and within-type residual associations with shot-order nulls."""
    if isinstance(n_permutations, bool) or int(n_permutations) != n_permutations or n_permutations < 2:
        raise ValueError("n_permutations must be an integer of at least two.")
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(f"Unknown anomaly {anomaly!r}; expected one of {tuple(ANOMALY_DEFINITIONS)}.")
    model_panel = _make_model_panel(panel, shots)
    specs = _model_specs()
    observed_flat = flat_anomaly(shots, ANOMALY_DEFINITIONS[anomaly])
    observed_z = anomaly_at(observed_flat, model_panel.flat_index)["z"]
    observed_cols = model_panel.materialize(None)
    observed: dict[str, dict[str, Any]] = {}
    for spec in specs:
        fitted = fit_model(
            model_panel, observed_cols, exposure=observed_z, spec=spec, with_covariance=True
        )
        if fitted["status"] != "ok":
            raise RuntimeError(f"Observed model {spec.outcome!r} failed: {fitted['status']}.")
        observed[spec.outcome] = fitted

    draws = {spec.outcome: np.full(int(n_permutations), np.nan) for spec in specs}
    rng = np.random.default_rng(seed)
    for draw_index in range(int(n_permutations)):
        permutation = shots.draw(rng)
        permuted_flat = flat_anomaly(
            shots, ANOMALY_DEFINITIONS[anomaly], permutation
        )
        permuted_z = anomaly_at(permuted_flat, model_panel.flat_index)["z"]
        columns = model_panel.materialize(permutation)
        for spec in specs:
            fitted = fit_model(model_panel, columns, exposure=permuted_z, spec=spec)
            if fitted["status"] == "ok":
                draws[spec.outcome][draw_index] = fitted["statistic"]

    estimate_rows: list[dict[str, Any]] = []
    null_rows: list[dict[str, Any]] = []
    for spec in specs:
        name = spec.outcome
        fitted = observed[name]
        summary = summarize_null(fitted["statistic"], draws[name])
        if summary["n_permutations"] < 2:
            raise RuntimeError(f"Model {name!r} produced fewer than two valid permutation fits.")
        corrected = fitted["statistic"] - summary["null_mean"]
        row = {
            "model": name,
            "family": spec.family,
            "estimand": (
                "shot-selection odds" if spec.family == "binomial"
                else "within-type adjusted residual"
            ),
            "status": fitted["status"],
            "n_rows": int(fitted["n"]),
            "n_player_game_clusters": int(fitted["n_player_game_clusters"]),
            "estimate_log_scale": fitted["statistic"],
            "null_mean": summary["null_mean"],
            "bias_corrected_estimate": corrected,
            "null_sd": summary["null_sd"],
            "ci95_low": corrected - Z95 * summary["null_sd"],
            "ci95_high": corrected + Z95 * summary["null_sd"],
            "p_value_permutation": summary["empirical_p_value_rank_based"],
            "p_value_two_sided": summary["empirical_p_value_two_sided"],
            "n_permutations": summary["n_permutations"],
            "observed_cluster_robust_se": fitted["cluster_robust_se"],
        }
        if spec.family == "binomial":
            row.update({
                "ratio_per_sd": float(np.exp(corrected)),
                "ratio_ci95_low": float(np.exp(row["ci95_low"])),
                "ratio_ci95_high": float(np.exp(row["ci95_high"])),
            })
        else:
            row.update({
                "ratio_per_sd": np.nan,
                "ratio_ci95_low": np.nan,
                "ratio_ci95_high": np.nan,
            })
        estimate_rows.append(row)
        null_rows.extend(
            {"model": name, "permutation": index + 1, "statistic": float(value)}
            for index, value in enumerate(draws[name])
        )
    return pd.DataFrame(estimate_rows), pd.DataFrame(null_rows)


def build_player_appetite_split(
    panel: pd.DataFrame,
    game_order: Sequence[int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Describe shot mix in chronologically split games without fitting a trait model."""
    ordered_games = [int(game) for game in game_order]
    if len(ordered_games) < MIN_SPLIT_GAMES or len(set(ordered_games)) != len(ordered_games):
        raise ValueError("The appetite split needs at least two distinct games in chronological order.")
    observed_games = set(panel["gameId"].astype(int))
    if observed_games != set(ordered_games):
        raise ValueError("Chronological game order must contain exactly the panel's games.")
    split_at = len(ordered_games) // 2
    first_games, second_games = set(ordered_games[:split_at]), set(ordered_games[split_at:])
    frame = panel.copy()
    frame["split"] = np.where(frame["gameId"].isin(first_games), "first", "second")
    rows = []
    for player_id, player_rows in frame.groupby("canonical_player_id", sort=True):
        row: dict[str, Any] = {"canonical_player_id": int(player_id)}
        for split_name, split_games in (("first", first_games), ("second", second_games)):
            subset = player_rows[player_rows["gameId"].isin(split_games)]
            row[f"{split_name}_n_shots"] = int(len(subset))
            row[f"{split_name}_n_games"] = int(subset["gameId"].nunique())
            for category in SELECTION_TYPES:
                valid = subset[category].notna()
                n_valid = int(valid.sum())
                n_category = int((subset.loc[valid, category] == 1).sum())
                row[f"{split_name}_{category}_n"] = n_category
                row[f"{split_name}_{category}_denominator"] = n_valid
                row[f"{split_name}_{category}_rate"] = n_category / n_valid if n_valid else np.nan
        row["appears_in_both_splits"] = row["first_n_shots"] > 0 and row["second_n_shots"] > 0
        rows.append(row)
    result = pd.DataFrame(rows)
    shared = result[result["appears_in_both_splits"]]
    support = {
        "n_games_first": len(first_games),
        "n_games_second": len(second_games),
        "n_players_in_both_splits": int(len(shared)),
        "median_shots_first": float(shared["first_n_shots"].median()) if not shared.empty else np.nan,
        "median_shots_second": float(shared["second_n_shots"].median()) if not shared.empty else np.nan,
        "players_with_10_or_more_shots_in_each_split": int(
            ((shared["first_n_shots"] >= 10) & (shared["second_n_shots"] >= 10)).sum()
        ),
        "stable_appetite_inference": "not_estimated",
    }
    return result, support


def run_shot_selection_analysis(
    output_dir: str | os.PathLike = DEFAULT_OUTPUT_DIR,
    hotness: pd.DataFrame | str | os.PathLike | None = None,
    events_dir: str | None = None,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    anomaly: str = "q",
) -> dict[str, str]:
    """Load local event data, run the shot-selection stage and write reproducible outputs."""
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(f"Unknown anomaly {anomaly!r}; expected one of {tuple(ANOMALY_DEFINITIONS)}.")
    shots = load_shot_table(hotness)
    events_root = events_dir or MATCHES_DIR
    events = load_game_events(shots.frame["gameId"].unique().tolist(), events_root)
    panel, coverage = build_shot_selection_panel(shots, events, anomaly)
    estimates, null_draws = run_shot_selection_inference(
        panel, shots, n_permutations, seed, anomaly
    )
    game_order = _chronological_game_order(panel["gameId"].unique(), events_root)
    appetite, appetite_support = build_player_appetite_split(panel, game_order)

    output_dir = os.fspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    files = {
        "panel": "shot_selection_panel.csv",
        "coverage": "shot_selection_coverage.csv",
        "estimates": "shot_selection_estimates.csv",
        "permutations": "shot_selection_permutations.csv",
        "appetite": "shot_appetite_split.csv",
        "report": "SHOT_SELECTION_REPORT.md",
        "figure": "shot_selection_effects.png",
    }
    panel.to_csv(os.path.join(output_dir, files["panel"]), index=False)
    coverage.to_csv(os.path.join(output_dir, files["coverage"]), index=False)
    estimates.to_csv(os.path.join(output_dir, files["estimates"]), index=False)
    null_draws.to_csv(os.path.join(output_dir, files["permutations"]), index=False)
    appetite.to_csv(os.path.join(output_dir, files["appetite"]), index=False)
    write_shot_selection_report(
        os.path.join(output_dir, files["report"]),
        panel,
        coverage,
        estimates,
        appetite_support,
        n_permutations,
        seed,
        anomaly,
        game_order,
    )
    write_shot_selection_figure(estimates, os.path.join(output_dir, files["figure"]))
    return {name: os.path.join(output_dir, filename) for name, filename in files.items()}


def write_shot_selection_report(
    path: str | os.PathLike,
    panel: pd.DataFrame,
    coverage: pd.DataFrame,
    estimates: pd.DataFrame,
    appetite_support: Mapping[str, Any],
    n_permutations: int,
    seed: int,
    anomaly: str,
    game_order: Sequence[int],
) -> str:
    """Write estimates, linkage QA and the support-limited appetite conclusion."""
    counts = _category_summary(panel)
    stepback = counts.loc[counts["category"] == "stepback"].iloc[0]
    drive_mismatch = int(coverage["shots_with_context_mismatch"].sum())
    lines = [
        "# Shot-selection and shot-type analysis (Shot-selection stage)",
        "",
        f"- Hotness: `{anomaly}` continuous anomaly, computed from shots strictly before each attempt.",
        f"- Within-player-game shot-order permutations: {n_permutations}; seed: {seed}.",
        f"- Dataset: {len(panel):,} shots across {panel['gameId'].nunique()} local games.",
        f"- Chronological appetite split: first {appetite_support['n_games_first']} games "
        f"({', '.join(map(str, game_order[:appetite_support['n_games_first']]))}) versus the remaining games.",
        "",
        "## Selection and within-type estimates",
        "",
        "| Model | Rows | Effect per SD hotness (permutation-corrected) | 95% null-based interval | Rank-based two-sided permutation p |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in estimates.iterrows():
        if row["family"] == "binomial":
            effect = f"odds ratio {row['ratio_per_sd']:.3f}"
            interval = f"[{row['ratio_ci95_low']:.3f}, {row['ratio_ci95_high']:.3f}]"
        else:
            effect = f"residual {row['bias_corrected_estimate']:.4f}"
            interval = f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]"
        lines.append(
            f"| {row['model']} | {int(row['n_rows']):,} | {effect} | {interval} "
            f"| {row['p_value_permutation']:.4f} |"
        )
    lines.extend([
        "",
        "Selection outcomes are separate binary flags, not mutually exclusive categories. "
        "The drive-to-shot label requires a drive on the same game, touch, shooter, period, chance "
        "and possession, with `direct = true` and an ending of `pullup` or `shotNearBasket`. "
        "This guards against reused touch identifiers that otherwise create false links.",
        "",
        "The within-type outcome models use the current shot's `Y_raw - p_primary` residual and "
        "condition on catch-and-shoot, drive-to-shot or dribble-pull-up shots. They do not use `p_primary` "
        "as a control in the selection models. Stepbacks are reported descriptively only because "
        f"there were {int(stepback['shots']):,} such attempts; no separate inferential model was fit.",
        "",
        "All models absorb player-game fixed effects and control for minutes played before the shot, "
        "period and game-clock segment. Estimates are observational, not causal. The permutation null "
        "reorders whole shots within player-game and therefore does not preserve serial dependence in "
        "shot types or other shot characteristics. The reported p-values are not adjusted for the "
        "multiple exploratory outcomes. The table uses the rank-based two-sided permutation p-value; "
        "the absolute-tail alternative is also included in the estimates CSV.",
        "",
        "## Stable player shot appetite",
        "",
        f"{appetite_support['n_players_in_both_splits']} players appear in both chronological halves; "
        f"their median shot counts are {appetite_support['median_shots_first']:.1f} and "
        f"{appetite_support['median_shots_second']:.1f}. Only "
        f"{appetite_support['players_with_10_or_more_shots_in_each_split']} have at least 10 attempts "
        "in each half. The split-specific per-player rates are saved in `shot_appetite_split.csv`, "
        "but no stable-appetite correlation or player-level effect is estimated because the held-out "
        "support is too thin.",
        "",
        "## Coverage",
        "",
        "| Category | Shots | Player-games | Rate among classified shots |",
        "|---|---:|---:|---:|",
    ])
    for _, row in counts.iterrows():
        lines.append(
            f"| {row['category']} | {int(row['shots']):,} | {int(row['player_games']):,} "
            f"| {row['rate']:.1%} |"
        )
    lines.extend([
        "",
        f"Drive-link QA found {drive_mismatch:,} shots with a same-player touch match but "
        "inconsistent period/chance/possession context; those were not labelled drive-to-shot.",
        "Per-game counts and the row-level labeled panel are saved beside this report.",
        "",
    ])
    path = os.fspath(path)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    return path


def write_shot_selection_figure(estimates: pd.DataFrame, path: str | os.PathLike) -> str:
    """Plot permutation-corrected selection odds and type-conditioned residuals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = estimates[estimates["status"] == "ok"].reset_index(drop=True)
    selection = table[table["family"] == "binomial"]
    residual = table[table["family"] == "gaussian"]
    fig, axes = plt.subplots(1, 2, figsize=(12, max(3.5, 0.6 * max(len(selection), len(residual)) + 1.2)))
    for axis, subset, title, zero, value, low, high, xlabel in (
        (axes[0], selection, "Shot-selection outcomes", 1.0, "ratio_per_sd",
         "ratio_ci95_low", "ratio_ci95_high", "Odds ratio per SD hotness"),
        (axes[1], residual, "Adjusted outcome within shot type", 0.0, "bias_corrected_estimate",
         "ci95_low", "ci95_high", "Residual points per SD hotness"),
    ):
        if subset.empty:
            axis.text(0.5, 0.5, "No estimable models", ha="center", va="center")
            axis.set_axis_off()
            continue
        y = np.arange(len(subset))
        estimate = subset[value].to_numpy(float)
        lower = subset[low].to_numpy(float)
        upper = subset[high].to_numpy(float)
        axis.errorbar(
            estimate, y, xerr=np.vstack([estimate - lower, upper - estimate]),
            fmt="o", color="#3B6FB6", ecolor="#8FAAD1", capsize=3,
        )
        axis.axvline(zero, color="black", linewidth=0.8)
        axis.set_yticks(y, subset["model"].astype(str))
        axis.invert_yaxis()
        axis.set_xlabel(xlabel)
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.2)
    fig.suptitle("Hotness and shot selection")
    fig.tight_layout()
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def _link_drive_shots(
    frame: pd.DataFrame,
    events: Mapping[int, Mapping[str, list]],
) -> tuple[np.ndarray, dict[str, Any]]:
    drive_index: dict[tuple[int, str], list[Mapping[str, Any]]] = defaultdict(list)
    per_game: dict[int, dict[str, int]] = {}
    for game_id, game in events.items():
        if "drives" not in game:
            raise ValueError(f"Game {game_id} is missing the drives event table.")
        per_game[int(game_id)] = {
            "shots_with_touch_event": 0,
            "shots_with_same_player_drive": 0,
            "shots_with_context_match": 0,
            "shots_with_context_mismatch": 0,
            "shots_with_drive_shot_event": 0,
            "shots_missing_touch": 0,
            "touch_match_count": 0,
            "same_player_count": 0,
            "context_match_count": 0,
            "shot_event_count": 0,
        }
        for drive in game["drives"]:
            touch_id = drive.get("touchId")
            if not _is_missing(touch_id):
                drive_index[(int(game_id), str(touch_id))].append(drive)

    label = np.full(len(frame), np.nan)
    touch_counts = np.zeros(len(frame), dtype=np.int64)
    player_counts = np.zeros(len(frame), dtype=np.int64)
    context_counts = np.zeros(len(frame), dtype=np.int64)
    shot_counts = np.zeros(len(frame), dtype=np.int64)
    for index, shot in frame.iterrows():
        game_id = int(shot["gameId"])
        if _is_missing(shot["touchId"]):
            per_game[game_id]["shots_missing_touch"] += 1
            continue
        candidates = drive_index.get((game_id, str(shot["touchId"])), [])
        touch_counts[index] = len(candidates)
        per_game[game_id]["touch_match_count"] += len(candidates)
        if candidates:
            per_game[game_id]["shots_with_touch_event"] += 1
        same_player = [
            drive for drive in candidates
            if not _is_missing(drive.get("ballhandlerId"))
            and _same_id(drive.get("ballhandlerId"), shot["shooterId"])
        ]
        player_counts[index] = len(same_player)
        per_game[game_id]["same_player_count"] += len(same_player)
        if same_player:
            per_game[game_id]["shots_with_same_player_drive"] += 1
        context_matches = [
            drive for drive in same_player
            if _same_period(drive.get("period"), shot["period"])
            and _same_key(drive.get("chanceId"), shot["chanceId"])
            and _same_key(drive.get("possessionId"), shot["possessionId"])
        ]
        context_counts[index] = len(context_matches)
        per_game[game_id]["context_match_count"] += len(context_matches)
        if context_matches:
            per_game[game_id]["shots_with_context_match"] += 1
        elif same_player:
            per_game[game_id]["shots_with_context_mismatch"] += 1
        shot_events = [
            drive for drive in context_matches
            if drive.get("endType") in DRIVE_SHOT_END_TYPES and _is_true(drive.get("direct"))
        ]
        shot_counts[index] = len(shot_events)
        per_game[game_id]["shot_event_count"] += len(shot_events)
        if shot_events:
            label[index] = 1.0
            per_game[game_id]["shots_with_drive_shot_event"] += 1
        else:
            label[index] = 0.0

    coverage_rows = []
    for game_id, counts in sorted(per_game.items()):
        coverage_rows.append({"gameId": game_id, **counts})
    return label, {
        "touch_match_count": touch_counts,
        "same_player_count": player_counts,
        "context_match_count": context_counts,
        "shot_event_count": shot_counts,
        "coverage": pd.DataFrame(coverage_rows),
    }


def _make_model_panel(frame: pd.DataFrame, shots: ShotTable) -> Panel:
    game_player = pd.MultiIndex.from_frame(frame[["gameId", "canonical_player_id"]])
    absorb = pd.factorize(game_player, sort=True)[0]
    factors = {
        column: pd.factorize(frame[column].fillna("__missing__").astype(str), sort=True)[0]
        for column in ("period", "quarter_third")
    }
    fixed = {
        "shooter_minutesPlayedBefore": pd.to_numeric(
            frame["shooter_minutesPlayedBefore"], errors="coerce"
        ).to_numpy(float),
    }
    moving = {
        category: pd.to_numeric(frame[category], errors="coerce").to_numpy(float)
        for category in (*SELECTION_TYPES, "stepback", "current_residual")
    }
    derived = {
        f"{category}_residual": _masked_residual(category)
        for category in RESIDUAL_TYPES
    }
    return Panel(
        name="shot_selection",
        shots=shots,
        group=frame["group"].to_numpy(dtype=np.int64),
        k=frame["k"].to_numpy(dtype=np.int64),
        absorb=absorb,
        cluster=absorb.copy(),
        fixed=fixed,
        factors=factors,
        moving=moving,
        derived=derived,
    )


def _masked_residual(category: str):
    def apply(columns: dict[str, np.ndarray]) -> np.ndarray:
        selected = columns[category] == 1.0
        return np.where(selected, columns["current_residual"], np.nan)

    return apply


def _model_specs() -> tuple[ModelSpec, ...]:
    specs = [
        ModelSpec(
            category, "binomial", "within_player_game_hotness",
            ("shooter_minutesPlayedBefore",), ("period", "quarter_third"),
        )
        for category in SELECTION_TYPES
    ]
    specs.extend(
        ModelSpec(
            f"{category}_residual", "gaussian", "within_player_game_hotness_by_shot_type",
            ("shooter_minutesPlayedBefore",), ("period", "quarter_third"),
        )
        for category in RESIDUAL_TYPES
    )
    return tuple(specs)


def _shot_selection_coverage(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for game_id, group in panel.groupby("gameId", sort=True):
        row: dict[str, Any] = {"gameId": int(game_id), "shots": int(len(group))}
        for category in ("catch_and_shoot", "drive_to_shot", "dribble_pull_up", "stepback"):
            values = pd.to_numeric(group[category], errors="coerce")
            valid = values.notna()
            row[f"{category}_classified"] = int(valid.sum())
            row[f"{category}_count"] = int((values[valid] == 1).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _category_summary(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for category, label in (
        ("catch_and_shoot", "catch_and_shoot"),
        ("drive_to_shot", "drive_to_shot"),
        ("dribble_pull_up", "dribble_pull_up"),
        ("stepback", "stepback"),
    ):
        values = pd.to_numeric(panel[category], errors="coerce")
        classified = values.notna()
        selected = classified & values.eq(1)
        rows.append({
            "category": label,
            "shots": int(selected.sum()),
            "player_games": int(
                panel.loc[selected, ["gameId", "canonical_player_id"]].drop_duplicates().shape[0]
            ),
            "classified_shots": int(classified.sum()),
            "rate": float(selected.sum() / classified.sum()) if classified.any() else np.nan,
        })
    return pd.DataFrame(rows)


def _chronological_game_order(game_ids: Sequence[int], events_dir: str | None) -> list[int]:
    paths = discover_paths([events_dir or MATCHES_DIR])
    matches_path = paths.reference_files.get("matches")
    if not matches_path:
        raise FileNotFoundError("The stable-appetite split requires the local matches.json dates.")
    matches = opendata.read_json(matches_path)
    requested = {int(game_id) for game_id in game_ids}
    rows = [row for row in matches if int(row["id"]) in requested]
    if {int(row["id"]) for row in rows} != requested:
        missing = sorted(requested - {int(row["id"]) for row in rows})
        raise ValueError(f"matches.json lacks dates for games {missing}.")
    if any(not row.get("date_time") for row in rows):
        raise ValueError("matches.json has a game without date_time; cannot form a chronological split.")
    rows.sort(key=lambda row: (pd.to_datetime(row["date_time"], utc=True), int(row["id"])))
    return [int(row["id"]) for row in rows]


def _parse_flag_column(values: pd.Series, name: str) -> np.ndarray:
    parsed = []
    for value in values.to_numpy(dtype=object):
        if _is_missing(value):
            parsed.append(np.nan)
        elif isinstance(value, (bool, np.bool_)):
            parsed.append(float(value))
        elif isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
            parsed.append(float(value))
        elif isinstance(value, str) and value.strip().lower() in {"true", "1", "1.0"}:
            parsed.append(1.0)
        elif isinstance(value, str) and value.strip().lower() in {"false", "0", "0.0"}:
            parsed.append(0.0)
        else:
            raise ValueError(f"Cannot read {name} flag value {value!r} as 0/1.")
    return np.asarray(parsed, dtype=float)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _is_true(value: Any) -> bool:
    if _is_missing(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in {"true", "1", "1.0"}:
        return True
    if isinstance(value, str) and value.strip().lower() in {"false", "0", "0.0"}:
        return False
    raise ValueError(f"Cannot read direct-drive flag {value!r} as a boolean.")


def _same_id(left: Any, right: Any) -> bool:
    if _is_missing(left) or _is_missing(right):
        return False
    try:
        return int(left) == int(right)
    except (TypeError, ValueError, OverflowError):
        return str(left) == str(right)


def _same_period(left: Any, right: Any) -> bool:
    return _same_id(left, right)


def _same_key(left: Any, right: Any) -> bool:
    return not _is_missing(left) and not _is_missing(right) and str(left) == str(right)

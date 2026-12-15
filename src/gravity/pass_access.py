"""Leakage-safe chance-level pass access and completed-pass receiver choice."""
from __future__ import annotations

import os
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ingest.config import MATCHES_DIR
from permutation.permutation import ModelSpec, Panel, ShotTable, fit_model
from permutation.tracking import (
    _frame_player,
    _load_event_frames,
    discover_tracking_files,
)
from scenarios.anomaly import (
    ANOMALY_DEFINITIONS,
    anomaly_at,
    attach_anomaly,
    flat_anomaly,
)
from scenarios.opportunity import (
    attach_opportunity_anomaly,
    build_opportunity_panel,
    completed_pass_receiver,
    load_canonicalization,
    load_game_events,
    load_shot_table,
)
from make_miss.inference import summarize_null


DEFAULT_OUTPUT_DIR = "output/gravity"
DEFAULT_PERMUTATIONS = 999
DEFAULT_SEED = 47
TRACKING_FEATURES = (
    "candidate_distance_to_passer",
    "candidate_nearest_defender_distance",
)


def build_pass_choice_panel(
    events: Mapping[int, Mapping[str, list]],
    canonical: Any = None,
    frames_by_game: Mapping[int, Mapping[int, dict]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build candidate alternatives for completed passes and per-game coverage.

    Candidate receivers are offensive ``chance_players`` other than the
    passer. The selected alternative is the recorded ``receiverId``; incomplete
    passes and turnovers are not receiver-choice observations.
    """
    rows: list[dict[str, Any]] = []
    coverage: list[dict[str, int]] = []
    choice_set = 0

    for game_id, game in sorted(events.items()):
        required = ("chances", "chance_players", "passes")
        missing = [name for name in required if name not in game]
        if missing:
            raise ValueError(f"Game {game_id}: dynamic events are missing {missing}.")

        chances = {str(chance["id"]): chance for chance in game["chances"]}
        roster: dict[str, dict[int, Mapping[str, Any]]] = {}
        for record in game["chance_players"]:
            if not _is_true(record.get("offense")):
                continue
            chance_id, player = record.get("chanceId"), record.get("playerId")
            if _missing(chance_id) or _missing(player):
                raise ValueError(f"Game {game_id}: offensive chance-player row lacks its key.")
            roster.setdefault(str(chance_id), {})[int(player)] = record

        stats = {
            "completed_nonself_passes": 0,
            "choice_sets_with_roster_receiver": 0,
            "receiver_not_in_roster": 0,
            "passer_missing": 0,
            "too_few_candidates": 0,
            "tracking_frames_missing": 0,
            "tracking_candidate_rows": 0,
        }
        frames = (frames_by_game or {}).get(int(game_id), {})

        for pass_record in game["passes"]:
            receiver = completed_pass_receiver(pass_record)
            if receiver is None:
                continue
            stats["completed_nonself_passes"] += 1
            chance_id = pass_record.get("chanceId")
            pass_id = pass_record.get("id")
            frame_value = pass_record.get("startFrame")
            passer_value = pass_record.get("passerId")
            if _missing(chance_id) or _missing(pass_id) or _missing(frame_value):
                raise ValueError(f"Game {game_id}: completed pass lacks chanceId, id, or startFrame.")
            if _missing(passer_value):
                stats["passer_missing"] += 1
                continue
            chance_key = str(chance_id)
            chance = chances.get(chance_key)
            if chance is None:
                raise ValueError(f"Game {game_id}: pass {pass_id!r} names missing chance {chance_id!r}.")
            passer = int(passer_value)
            candidates = roster.get(chance_key, {})
            if receiver not in candidates:
                stats["receiver_not_in_roster"] += 1
                continue
            eligible = [player for player in sorted(candidates) if player != passer]
            if receiver not in eligible:
                stats["receiver_not_in_roster"] += 1
                continue
            if len(eligible) < 2:
                stats["too_few_candidates"] += 1
                continue

            frame_index = int(frame_value)
            frame = frames.get(frame_index)
            passer_track = _frame_player(frame, passer) if frame is not None else None
            passer_xy = _xy(passer_track)
            defenders = {
                int(player_id) for player_id in (chance.get("defPlayerIds") or [])
                if not _missing(player_id)
            }
            choice_set += 1
            stats["choice_sets_with_roster_receiver"] += 1
            if frame is None:
                stats["tracking_frames_missing"] += 1

            for candidate in eligible:
                candidate_track = _frame_player(frame, candidate) if frame is not None else None
                candidate_xy = _xy(candidate_track)
                distance_to_passer = (
                    float(np.hypot(*(candidate_xy - passer_xy)))
                    if candidate_xy is not None and passer_xy is not None
                    else np.nan
                )
                defender_distances = []
                if candidate_xy is not None:
                    for defender_id in defenders:
                        if defender_id == candidate:
                            continue
                        defender_track = _frame_player(frame, defender_id) if frame is not None else None
                        defender_xy = _xy(defender_track)
                        if defender_xy is not None:
                            defender_distances.append(float(np.hypot(*(candidate_xy - defender_xy))))
                nearest_defender = min(defender_distances) if defender_distances else np.nan
                if np.isfinite(distance_to_passer) and np.isfinite(nearest_defender):
                    stats["tracking_candidate_rows"] += 1

                canonical_id = (
                    int(canonical.canonicalize(candidate)) if canonical is not None else candidate
                )
                minutes = candidates[candidate].get("minutesPlayedBefore")
                rows.append({
                    "gameId": int(game_id),
                    "chanceId": chance_id,
                    "passId": pass_id,
                    "choice_set_id": f"{game_id}:{pass_id}",
                    "reference_frame": frame_index,
                    "passerId": passer,
                    "receiverId": receiver,
                    "candidate_playerId": candidate,
                    "canonical_player_id": canonical_id,
                    "player_game_id": f"{game_id}:{canonical_id}",
                    "chosen": int(candidate == receiver),
                    "minutesPlayedBefore": _float_or_nan(minutes),
                    TRACKING_FEATURES[0]: distance_to_passer,
                    TRACKING_FEATURES[1]: nearest_defender,
                })
        coverage.append({"gameId": int(game_id), **stats})

    choice_panel = pd.DataFrame(rows)
    if not choice_panel.empty:
        group_sizes = choice_panel.groupby("choice_set_id")["chosen"].agg(["size", "sum"])
        if (group_sizes["size"] < 2).any() or not (group_sizes["sum"] == 1).all():
            raise RuntimeError("Completed-pass choice sets must have at least two candidates and one receiver.")
    return choice_panel, pd.DataFrame(coverage)


def build_pass_access_panels(
    events: Mapping[int, Mapping[str, list]],
    shots: ShotTable,
    canonical: Any = None,
    frames_by_game: Mapping[int, Mapping[int, dict]] | None = None,
    anomaly: str = "q",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build chance-start access rows, completed-pass choice sets and coverage."""
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(f"Unknown anomaly {anomaly!r}; expected one of {tuple(ANOMALY_DEFINITIONS)}.")
    opportunity = build_opportunity_panel(events, canonical)
    opportunity = attach_opportunity_anomaly(
        opportunity, shots, ANOMALY_DEFINITIONS[anomaly]
    )
    choice_panel, choice_coverage = build_pass_choice_panel(events, canonical, frames_by_game)
    opportunity_coverage = (
        opportunity.groupby("gameId", sort=True)
        .agg(
            opportunity_rows=("playerId", "size"),
            chance_rows=("chanceId", "nunique"),
            pass_receipt_count=("passes_received", "sum"),
            any_pass_receipt_rows=("passes_received", lambda values: int((values > 0).sum())),
        )
        .reset_index()
    )
    coverage = opportunity_coverage.merge(choice_coverage, on="gameId", how="outer").fillna(0)
    return opportunity, _attach_choice_anomaly(choice_panel, shots, anomaly), coverage


def _attach_choice_anomaly(panel: pd.DataFrame, shots: ShotTable, anomaly: str) -> pd.DataFrame:
    if panel.empty:
        for column in ("group", "k", "z", "n_prior"):
            panel[column] = pd.Series(dtype=float)
        return panel
    return attach_anomaly(panel, shots, ANOMALY_DEFINITIONS[anomaly])


def run_pass_access_inference(
    opportunity: pd.DataFrame,
    choice_panel: pd.DataFrame,
    shots: ShotTable,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    anomaly: str = "q",
) -> pd.DataFrame:
    """Fit chance-level and conditional receiver-choice models with shot-order nulls."""
    if isinstance(n_permutations, bool) or int(n_permutations) != n_permutations or n_permutations < 2:
        raise ValueError("n_permutations must be an integer of at least two.")
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(f"Unknown anomaly {anomaly!r}; expected one of {tuple(ANOMALY_DEFINITIONS)}.")
    chance_panel = _make_chance_model_panel(opportunity, shots)
    choice_sets = _eligible_choice_sets(choice_panel, tracking=False)
    tracked_sets = _eligible_choice_sets(choice_panel, tracking=True)
    if choice_sets.empty:
        raise ValueError("No completed-pass choice sets have at least two candidates with usable prior hotness.")
    if tracked_sets.empty:
        raise ValueError("No hotness-eligible completed-pass choice sets have complete tracking covariates.")

    chance_index = _flat_index(chance_panel["frame"], shots)
    all_choice_index = _flat_index(choice_sets, shots)
    tracked_choice_index = _flat_index(tracked_sets, shots)
    chance_specs = (
        ModelSpec("any_pass_received", "binomial", "chance_start_player_fe",
                  ("minutesPlayedBefore", "log_exposure"),
                  ("gameId", "period", "chance_startType")),
        ModelSpec("passes_received", "poisson", "chance_start_rate_player_fe", ("minutesPlayedBefore",),
                  ("gameId", "period", "chance_startType")),
    )
    offsets = np.log(chance_panel["frame"]["exposure_seconds"].to_numpy(float))
    chance_results: list[dict[str, Any]] = []
    observed_flat = flat_anomaly(shots, ANOMALY_DEFINITIONS[anomaly])
    chance_z = anomaly_at(observed_flat, chance_index)["z"]
    for spec in chance_specs:
        offset = offsets if spec.family == "poisson" else None
        observed = fit_model(
            chance_panel["model_panel"], chance_panel["model_panel"].materialize(None),
            chance_z, spec, with_covariance=True, offset=offset,
        )
        if observed["status"] != "ok":
            raise RuntimeError(f"Chance-level model {spec.outcome!r} failed: {observed['status']}.")
        chance_results.append({"name": spec.outcome, "observed": observed, "spec": spec})

    observed_choice = _fit_choice_model(choice_sets, anomaly_at(observed_flat, all_choice_index)["z"])
    observed_tracking_baseline = _fit_choice_model(
        tracked_sets, anomaly_at(observed_flat, tracked_choice_index)["z"]
    )
    observed_tracking_full = _fit_choice_model(
        tracked_sets, anomaly_at(observed_flat, tracked_choice_index)["z"], include_tracking=True
    )
    for model_name, fitted in (
        ("receiver-choice", observed_choice),
        ("tracking receiver-choice", observed_tracking_baseline),
        ("tracking-adjusted receiver-choice", observed_tracking_full),
    ):
        if fitted["status"] != "ok":
            raise RuntimeError(f"Observed {model_name} fit failed: {fitted['status']}.")
    choice_results = [
        {"name": "receiver_choice_hotness_all_sets", "observed": observed_choice, "panel": choice_sets,
         "index": all_choice_index, "tracking": False},
        {"name": "receiver_choice_hotness_tracking_complete", "observed": observed_tracking_baseline,
         "panel": tracked_sets, "index": tracked_choice_index, "tracking": False},
        {"name": "receiver_choice_hotness_plus_tracking", "observed": observed_tracking_full,
         "panel": tracked_sets, "index": tracked_choice_index, "tracking": True},
    ]

    draws = {item["name"]: np.full(int(n_permutations), np.nan) for item in chance_results + choice_results}
    choice_draw_counts = {
        item["name"]: np.zeros(int(n_permutations), dtype=np.int64) for item in choice_results
    }
    rng = np.random.default_rng(seed)
    for b in range(int(n_permutations)):
        perm = shots.draw(rng)
        flat = flat_anomaly(shots, ANOMALY_DEFINITIONS[anomaly], perm)
        perm_chance_z = anomaly_at(flat, chance_index)["z"]
        for item in chance_results:
            spec = item["spec"]
            outcome = fit_model(
                chance_panel["model_panel"], chance_panel["model_panel"].materialize(perm),
                perm_chance_z, spec, offset=offsets if spec.family == "poisson" else None,
            )
            if outcome["status"] == "ok":
                draws[item["name"]][b] = outcome["statistic"]
        for item in choice_results:
            perm_z = anomaly_at(flat, item["index"])["z"]
            estimate = _fit_choice_model(
                item["panel"], perm_z, include_tracking=item["tracking"]
            )
            if estimate["status"] == "ok":
                draws[item["name"]][b] = estimate["statistic"]
                choice_draw_counts[item["name"]][b] = estimate["n_choice_sets"]

    rows = []
    for item in chance_results + choice_results:
        observed = item["observed"]
        name = item["name"]
        stat = observed["statistic"]
        summary = summarize_null(stat, draws[name])
        if summary["n_permutations"] < 2:
            raise RuntimeError(f"Model {name!r} produced fewer than two valid permutation fits.")
        null_mean, null_sd = summary["null_mean"], summary["null_sd"]
        corrected = stat - null_mean
        family = (
            item["spec"].family if "spec" in item else "conditional_logit"
        )
        comparison = (
            "chance-start hotness" if "spec" in item
            else "pass-release hotness"
        )
        row = {
            "model": name,
            "family": family,
            "comparison": comparison,
            "status": observed.get("status", "ok"),
            "n_rows": observed.get("n", len(item.get("panel", []))),
            "n_choice_sets": observed.get("n_choice_sets", np.nan),
            "estimate_log_scale": stat,
            "null_mean": null_mean,
            "bias_corrected_log_scale": corrected,
            "null_sd": null_sd,
            "ci95_low_log_scale": corrected - 1.959963984540054 * null_sd,
            "ci95_high_log_scale": corrected + 1.959963984540054 * null_sd,
            "ratio_per_sd": float(np.exp(corrected)),
            "ratio_ci95_low": float(np.exp(corrected - 1.959963984540054 * null_sd)),
            "ratio_ci95_high": float(np.exp(corrected + 1.959963984540054 * null_sd)),
            "p_value_permutation": summary["empirical_p_value_rank_based"],
            "p_value_two_sided": summary["empirical_p_value_two_sided"],
            "n_permutations": summary["n_permutations"],
            "observed_cluster_robust_se": observed.get("cluster_robust_se", np.nan),
        }
        if name in choice_draw_counts:
            valid_counts = choice_draw_counts[name][np.isfinite(draws[name])]
            row["choice_sets_min_null"] = int(valid_counts.min())
            row["choice_sets_mean_null"] = float(valid_counts.mean())
        if observed.get("status", "ok") != "ok":
            row["status"] = observed["status"]
        rows.append(row)
    return pd.DataFrame(rows)


def run_pass_access_analysis(
    output_dir: str | os.PathLike = DEFAULT_OUTPUT_DIR,
    hotness: pd.DataFrame | str | os.PathLike | None = None,
    tracking_dir: str | None = None,
    events_dir: str | None = None,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    anomaly: str = "q",
) -> dict[str, str]:
    """Load only local pipeline data, run the gravity stage and write its outputs."""
    if anomaly not in ANOMALY_DEFINITIONS:
        raise ValueError(f"Unknown anomaly {anomaly!r}; expected one of {tuple(ANOMALY_DEFINITIONS)}.")
    if hotness is None or isinstance(hotness, (str, os.PathLike)):
        from scenarios.shots import HOTNESS_HOTNESS_CSV

        hotness_data = pd.read_csv(HOTNESS_HOTNESS_CSV if hotness is None else hotness, low_memory=False)
    else:
        hotness_data = hotness
    events_dir = events_dir or MATCHES_DIR
    events = load_game_events(hotness_data["gameId"].unique().tolist(), events_dir)
    canonical = load_canonicalization(events_dir)
    shots = load_shot_table(hotness_data)
    tracking_files = discover_tracking_files(tracking_dir)
    frames_by_game: dict[int, dict[int, dict]] = {}
    for game_id, game in events.items():
        if game_id not in tracking_files:
            raise FileNotFoundError(f"No local tracking payload found for game {game_id}.")
        needed = {
            int(record["startFrame"])
            for record in game["passes"]
            if completed_pass_receiver(record) is not None and not _missing(record.get("startFrame"))
        }
        frames_by_game[game_id] = _load_event_frames(tracking_files[game_id], needed)

    opportunity, choice_panel, coverage = build_pass_access_panels(
        events, shots, canonical, frames_by_game, anomaly
    )
    estimates = run_pass_access_inference(
        opportunity, choice_panel, shots, n_permutations, seed, anomaly
    )
    output_dir = os.fspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    files = {
        "opportunity_panel": "pass_access_opportunity_panel.csv",
        "choice_panel": "pass_access_choice_panel.csv",
        "coverage": "pass_access_coverage.csv",
        "estimates": "pass_access_estimates.csv",
        "report": "PASS_ACCESS_REPORT.md",
        "figure": "pass_access_effects.png",
    }
    opportunity.to_csv(os.path.join(output_dir, files["opportunity_panel"]), index=False)
    choice_panel.to_csv(os.path.join(output_dir, files["choice_panel"]), index=False)
    coverage.to_csv(os.path.join(output_dir, files["coverage"]), index=False)
    estimates.to_csv(os.path.join(output_dir, files["estimates"]), index=False)
    write_pass_access_report(
        os.path.join(output_dir, files["report"]), opportunity, choice_panel, coverage, estimates,
        n_permutations, seed, anomaly,
    )
    write_pass_access_figure(estimates, os.path.join(output_dir, files["figure"]))
    return {name: os.path.join(output_dir, filename) for name, filename in files.items()}


def write_pass_access_report(
    path: str | os.PathLike,
    opportunity: pd.DataFrame,
    choice_panel: pd.DataFrame,
    coverage: pd.DataFrame,
    estimates: pd.DataFrame,
    n_permutations: int,
    seed: int,
    anomaly: str,
) -> str:
    """Write a compact report with explicit scope and data limitations."""
    n_choice = int(choice_panel["choice_set_id"].nunique()) if not choice_panel.empty else 0
    hot_choice = _eligible_choice_sets(choice_panel, tracking=False)
    tracked_choice = _eligible_choice_sets(choice_panel, tracking=True)
    n_hot_choice = int(hot_choice["choice_set_id"].nunique()) if "choice_set_id" in hot_choice else 0
    n_tracked_choice = int(tracked_choice["choice_set_id"].nunique()) if "choice_set_id" in tracked_choice else 0
    total_receipts = int(opportunity["passes_received"].sum())
    any_rate = float((opportunity["passes_received"] > 0).mean()) if len(opportunity) else np.nan
    receiver_mismatches = int(coverage["receiver_not_in_roster"].sum())
    missing_tracking_frames = int(coverage["tracking_frames_missing"].sum())
    lines = [
        "# Pass-access analysis (Gravity stage)",
        "",
        f"- Hotness definition: `{anomaly}`; every exposure uses only shots strictly before its reference frame.",
        f"- Permutation draws: {n_permutations}; seed: {seed}.",
        f"- Opportunity panel: {len(opportunity):,} player-chances; {total_receipts:,} completed non-self pass receipts; "
        f"{any_rate:.1%} of player-chances have at least one receipt.",
        f"- Completed-pass receiver choice: {n_choice:,} choice sets after roster reconciliation; "
        f"{n_hot_choice:,} hotness-eligible sets; "
        f"{n_tracked_choice:,} with complete tracking covariates. "
        "Choice-set eligibility requires finite, strictly prior hotness for every candidate.",
        f"- QA: {receiver_mismatches:,} completed non-self passes had receivers outside the offensive "
        f"chance-player roster; {missing_tracking_frames:,} eligible pass frames were unavailable in tracking.",
        "",
        "## Estimates",
        "",
        "| Model | Rows / sets | Ratio per 1 SD hotness (permutation-corrected) | 95% null-based interval | Two-sided permutation p |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in estimates.iterrows():
        size = (
            f"{int(row['n_choice_sets']):,} sets" if pd.notna(row["n_choice_sets"])
            else f"{int(row['n_rows']):,} rows"
        )
        lines.append(
            f"| {row['model']} | {size} | {row['ratio_per_sd']:.3f} "
            f"| [{row['ratio_ci95_low']:.3f}, {row['ratio_ci95_high']:.3f}] "
            f"| {row['p_value_two_sided']:.4f} |"
        )
    lines += [
        "",
        "The chance-level models estimate the association between a player's hotness at chance start and "
        "completed pass receipts during that chance. The receiver-choice models condition on a completed "
        "pass and compare the recorded receiver with the other offensive players listed for that chance. "
        "Their ratios are conditional choice odds, not a model of intended targets.",
        "",
        "The tracking-adjusted receiver-choice model adds candidate-to-passer distance and the candidate's "
        "nearest-defender distance at pass release. Candidate/player-game fixed effects control stable "
        "differences in receiver propensity. The hotness-only model on the same tracking-complete sets "
        "provides the matched comparison. Continuous anomalies are used as-is; unlike tier analyses, no "
        "three-prior-shot threshold is imposed.",
        "",
        "This is observational. The pass data do not identify the intended receiver on incomplete or "
        "intercepted passes (`toReceiverId` identifies the interceptor). Consequently, these estimates "
        "cannot establish that hotness causes teammates to target a player, nor do they include all pass "
        "attempts in receiver-choice models.",
        "",
        "Coverage by game is available in `pass_access_coverage.csv`; the complete row-level inputs and "
        "candidate choice sets are saved beside this report.",
        "",
    ]
    path = os.fspath(path)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    return path


def write_pass_access_figure(estimates: pd.DataFrame, path: str | os.PathLike) -> str:
    """Plot permutation-corrected ratios and null intervals."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = estimates[estimates["status"] == "ok"].reset_index(drop=True)
    fig, axis = plt.subplots(figsize=(9, max(3.2, 0.65 * len(table) + 1.2)))
    if table.empty:
        axis.text(0.5, 0.5, "No estimable models", ha="center", va="center")
        axis.set_axis_off()
    else:
        estimate = table["ratio_per_sd"].to_numpy(float)
        lower = table["ratio_ci95_low"].to_numpy(float)
        upper = table["ratio_ci95_high"].to_numpy(float)
        y = np.arange(len(table))
        axis.errorbar(
            estimate, y, xerr=np.vstack([estimate - lower, upper - estimate]),
            fmt="o", color="#3B6FB6", ecolor="#8FAAD1", capsize=3,
        )
        axis.axvline(1.0, color="black", linewidth=0.8)
        axis.set_yticks(y, table["model"].astype(str))
        axis.invert_yaxis()
        axis.set_xlabel("Ratio per 1 SD hotness (permutation-corrected)")
        axis.set_title("Chance-level access and completed-pass receiver choice")
        axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def _make_chance_model_panel(opportunity: pd.DataFrame, shots: ShotTable) -> dict[str, Any]:
    frame = opportunity.copy().reset_index(drop=True)
    if frame.empty:
        raise ValueError("The opportunity panel is empty.")
    frame["exposure_seconds"] = np.maximum(
        (frame["chance_endFrame"].to_numpy(float) - frame["reference_frame"].to_numpy(float)) / 25.0,
        1.0 / 25.0,
    )
    absorb = pd.factorize(frame["canonical_player_id"], sort=True)[0]
    cluster = pd.factorize(
        pd.MultiIndex.from_frame(frame[["gameId", "canonical_player_id"]]), sort=True
    )[0]
    fixed = {
        "any_pass_received": (frame["passes_received"].to_numpy(float) > 0).astype(float),
        "passes_received": frame["passes_received"].to_numpy(float),
        "minutesPlayedBefore": pd.to_numeric(frame["minutesPlayedBefore"], errors="coerce").to_numpy(float),
        "log_exposure": np.log(frame["exposure_seconds"].to_numpy(float)),
    }
    factors = {
        column: pd.factorize(frame[column].fillna("__missing__").astype(str), sort=True)[0]
        for column in ("gameId", "period", "chance_startType")
    }
    panel = Panel(
        name="pass_access_opportunity",
        shots=shots,
        group=frame["group"].to_numpy(dtype=np.int64),
        k=frame["k"].to_numpy(dtype=np.int64),
        absorb=absorb,
        cluster=cluster,
        fixed=fixed,
        factors=factors,
    )
    return {"frame": frame, "model_panel": panel}


def _eligible_choice_sets(panel: pd.DataFrame, tracking: bool) -> pd.DataFrame:
    if panel.empty:
        return panel.copy()
    required = ["z", "minutesPlayedBefore"]
    if tracking:
        required += list(TRACKING_FEATURES)
    working = panel.copy()
    valid_row = np.isfinite(pd.to_numeric(working["z"], errors="coerce"))
    for column in required[1:]:
        valid_row &= np.isfinite(pd.to_numeric(working[column], errors="coerce"))
    working["_valid_row"] = valid_row
    sets = working.groupby("choice_set_id", sort=False)["_valid_row"].all()
    valid_ids = sets[sets].index
    return working[working["choice_set_id"].isin(valid_ids)].drop(columns="_valid_row").reset_index(drop=True)


def _fit_choice_model(
    panel: pd.DataFrame,
    z: np.ndarray,
    include_tracking: bool = False,
) -> dict[str, Any]:
    if len(panel) != len(z):
        raise ValueError("Choice-set hotness must align with its candidate rows.")
    if panel.empty:
        raise ValueError("Cannot fit receiver choice without candidate rows.")
    z = np.asarray(z, dtype=float)
    finite = np.isfinite(z)
    if not finite.all():
        valid_sets = (
            pd.DataFrame({
                "choice_set_id": panel["choice_set_id"].to_numpy(),
                "finite": finite,
            })
            .groupby("choice_set_id", sort=False)["finite"]
            .all()
        )
        valid_ids = valid_sets[valid_sets].index
        keep = panel["choice_set_id"].isin(valid_ids).to_numpy()
        panel = panel.iloc[np.flatnonzero(keep)].reset_index(drop=True)
        z = z[keep]
    if panel.empty or panel["choice_set_id"].nunique() < 2:
        return {
            "status": "insufficient_choice_sets",
            "statistic": np.nan,
            "n": int(len(panel)),
            "n_choice_sets": int(panel["choice_set_id"].nunique()) if not panel.empty else 0,
            "converged": False,
        }
    order = np.argsort(panel["choice_set_id"].astype(str).to_numpy(), kind="stable")
    data = panel.iloc[order].reset_index(drop=True)
    z = np.asarray(z, dtype=float)[order]
    feature_names = ["hotness_z", "minutesPlayedBefore"]
    if include_tracking:
        feature_names.extend(TRACKING_FEATURES)
    continuous = [z]
    for name in feature_names[1:]:
        values = pd.to_numeric(data[name], errors="coerce").to_numpy(float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Choice-set feature {name!r} contains non-finite values.")
        continuous.append(values)
    standardized = []
    for values in continuous:
        sd = float(values.std())
        if sd <= 0:
            raise ValueError(f"Choice-set feature has no variation: {feature_names[len(standardized)]}.")
        standardized.append((values - values.mean()) / sd)

    group_codes = pd.factorize(data["choice_set_id"], sort=True)[0]
    group_starts = np.flatnonzero(np.r_[True, group_codes[1:] != group_codes[:-1]])
    selected = data["chosen"].to_numpy(float)
    sizes = np.bincount(group_codes)
    selected_counts = np.bincount(group_codes, weights=selected)
    if np.any(sizes < 2) or not np.all(selected_counts == 1):
        raise ValueError("Each receiver-choice set must have at least two alternatives and one selected row.")

    player_codes = pd.factorize(data["player_game_id"], sort=True)[0]
    player_levels = int(player_codes.max()) + 1
    player_effects = np.eye(player_levels, dtype=float)[player_codes][:, 1:]
    design = np.column_stack([*standardized, player_effects])
    penalty = np.full(design.shape[1], 0.01)
    penalty[:len(standardized)] = 1e-4

    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        scores = design @ beta
        maxima = np.maximum.reduceat(scores, group_starts)
        exp_scores = np.exp(scores - maxima[group_codes])
        denominators = np.bincount(group_codes, weights=exp_scores, minlength=len(group_starts))
        probabilities = exp_scores / denominators[group_codes]
        loss = float(np.sum(maxima + np.log(denominators)) - np.dot(scores, selected))
        loss += 0.5 * float(np.dot(penalty, beta * beta))
        gradient = design.T @ (probabilities - selected) + penalty * beta
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-9, "gtol": 1e-6},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"Conditional receiver-choice fit failed: {result.message}")
    return {
        "status": "ok",
        "statistic": float(result.x[0]),
        "n": int(len(data)),
        "n_choice_sets": int(len(group_starts)),
        "converged": bool(result.success),
    }


def _flat_index(panel: pd.DataFrame, shots: ShotTable) -> np.ndarray:
    group = panel["group"].to_numpy(dtype=np.int64)
    k = panel["k"].to_numpy(dtype=np.int64)
    flat = np.full(len(panel), -1, dtype=np.int64)
    valid = group >= 0
    flat[valid] = shots.offsets[group[valid]] + k[valid]
    return flat


def _is_true(value: Any) -> bool:
    if _missing(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1"):
            return True
        if text in ("false", "0"):
            return False
    raise ValueError(f"Cannot read offensive roster flag {value!r} as a boolean.")


def _missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _float_or_nan(value: Any) -> float:
    return np.nan if _missing(value) else float(value)


def _xy(player: Mapping[str, Any] | None) -> np.ndarray | None:
    if player is None or "xyz" not in player or len(player["xyz"]) < 2:
        return None
    xy = np.asarray(player["xyz"][:2], dtype=float)
    return xy if np.all(np.isfinite(xy)) else None

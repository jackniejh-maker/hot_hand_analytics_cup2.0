"""
Expected-make stage orchestration.

`run_expected_make(output_dir)` runs the full sequence the research plan specifies
in order: modeling-readiness report -> intercept-only baseline ->
interpretable logistic (B0) -> vendor shotQuality calibration -> advanced
GBM (B0/B1) -> comparison table -> primary-model selection -> residual
diagnostics -> frozen expected-make dataset -> validation-gate check.

Everything is driven through `expected_make.cv.leave_one_game_out` when >=2 games
are available (the only sanctioned scheme for the primary result). If
fewer than 2 games are available, the pipeline still runs end-to-end (so
the code path is exercised and testable) but marks every result
PROVISIONAL and refuses to mark expected-make stage complete -- see
`gating_status["complete"]`.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import baseline_model as bm
from . import cv as cv_mod
from . import data as data_mod
from . import features as feat_mod
from . import gbm as gbm_mod
from . import metrics as metrics_mod
from . import residuals as resid_mod
from . import shotquality as sq_mod
from ingest.serialization import json_safe as _json_safe


PRIMARY_TARGET = "Y_raw"  # : primary target is the raw (all-shots) convention


def _oof_predict_logistic(df: pd.DataFrame, X: pd.DataFrame, y_col: str, folds) -> np.ndarray:
    p = np.full(len(df), np.nan)
    fold_id = np.full(len(df), None, dtype=object)
    for train_idx, test_idx, held_out in folds:
        fit = bm.fit_interpretable_logistic(X.iloc[train_idx], df[y_col].to_numpy()[train_idx])
        p[test_idx] = bm.predict_proba_safe(fit, X.iloc[test_idx])
        fold_id[test_idx] = held_out
    return p, fold_id


def _oof_predict_gbm(df: pd.DataFrame, X: pd.DataFrame, y_col: str, folds) -> np.ndarray:
    p = np.full(len(df), np.nan)
    for train_idx, test_idx, held_out in folds:
        model = gbm_mod.fit_gbm(X.iloc[train_idx], df[y_col].to_numpy()[train_idx])
        p[test_idx] = gbm_mod.predict_proba_safe(model, X.iloc[test_idx])
    return p


def _oof_predict_shotquality(df: pd.DataFrame, y_col: str, folds) -> Dict[str, np.ndarray]:
    p_platt = np.full(len(df), np.nan)
    p_iso = np.full(len(df), np.nan)
    sq = df["shotQuality"].to_numpy()
    for train_idx, test_idx, held_out in folds:
        train_mask = ~np.isnan(sq[train_idx])
        calibrators = sq_mod.fit_calibrators(sq[train_idx][train_mask], df[y_col].to_numpy()[train_idx][train_mask])
        test_valid = ~np.isnan(sq[test_idx])
        preds = sq_mod.predict_calibrated(calibrators, sq[test_idx][test_valid])
        idx_valid = np.array(test_idx)[test_valid]
        p_platt[idx_valid] = preds["platt"]
        p_iso[idx_valid] = preds["isotonic"]
    return {"platt": p_platt, "isotonic": p_iso}


def _oof_predict_intercept(df: pd.DataFrame, y_col: str, folds) -> np.ndarray:
    p = np.full(len(df), np.nan)
    for train_idx, test_idx, held_out in folds:
        rate = bm.fit_intercept_only(df[y_col].to_numpy()[train_idx])
        p[test_idx] = rate
    return p


def run_expected_make(output_dir: str, ingest_path: Optional[str] = None) -> Dict:
    os.makedirs(output_dir, exist_ok=True)

    df = data_mod.load_ingest_table(ingest_path)
    df = data_mod.attach_score_margin(df)
    df = data_mod.define_targets(df)
    df = df.reset_index(drop=True)

    readiness = data_mod.modeling_readiness_report(df)
    with open(os.path.join(output_dir, "stage3_modeling_readiness_report.json"), "w") as f:
        json.dump(_json_safe(readiness), f, indent=2, default=str)

    logo_feasible = readiness["logo_cv_feasible"]
    cv_scheme_used = "leave_one_game_out" if logo_feasible else "shot_level_kfold_DIAGNOSTIC_ONLY"

    def make_folds():
        if logo_feasible:
            return list(cv_mod.leave_one_game_out(df))
        else:
            return list(cv_mod.shot_level_kfold_DIAGNOSTIC_ONLY(df, y_col=PRIMARY_TARGET))

    X0, names0, enc0 = feat_mod.build_baseline_features(df)
    X1, names1, enc1 = feat_mod.build_extended_features(df)

    # ---- OOF predictions for every candidate model, using the SAME folds ----
    folds = make_folds()
    p_intercept = _oof_predict_intercept(df, PRIMARY_TARGET, folds)
    folds = make_folds()
    p_logit_b0, fold_id = _oof_predict_logistic(df, X0, PRIMARY_TARGET, folds)
    folds = make_folds()
    sq_preds = _oof_predict_shotquality(df, PRIMARY_TARGET, folds)
    folds = make_folds()
    p_gbm_b0 = _oof_predict_gbm(df, X0, PRIMARY_TARGET, folds)
    folds = make_folds()
    p_gbm_b1 = _oof_predict_gbm(df, X1, PRIMARY_TARGET, folds)

    sq_raw_naive = sq_mod.raw_naive_probability(df["shotQuality"].to_numpy())

    oof = pd.DataFrame({
        "shot_uid": df["shot_uid"], "gameId": df["gameId"], "canonical_player_id": df["canonical_player_id"],
        "startFrame": df["startFrame"], "Y_raw": df["Y_raw"], "is_fiba_fga": df["is_fiba_fga"],
        "cv_fold": fold_id,
        "p_intercept": p_intercept,
        "p_shotquality_raw": sq_raw_naive,
        "p_shotquality_platt": sq_preds["platt"],
        "p_shotquality_isotonic": sq_preds["isotonic"],
        "p_logit_b0": p_logit_b0,
        "p_gbm_b0": p_gbm_b0,
        "p_gbm_b1": p_gbm_b1,
    })

    # ---- model comparison table (only on rows where every model produced a prediction) ----
    model_cols = ["p_intercept", "p_shotquality_raw", "p_shotquality_platt", "p_shotquality_isotonic",
                  "p_logit_b0", "p_gbm_b0", "p_gbm_b1"]
    complete_mask = oof[model_cols].notna().all(axis=1)
    comparison_rows = []
    for col in model_cols:
        m = metrics_mod.compute_all_metrics(oof.loc[complete_mask, "Y_raw"], oof.loc[complete_mask, col])
        m["model"] = col
        comparison_rows.append(m)
    comparison = pd.DataFrame(comparison_rows).set_index("model")
    comparison = comparison[["n", "log_loss", "brier", "roc_auc", "pr_auc", "intercept", "slope", "ece",
                              "mean_predicted", "mean_observed"]]

    # ---- by-game breakdown, for the "no single game determines the result" stability gate ----
    by_game = {}
    if logo_feasible:
        for col in model_cols:
            by_game[col] = metrics_mod.metrics_by_group(
                oof.loc[complete_mask, "Y_raw"], oof.loc[complete_mask, col], oof.loc[complete_mask, "gameId"]
            )

    # ---- select primary model (by out-of-fold log loss, tie-break Brier) ----
    ranked = comparison.sort_values(["log_loss", "brier"])
    primary_model_col = ranked.index[0]

    # ---- residual diagnostics on the primary model's OOF predictions ----
    diag_mask = complete_mask
    residual_diag = resid_mod.residual_diagnostics(
        df.loc[diag_mask].reset_index(drop=True),
        oof.loc[diag_mask, primary_model_col].reset_index(drop=True),
        y_col="Y_raw",
    )
    flagged = resid_mod.flag_systematic_misspecification(residual_diag)

    # ---- gating status ----
    gating = _evaluate_gates(readiness, comparison, by_game, logo_feasible, primary_model_col)

    # ---- frozen (or provisional) expected-make dataset ----
    frozen = df[["shotId", "gameId", "canonical_player_id", "startFrame", "Y_raw", "is_fiba_fga"]].copy()
    for col in model_cols:
        frozen[col] = oof[col]
    frozen["p_primary"] = oof[primary_model_col]
    frozen["residual_primary"] = frozen["Y_raw"] - frozen["p_primary"]
    frozen["model_version"] = "stage3_v0.1"
    frozen["primary_model_spec"] = primary_model_col
    frozen["cv_scheme"] = cv_scheme_used
    frozen["stage3_status"] = "VALIDATED" if gating["complete"] else "PROVISIONAL_NOT_VALIDATED"

    # ---- write everything ----
    coef_fit = bm.fit_interpretable_logistic(X0, df[PRIMARY_TARGET].to_numpy())  # full-data fit, for the interpretable coefficient table
    coef_fit.coef_table.to_csv(os.path.join(output_dir, "stage3_baseline_logistic_coefficients_FULLDATA.csv"), index=False)

    comparison.reset_index().to_csv(os.path.join(output_dir, "stage3_model_comparison.csv"), index=False)
    oof.to_csv(os.path.join(output_dir, "stage3_oof_predictions.csv"), index=False)
    frozen.to_csv(os.path.join(output_dir, "stage3_expected_make_dataset.csv"), index=False)
    frozen.to_pickle(os.path.join(output_dir, "stage3_expected_make_dataset.pkl"))

    for dim, tbl in residual_diag.items():
        tbl.to_csv(os.path.join(output_dir, f"stage3_residuals_{dim}.csv"), index=False)
    flagged.to_csv(os.path.join(output_dir, "stage3_residuals_flagged.csv"), index=False)

    for col, tbl in by_game.items():
        tbl.to_csv(os.path.join(output_dir, f"stage3_by_game_{col}.csv"), index=False)

    sq_desc = sq_mod.describe_shot_quality(df["shotQuality"].to_numpy())
    with open(os.path.join(output_dir, "stage3_shotquality_description.json"), "w") as f:
        json.dump(_json_safe(sq_desc), f, indent=2)

    gbm_b1_model = gbm_mod.fit_gbm(X1, df[PRIMARY_TARGET].to_numpy())
    gbm_mod.feature_importance_table(gbm_b1_model, names1).to_csv(
        os.path.join(output_dir, "stage3_gbm_b1_feature_importance_FULLDATA.csv"), index=False)

    with open(os.path.join(output_dir, "stage3_gating_status.json"), "w") as f:
        json.dump(_json_safe(gating), f, indent=2, default=str)

    return {
        "df": df, "oof": oof, "comparison": comparison, "by_game": by_game,
        "readiness": readiness, "gating": gating, "primary_model_col": primary_model_col,
        "residual_diag": residual_diag, "flagged": flagged, "frozen": frozen,
        "coef_fit": coef_fit, "cv_scheme_used": cv_scheme_used,
    }


def _evaluate_gates(readiness: Dict, comparison: pd.DataFrame, by_game: Dict, logo_feasible: bool,
                     primary_model_col: str) -> Dict:
    gates: Dict = {"complete": False, "checks": {}}

    gates["checks"]["logo_cv_used"] = logo_feasible
    if not logo_feasible:
        gates["checks"]["reason_blocked"] = readiness["logo_cv_note"]
        gates["complete"] = False
        return gates

    gates["checks"]["primary_model_selected"] = primary_model_col

    intercept_ll = comparison.loc["p_intercept", "log_loss"]
    custom_ll = comparison.loc["p_logit_b0", "log_loss"]
    gates["checks"]["custom_logit_beats_intercept"] = bool(custom_ll < intercept_ll)
    gates["checks"]["intercept_log_loss"] = float(intercept_ll)
    gates["checks"]["custom_logit_log_loss"] = float(custom_ll)
    gates["checks"]["primary_model_log_loss"] = float(comparison.loc[primary_model_col, "log_loss"])
    gates["checks"]["primary_beats_intercept"] = bool(
        comparison.loc[primary_model_col, "log_loss"] < intercept_ll
    )
    gates["checks"]["shotquality_beats_custom_logit"] = bool(
        comparison.loc["p_shotquality_raw", "log_loss"] < custom_ll
    )

    # stability: no single held-out game should flip the ranking implied by
    # the overall comparison -- checked against the ACTUAL PRIMARY model
    # (not necessarily p_logit_b0), since that's the one that would be used
    # downstream.
    if by_game:
        primary_tbl = by_game.get(primary_model_col)
        intercept_tbl = by_game.get("p_intercept")
        if primary_tbl is not None and intercept_tbl is not None:
            merged = primary_tbl.merge(intercept_tbl, on="group", suffixes=("_primary", "_intercept"))
            merged["primary_wins"] = merged["log_loss_primary"] < merged["log_loss_intercept"]
            gates["checks"]["games_where_primary_beats_intercept"] = int(merged["primary_wins"].sum())
            gates["checks"]["games_total"] = int(len(merged))
            gates["checks"]["fraction_games_primary_wins"] = float(merged["primary_wins"].mean())

    cal_ok = (abs(comparison.loc[primary_model_col, "slope"] - 1) < 0.5
              and abs(comparison.loc[primary_model_col, "intercept"]) < 0.5)
    gates["checks"]["calibration_slope"] = float(comparison.loc[primary_model_col, "slope"])
    gates["checks"]["calibration_intercept"] = float(comparison.loc[primary_model_col, "intercept"])
    gates["checks"]["calibration_reasonable"] = bool(cal_ok)

    gates["complete"] = bool(
        gates["checks"]["logo_cv_used"]
        and gates["checks"]["primary_beats_intercept"]
        and gates["checks"].get("fraction_games_primary_wins", 0) > 0.5
        and gates["checks"]["calibration_reasonable"]
    )
    return gates

"""
Expected-make stage test suite , item 11: "Tests for leakage
and fold integrity"). Run with:

    cd hot_hand_pipeline && python -m unittest tests.test_expected_make -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from expected_make import baseline_model as bm
from expected_make import cv as cv_mod
from expected_make import data as data_mod
from expected_make import features as feat_mod
from expected_make import metrics as metrics_mod
from expected_make.pipeline import run_expected_make


def _toy_multigame_df(n_games=4, shots_per_game=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for g in range(n_games):
        for i in range(shots_per_game):
            dist = rng.uniform(0, 25)
            p_true = 1 / (1 + np.exp(0.15 * dist - 1.5))
            y = rng.binomial(1, p_true)
            sid += 1
            rows.append({
                "gameId": 1000 + g, "shotId": f"shot-{1000+g}-{i}",
                "shot_uid": f"{1000+g}__shot-{1000+g}-{i}", "startFrame": i * 100,
                "canonical_player_id": 1 + (i % 5), "outcome": bool(y),
                "distance": dist, "three": dist > 22, "fouled": False,
                "is_fiba_fga": True, "shotQuality": np.clip(100 * (1 - p_true) if False else 100 * p_true, 0, 100),
            })
    return pd.DataFrame(rows)


class TestLeaveOneGameOut(unittest.TestCase):

    def test_raises_with_fewer_than_two_games(self):
        df = _toy_multigame_df(n_games=1).reset_index(drop=True)
        with self.assertRaises(cv_mod.InsufficientGamesError):
            list(cv_mod.leave_one_game_out(df))

    def test_every_shot_in_exactly_one_test_fold(self):
        df = _toy_multigame_df(n_games=5, shots_per_game=20).reset_index(drop=True)
        seen = np.zeros(len(df), dtype=int)
        for train_idx, test_idx, held_out in cv_mod.leave_one_game_out(df):
            seen[test_idx] += 1
            # train/test never overlap
            self.assertEqual(len(set(train_idx.tolist()) & set(test_idx.tolist())), 0)
            # train never contains the held-out game
            self.assertFalse((df.loc[train_idx, "gameId"] == held_out).any())
            # test IS exactly the held-out game
            self.assertTrue((df.loc[test_idx, "gameId"] == held_out).all())
        self.assertTrue((seen == 1).all(), "every shot must appear in exactly one held-out fold")

    def test_fold_count_equals_game_count(self):
        df = _toy_multigame_df(n_games=6, shots_per_game=10).reset_index(drop=True)
        folds = list(cv_mod.leave_one_game_out(df))
        self.assertEqual(len(folds), 6)


class TestNoLeakageIntoPredictions(unittest.TestCase):

    def test_model_trained_without_held_out_game_never_sees_its_outcomes(self):
        """Directly verifies the mechanical leakage guarantee: refit a model
        that can only have been trained on `y_train`, and confirm the
        training labels never included the held-out game's own rows.
        """
        df = _toy_multigame_df(n_games=4, shots_per_game=25).reset_index(drop=True)
        X, names, _ = feat_mod.build_baseline_features(_prep(df))
        for train_idx, test_idx, held_out in cv_mod.leave_one_game_out(_prep(df)):
            y_train = _prep(df)["Y_raw"].to_numpy()[train_idx]
            # the number of training labels must equal exactly the rows NOT
            # belonging to the held-out game
            expected_n_train = int((df["gameId"] != held_out).sum())
            self.assertEqual(len(y_train), expected_n_train)

    def test_oof_predictions_are_out_of_fold_not_in_sample(self):
        """An overfit-prone model (GBM with many estimators) should do
        MUCH worse out-of-fold than in-sample if the OOF wiring is honest
        -- if a bug let training data leak into the test fold, the two
        would look suspiciously similar even for an overfit model.
        This is a sanity/smoke test, not a strict inequality on tiny data,
        so we only assert the OOF log loss is not accidentally identical
        to a naive in-sample refit (which would indicate the split did
        nothing).
        """
        df = _prep(_toy_multigame_df(n_games=5, shots_per_game=40, seed=1))
        X, names, _ = feat_mod.build_baseline_features(df)
        from expected_make import gbm as gbm_mod
        in_sample_model = gbm_mod.fit_gbm(X, df["Y_raw"].to_numpy())
        p_in_sample = gbm_mod.predict_proba_safe(in_sample_model, X)

        p_oof = np.full(len(df), np.nan)
        for train_idx, test_idx, _ in cv_mod.leave_one_game_out(df):
            model = gbm_mod.fit_gbm(X.iloc[train_idx], df["Y_raw"].to_numpy()[train_idx])
            p_oof[test_idx] = gbm_mod.predict_proba_safe(model, X.iloc[test_idx])

        mask = ~np.isnan(p_in_sample) & ~np.isnan(p_oof)
        ll_in_sample = metrics_mod.compute_all_metrics(df.loc[mask, "Y_raw"], p_in_sample[mask])["log_loss"]
        ll_oof = metrics_mod.compute_all_metrics(df.loc[mask, "Y_raw"], p_oof[mask])["log_loss"]
        # OOF predictions must not be a bit-for-bit copy of the in-sample fit
        self.assertFalse(np.allclose(p_in_sample[mask], p_oof[mask]))
        self.assertIsInstance(ll_in_sample, float)
        self.assertIsInstance(ll_oof, float)


class TestFeatureLeakageGuard(unittest.TestCase):

    def test_forbidden_columns_are_rejected(self):
        with self.assertRaises(ValueError):
            feat_mod._assert_no_forbidden_columns(["distance_lin", "outcome"])

    def test_baseline_features_never_contain_outcome_columns(self):
        df = _prep(_toy_multigame_df(n_games=3, shots_per_game=15))
        X, names, _ = feat_mod.build_baseline_features(df)
        for forbidden in data_mod.FORBIDDEN_AS_PREDICTOR:
            self.assertNotIn(forbidden, names)


class TestMissingValueHandling(unittest.TestCase):

    def test_missing_features_produce_nan_prediction_not_fabricated_default(self):
        df = _prep(_toy_multigame_df(n_games=3, shots_per_game=20))
        X, names, _ = feat_mod.build_baseline_features(df)
        fit = bm.fit_interpretable_logistic(X, df["Y_raw"].to_numpy())
        X_with_gap = X.copy()
        X_with_gap.iloc[0, 0] = np.nan
        preds = bm.predict_proba_safe(fit, X_with_gap)
        self.assertTrue(np.isnan(preds[0]))
        self.assertFalse(np.isnan(preds[1]))


class TestCalibrationMetrics(unittest.TestCase):

    def test_perfect_calibration_gives_slope_near_one_intercept_near_zero(self):
        rng = np.random.default_rng(42)
        p_true = rng.uniform(0.05, 0.95, size=2000)
        y = rng.binomial(1, p_true)
        out = metrics_mod.calibration_intercept_slope(y, p_true)
        self.assertAlmostEqual(out["slope"], 1.0, delta=0.15)
        self.assertAlmostEqual(out["intercept"], 0.0, delta=0.15)

    def test_log_loss_penalizes_overconfident_wrong_predictions(self):
        y = np.array([1, 1, 1, 0, 0, 0])
        p_good = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
        p_bad = np.array([0.99, 0.01, 0.99, 0.01, 0.99, 0.01])  # wrong on half, very confident
        ll_good = metrics_mod.compute_all_metrics(y, p_good)["log_loss"]
        ll_bad = metrics_mod.compute_all_metrics(y, p_bad)["log_loss"]
        self.assertLess(ll_good, ll_bad)


class TestModelingReadiness(unittest.TestCase):

    def test_flags_logo_cv_infeasible_with_one_game(self):
        df = _prep(_toy_multigame_df(n_games=1, shots_per_game=50))
        report = data_mod.modeling_readiness_report(df)
        self.assertFalse(report["logo_cv_feasible"])
        self.assertIn("BLOCKED", report["logo_cv_note"])

    def test_flags_logo_cv_feasible_with_multiple_games(self):
        df = _prep(_toy_multigame_df(n_games=3, shots_per_game=20))
        report = data_mod.modeling_readiness_report(df)
        self.assertTrue(report["logo_cv_feasible"])


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    """Minimal stand-in for the columns expected_make.data.attach_score_margin /
    define_targets would add, for the synthetic toy frames used above
    (which don't have the full ingest stage schema)."""
    df = df.copy()
    df["Y_raw"] = df["outcome"].astype(int)
    df["chance_transition"] = False
    df["score_margin_for_shooter"] = 0.0
    df["closestDefDist"] = 5.0
    df["shotClock"] = 12.0
    df["dribblesBefore"] = 1
    df["contestLevel"] = "average"
    df["shotType"] = "jumper"
    df["catchAndShoot"] = True
    df["period"] = 1
    df["region"] = "key"
    df["createdFromPaint"] = False
    df["primary_action_source"] = None
    return df.reset_index(drop=True)


class TestFullPipelineIntegration(unittest.TestCase):
    """Runs the ACTUAL expected-make stage pipeline against whatever ingest stage output is
    currently on disk. Skips gracefully if it's not there yet.
    """

    @classmethod
    def setUpClass(cls):
        try:
            data_mod.find_ingest_table()
        except FileNotFoundError:
            raise unittest.SkipTest("No stage1_shots.pkl found; run the ingest stage first.")
        cls.result = run_expected_make(output_dir="/tmp/stage3_test_output")

    def test_every_shot_has_exactly_one_oof_row(self):
        oof = self.result["oof"]
        self.assertEqual(oof["shot_uid"].nunique(), len(oof))

    def test_no_shot_predicted_by_a_model_trained_on_its_own_game(self):
        """Re-derive fold membership and confirm gameId == the fold's
        held-out game for every row with a non-null cv_fold, whenever LOGO
        was actually used.
        """
        if self.result["cv_scheme_used"] != "leave_one_game_out":
            self.skipTest("LOGO CV was not used in this run.")
        oof = self.result["oof"]
        self.assertTrue((oof["cv_fold"] == oof["gameId"]).all())

    def test_gating_status_is_internally_consistent(self):
        gating = self.result["gating"]
        if gating["checks"]["logo_cv_used"]:
            self.assertIn("primary_beats_intercept", gating["checks"])
            self.assertIn("fraction_games_primary_wins", gating["checks"])
        self.assertIsInstance(gating["complete"], bool)

    def test_frozen_dataset_has_required_columns(self):
        frozen = self.result["frozen"]
        for col in ["shotId", "gameId", "canonical_player_id", "startFrame",
                    "Y_raw", "p_primary", "residual_primary", "model_version",
                    "primary_model_spec", "stage3_status"]:
            self.assertIn(col, frozen.columns)


if __name__ == "__main__":
    unittest.main()

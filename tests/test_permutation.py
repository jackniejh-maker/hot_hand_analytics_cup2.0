"""Tests for the permutation stage: exposures, GLM engine, permutation inference, tracking context.

The earlier tests only checked plumbing. These check the properties that
matter for validity: exposures equal hotness stage's, the sandwich uses the right
penalty, the permutation null reproduces the estimator's bias, and tracking
rows never see their own shot.
"""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from permutation.analysis import (
    OUTCOME_FAMILY,
    assigned_defender_changed,
    build_shot_panel,
    prepare_permutation_data,
    shot_model_specs,
)
from permutation.exposures import HOTNESS_MEASURES, as_of_exposures, exposures_for_groups, shot_row_exposures
from permutation.figures import (
    CONTINUOUS_OUTCOMES,
    RATIO_OUTCOMES,
    create_permutation_tracking_figure,
)
from permutation.glm import fit_absorbed_glm
from permutation.permutation import ModelSpec, Panel, ShotTable, add_bh, fit_model, run_permutation_inference
from permutation.tracking import (
    _find_dynamic_events_path,
    _nearest_defender_distance,
    attach_shot_context,
    discover_tracking_files,
    quarter_third,
)

HOTNESS_PATH = os.path.join("output/hotness", "stage4_hotness_dataset.csv")


def _sample_data(seed=0):
    """Two games x eight players x eight shots with every column permutation stage reads."""
    rng = np.random.default_rng(seed)
    rows = []
    for game in [1, 2]:
        for player in range(8):
            outcomes = [0, 1, 1, 0, 1, 0, 1, 1]
            for i, y in enumerate(outcomes):
                p = 0.7 - i * 0.03
                rows.append({
                    "gameId": game,
                    "canonical_player_id": player,
                    "startFrame": i * 100 + player,
                    "shotId": f"{game}-{player}-{i}",
                    "possessionId": f"poss-{game}-{player}-{i}",
                    "Y_raw": y,
                    "residual_primary": y - p,
                    "player_prior_fg_pct": 0.4 + player * 0.02,
                    "closestDefDist": 3.0 + y * 0.7 + rng.normal(0, 0.3),
                    "contestLevel": ["plus", "open", "blocked", "average"][(i + player) % 4],
                    "contested": (i + player) % 4 != 1,
                    "catchAndShoot": i % 2 == 0,
                    "dribblesBefore": (i + player) % 4,
                    "releaseTime": 1.0 + (i % 4) * 0.3,
                    "distance": 5 + (i * 2) + rng.normal(0, 1),
                    "p_primary": p,
                    "matchupDefId": (player + i // 2) % 4,
                    "period": 1 + (i // 4),
                    "quarter_third": "opening" if i < 4 else "closing",
                    "shooter_minutesPlayedBefore": 2 + i * 0.1,
                    "shotClock": 18 - i,
                })
    d = pd.DataFrame(rows)
    d = d.sort_values(["gameId", "canonical_player_id", "startFrame"]).reset_index(drop=True)
    # exposure columns supplied the way hotness stage supplies them
    shots = ShotTable(d)
    flat = exposures_for_groups(shots.y, shots.resid, shots.groups)
    ex = shot_row_exposures(flat, shots.groups, shots.n)
    for name in HOTNESS_MEASURES:
        d[name] = ex[name]
    return d


class TestExposures(unittest.TestCase):
    def test_exposure_before_slot_never_includes_that_slot(self):
        y = [1, 1, 0, 1]
        out = as_of_exposures(y, [0.5, 0.4, -0.3, 0.2])
        self.assertTrue(np.isnan(out["prior_make_streak"][0]))
        self.assertEqual(list(out["prior_make_streak"][1:]), [1, 2, 0, 1])
        self.assertEqual(list(out["prev_shot_make"][1:]), [1, 1, 0, 1])
        self.assertAlmostEqual(out["prior3_fg_pct"][3], 2 / 3)
        self.assertAlmostEqual(out["prior3_fg_pct"][4], 2 / 3)   # shots 2..4 -> 1,0,1
        self.assertAlmostEqual(out["prior3_residual_mean"][2], 0.45)

    def test_ewma_matches_pandas_with_missing_residual(self):
        resid = np.array([0.4, np.nan, -0.2, 0.5, 0.1])
        out = as_of_exposures([1, 0, 0, 1, 1], resid)
        shifted = pd.Series(np.r_[np.nan, resid[:-1]])
        expected = shifted.ewm(halflife=3.0, adjust=True, min_periods=1).mean().to_numpy()
        np.testing.assert_allclose(out["hot_ewma_resid"][:5], expected, equal_nan=True)

    @unittest.skipUnless(os.path.exists(HOTNESS_PATH), "Hotness stage dataset not present")
    def test_exposures_match_every_hotness_row(self):
        h = pd.read_csv(HOTNESS_PATH)
        shots = ShotTable(h)
        flat = exposures_for_groups(shots.y, shots.resid, shots.groups)
        ours = shot_row_exposures(flat, shots.groups, shots.n)
        for name in HOTNESS_MEASURES:
            theirs = shots.frame[name].to_numpy(float)
            np.testing.assert_array_equal(np.isfinite(ours[name]), np.isfinite(theirs))
            both = np.isfinite(theirs)
            np.testing.assert_allclose(ours[name][both], theirs[both], atol=1e-12)


class TestGlmEngine(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.n, self.levels, self.q = 400, 50, 4
        self.absorb = rng.integers(0, self.levels, self.n)
        self.absorb[: self.levels] = np.arange(self.levels)
        self.clusters = self.absorb // 2
        self.x = rng.normal(size=(self.n, self.q))
        eta = self.x @ np.array([0.5, -0.2, 0.0, 0.3]) + rng.normal(scale=0.6, size=self.levels)[self.absorb]
        self.y = (rng.random(self.n) < 1 / (1 + np.exp(-eta))).astype(float)

    def _dense(self):
        return np.hstack([self.x, np.eye(self.levels)[self.absorb]])

    def test_logistic_matches_sklearn_with_same_penalty(self):
        mine = fit_absorbed_glm(self.y, self.x, self.absorb, "binomial", ridge=0.01)
        sk = LogisticRegression(C=100, fit_intercept=False, max_iter=20000, tol=1e-12).fit(
            self._dense(), self.y.astype(int)
        )
        np.testing.assert_allclose(mine["beta"], sk.coef_[0][: self.q], atol=1e-5)

    def test_sandwich_bread_uses_ridge_not_n_times_ridge(self):
        ridge = 0.01
        fit = fit_absorbed_glm(self.y, self.x, self.absorb, "binomial", ridge, self.clusters)
        full = self._dense()
        mu = fit["fitted"]
        w = mu * (1 - mu)
        bread = np.linalg.inv(full.T @ (full * w[:, None]) + ridge * np.eye(full.shape[1]))
        scores = np.zeros((self.clusters.max() + 1, full.shape[1]))
        np.add.at(scores, self.clusters, full * (self.y - mu)[:, None])
        g, params = len(scores), full.shape[1]
        correction = (g / (g - 1)) * ((self.n - 1) / (self.n - params))
        cov = correction * bread @ (scores.T @ scores) @ bread
        np.testing.assert_allclose(fit["cov_dense"], cov[: self.q, : self.q], rtol=1e-6, atol=1e-10)
        # the old formula (n * ridge) gives a materially different, smaller variance
        old_bread = np.linalg.inv(full.T @ (full * w[:, None]) + self.n * ridge * np.eye(full.shape[1]))
        old = correction * old_bread @ (scores.T @ scores) @ old_bread
        self.assertGreater(fit["cov_dense"][0, 0], 1.05 * old[0, 0])

    def test_gaussian_matches_ols_with_dummies(self):
        y = self.x @ np.array([0.5, 0.0, 0.0, 0.0]) + np.random.default_rng(1).normal(size=self.n)
        mine = fit_absorbed_glm(y, self.x, self.absorb, "gaussian", ridge=0.0)
        ols = np.linalg.lstsq(self._dense(), y, rcond=None)[0]
        np.testing.assert_allclose(mine["beta"], ols[: self.q], atol=1e-8)


class TestPermutationInference(unittest.TestCase):
    def test_permutation_keeps_each_players_shots_together(self):
        shots = ShotTable(_sample_data())
        perm = shots.draw(np.random.default_rng(0))
        for ix in shots.groups:
            self.assertEqual(sorted(perm[ix]), sorted(ix))

    def test_null_is_centered_on_the_estimators_bias_not_on_zero(self):
        """Made-shot outcome on prior streak: observed ~ null mean, p not small, null mean < 0."""
        rng = np.random.default_rng(11)
        rows = []
        for g in range(120):  # 120 player-games of 6 iid shots at p = 0.45
            y = (rng.random(6) < 0.45).astype(float)
            for i in range(6):
                rows.append({
                    "gameId": 1 + g // 12, "canonical_player_id": g, "startFrame": 100 * i,
                    "shotId": f"{g}-{i}", "possessionId": f"p{g}-{i}", "Y_raw": y[i],
                    "residual_primary": y[i] - 0.45, "period": 1, "quarter_third": "opening",
                    "player_prior_fg_pct": 0.45, "shooter_minutesPlayedBefore": float(i),
                })
        d = pd.DataFrame(rows)
        shots = ShotTable(d)
        panel = Panel(
            name="t", shots=shots, group=shots.group_of, k=shots.slot,
            absorb=pd.factorize(shots.frame["canonical_player_id"])[0], cluster=shots.group_of,
            fixed={"shooter_minutesPlayedBefore": shots.frame["shooter_minutesPlayedBefore"].to_numpy(float)},
            factors={"period": np.zeros(shots.n, dtype=int)},
            moving={"made": shots.y.copy()},
        )
        spec = ModelSpec("made", "gaussian", "t", ("shooter_minutesPlayedBefore",), ())
        out = run_permutation_inference(panel, [spec], 200, 1, exposures=["prior_make_streak"])
        row = out.iloc[0]
        self.assertLess(row["null_mean"], -0.05)             # built-in bias is clearly negative
        self.assertGreater(row["p_value_permutation"], 0.05)  # iid shots: not significant
        self.assertLess(abs(row["bias_corrected_statistic"]), 2.5 * row["null_sd"])

    def test_detects_a_real_serial_dependence(self):
        rng = np.random.default_rng(3)
        rows = []
        for g in range(150):
            prev = rng.random() < 0.5
            for i in range(8):
                y = float(rng.random() < (0.75 if prev else 0.25))   # strong hot hand
                prev = y == 1
                rows.append({
                    "gameId": 1 + g // 15, "canonical_player_id": g, "startFrame": 100 * i,
                    "shotId": f"{g}-{i}", "possessionId": f"p{g}-{i}", "Y_raw": y,
                    "residual_primary": y - 0.5, "player_prior_fg_pct": 0.5,
                    "shooter_minutesPlayedBefore": float(i),
                })
        shots = ShotTable(pd.DataFrame(rows))
        panel = Panel(
            name="t", shots=shots, group=shots.group_of, k=shots.slot,
            absorb=pd.factorize(shots.frame["canonical_player_id"])[0], cluster=shots.group_of,
            fixed={"shooter_minutesPlayedBefore": shots.frame["shooter_minutesPlayedBefore"].to_numpy(float)},
            moving={"made": shots.y.copy()},
        )
        spec = ModelSpec("made", "gaussian", "t", ("shooter_minutesPlayedBefore",), ())
        out = run_permutation_inference(panel, [spec], 200, 2, exposures=["prev_shot_make"])
        self.assertLess(out.iloc[0]["p_value_permutation"], 0.02)
        self.assertGreater(out.iloc[0]["bias_corrected_statistic"], 0.1)

    def test_assigned_defender_change_uses_only_the_previous_shot(self):
        d = prepare_permutation_data(_sample_data())
        panel, max_diff = build_shot_panel(d)
        self.assertLess(max_diff, 1e-12)
        cols = panel.materialize(None)
        shots = panel.shots
        first = shots.groups[0]
        changed = cols["assigned_defender_changed"][first]
        self.assertTrue(np.isnan(changed[0]))
        matchup = cols["matchupDefId"][first]
        np.testing.assert_array_equal(changed[1:], (matchup[1:] != matchup[:-1]).astype(float))

    def test_permuted_defender_change_is_rebuilt_from_the_permuted_order(self):
        d = prepare_permutation_data(_sample_data())
        panel, _ = build_shot_panel(d)
        perm = panel.shots.draw(np.random.default_rng(4))
        cols = panel.materialize(perm)
        ix = panel.shots.groups[3]
        permuted_matchup = panel.shots.frame["matchupDefId"].to_numpy(float)[perm][ix]
        np.testing.assert_array_equal(
            cols["assigned_defender_changed"][ix][1:],
            (permuted_matchup[1:] != permuted_matchup[:-1]).astype(float),
        )

    def test_bh_adjustment_is_within_outcome_and_spec(self):
        table = pd.DataFrame({
            "panel": ["p"] * 4, "outcome": ["a", "a", "b", "b"],
            "specification": ["s"] * 4, "status": ["ok"] * 4,
            "p_value_permutation": [0.01, 0.04, 0.5, 0.9],
        })
        out = add_bh(table)
        self.assertAlmostEqual(out.loc[0, "p_value_bh"], 0.02)
        self.assertAlmostEqual(out.loc[1, "p_value_bh"], 0.04)


class TestShotLevelSpecification(unittest.TestCase):
    def test_assisted_is_not_modeled_and_blocked_shots_are_missing(self):
        d = prepare_permutation_data(_sample_data())
        self.assertNotIn("assisted", OUTCOME_FAMILY)
        blocked = d["contestLevel"] == "blocked"
        self.assertTrue(blocked.any())
        self.assertTrue(d.loc[blocked, "contested"].isna().all())
        self.assertTrue(d.loc[blocked, "high_pressure"].isna().all())
        plus = d["contestLevel"] == "plus"
        self.assertTrue((d.loc[plus, "high_pressure"] == 1).all())

    def test_expected_make_probability_is_never_a_control(self):
        for spec in shot_model_specs():
            self.assertNotIn("p_primary", spec.covariates)

    def test_missing_required_input_is_reported(self):
        d = _sample_data().drop(columns=["closestDefDist"])
        with self.assertRaisesRegex(ValueError, "closestDefDist"):
            prepare_permutation_data(d)

    def test_every_modeled_outcome_fits(self):
        d = prepare_permutation_data(_sample_data())
        panel, _ = build_shot_panel(d)
        cols = panel.materialize(None)
        exposure = panel.exposures(panel.shots.flat_exposures(None))["prior_make_streak"]
        for spec in shot_model_specs():
            result = fit_model(panel, cols, exposure, spec, with_covariance=True)
            self.assertEqual(result["status"], "ok", msg=f"{spec.outcome}/{spec.specification}")
            self.assertTrue(np.isfinite(result["cluster_robust_se"]))


class TestTrackingContext(unittest.TestCase):
    def _shots(self):
        d = pd.DataFrame({
            "gameId": [1] * 4, "canonical_player_id": [7] * 4,
            "startFrame": [100, 300, 320, 900], "shotId": list("abcd"),
            "possessionId": ["P1", "P2", "P2", "P3"], "Y_raw": [1, 0, 1, 0],
            "residual_primary": [0.5, -0.4, 0.6, -0.3], "player_prior_fg_pct": [0.4] * 4,
        })
        return ShotTable(d)

    def test_k_counts_only_strictly_earlier_shots(self):
        shots = self._shots()
        panel = pd.DataFrame({
            "gameId": [1, 1, 1, 1], "canonical_player_id": [7] * 4,
            "reference_frame": [50, 100, 301, 1000],
            "possessionId": ["P1", "P1", "P2", "P3"],
        })
        out = attach_shot_context(panel, shots)
        self.assertEqual(list(out["k"]), [0, 0, 2, 4])        # a shot at the reference frame is not counted

    def test_follow_up_flag_marks_same_possession_after_own_shot(self):
        shots = self._shots()
        panel = pd.DataFrame({
            "gameId": [1, 1, 1], "canonical_player_id": [7] * 3,
            "reference_frame": [310, 400, 1000], "possessionId": ["P2", "P2", "P3"],
        })
        out = attach_shot_context(panel, shots)
        # frame 310: previous shot is 'b' (P2) -> same possession; 400: previous 'c' (P2) -> same; 1000: previous 'd' is P3 -> same
        self.assertEqual(list(out["follow_up_same_possession"]), [1.0, 1.0, 1.0])
        other = attach_shot_context(panel.assign(possessionId=["PX", "PX", "PX"]), shots)
        self.assertEqual(list(other["follow_up_same_possession"]), [0.0, 0.0, 0.0])

    @unittest.skipUnless(os.path.exists(HOTNESS_PATH), "Hotness stage dataset not present")
    def test_a_shot_row_references_exactly_its_own_slot(self):
        h = pd.read_csv(HOTNESS_PATH)
        shots = ShotTable(h)
        panel = pd.DataFrame({
            "gameId": shots.frame["gameId"], "canonical_player_id": shots.frame["canonical_player_id"],
            "reference_frame": shots.frame["startFrame"], "possessionId": shots.frame["possessionId"],
        })
        out = attach_shot_context(panel, shots)
        np.testing.assert_array_equal(out["k"].to_numpy(), shots.slot)

    def test_quarter_third_matches_hotness_definition(self):
        self.assertEqual(quarter_third(1, 600.0), "opening")
        self.assertEqual(quarter_third(2, 400.0), "middle")
        self.assertEqual(quarter_third(3, 200.0), "closing")
        self.assertEqual(quarter_third(5, 250.0), "OT")

    def test_tracking_payloads_are_all_available(self):
        if not discover_tracking_files():
            self.skipTest("tracking payloads not downloaded")
        self.assertEqual(len(discover_tracking_files()), 10)

    def test_nearest_defender_distance_from_tracking_frame(self):
        frame = {
            "homePlayers": [
                {"playerId": 10, "xyz": [0.0, 0.0, 0.0]},
                {"playerId": 20, "xyz": [3.0, 4.0, 0.0]},
            ],
            "awayPlayers": [],
        }
        distance, defender = _nearest_defender_distance(frame, 10, [20])
        self.assertAlmostEqual(distance, 5.0)
        self.assertEqual(defender["playerId"], 20)

    def test_dynamic_events_are_found_next_to_nested_tracking_payload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            game_dir = os.path.join(temp_dir, "matches", "123")
            os.makedirs(game_dir)
            tracking_path = os.path.join(game_dir, "123_tracking_data.jsonl.gz")
            event_path = os.path.join(game_dir, "123_dynamic_events.json")
            with open(tracking_path, "wb") as f:
                f.write(b"tracking fixture")
            with open(event_path, "w") as f:
                f.write("{}")
            self.assertEqual(_find_dynamic_events_path(123, tracking_path, temp_dir), event_path)


def _sample_figure_estimates():
    def row(outcome, family, **extra):
        base = {
            "outcome": outcome, "exposure": "prior_make_streak", "status": "ok", "family": family,
            "n": 100, "bias_corrected_statistic": 0.05, "ci95_lo": -0.1, "ci95_hi": 0.2,
            "p_value_bh": 0.2,
        }
        base.update(extra)
        return base

    shot_rows, tracking_rows = [], []
    for source, panel, outcome, *_rest, family in [(r[0], r[1], r[2], r[3], r[4]) for r in RATIO_OUTCOMES]:
        if source == "shot":
            shot_rows.append(row(outcome, family, specification="baseline_fixed_effects"))
        else:
            tracking_rows.append(row(outcome, family, panel=panel, specification="tracking_baseline_fixed_effects"))
    for source, panel, outcome, _label in CONTINUOUS_OUTCOMES:
        if source == "shot":
            shot_rows.append(row(outcome, "gaussian", specification="baseline_fixed_effects"))
        else:
            tracking_rows.append(row(outcome, "gaussian", panel=panel, specification="tracking_baseline_fixed_effects"))
    return pd.DataFrame(shot_rows), pd.DataFrame(tracking_rows)


class TestFigure(unittest.TestCase):
    def test_integrated_figure_is_written_from_both_model_panels(self):
        shot_estimates, tracking_estimates = _sample_figure_estimates()
        with tempfile.TemporaryDirectory() as temp_dir:
            figure_path = os.path.join(temp_dir, "stage45_mechanism_summary.png")
            create_permutation_tracking_figure(shot_estimates, tracking_estimates, figure_path)
            self.assertTrue(os.path.isfile(figure_path))
            self.assertGreater(os.path.getsize(figure_path), 10000)
            with open(figure_path, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")

    def test_removed_outcomes_are_not_plotted(self):
        names = {r[2] for r in RATIO_OUTCOMES} | {r[2] for r in CONTINUOUS_OUTCOMES}
        self.assertNotIn("assisted", names)
        self.assertNotIn("denied_proxy", names)


def _synthetic_inference_tables(seed=0):
    """Estimate tables and null draws covering every outcome the new figures read."""
    from permutation.null_figures import HEATMAP_ROWS, NULL_PANELS
    from permutation.permutation import null_column

    rng = np.random.default_rng(seed)
    rows = {"shot": [], "tracking": []}
    columns = {"shot": {}, "tracking": {}}
    for source, panel, outcome, _label, *rest in HEATMAP_ROWS:
        for exposure in HOTNESS_MEASURES:
            spec = rest[0] if rest else (
                "baseline_fixed_effects" if source == "shot" else "tracking_baseline_fixed_effects"
            )
            name = "shot" if source == "shot" else panel
            null = rng.normal(-0.05, 0.1, 200)
            observed = float(rng.normal(0, 0.15))
            rows[source].append({
                "panel": name, "outcome": outcome, "exposure": exposure, "specification": spec,
                "status": "ok", "family": "gaussian", "n": 100, "statistic": observed,
                "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
                "bias_corrected_statistic": observed - float(null.mean()),
                "z_vs_null": (observed - float(null.mean())) / float(null.std(ddof=1)),
                "p_value_permutation": 0.2, "p_value_bh": 0.3, "ci95_lo": -0.1, "ci95_hi": 0.1,
            })
            columns[source][null_column(name, outcome, spec, exposure)] = null
    return (
        {s: pd.DataFrame(r) for s, r in rows.items()},
        {s: pd.DataFrame(c) for s, c in columns.items()},
        NULL_PANELS,
    )


class TestNullFigures(unittest.TestCase):
    def test_null_distribution_and_heatmap_figures_are_written(self):
        from permutation.null_figures import create_exposure_heatmap, create_null_distribution_figure

        est, draws, _ = _synthetic_inference_tables()
        with tempfile.TemporaryDirectory() as temp_dir:
            null_path = create_null_distribution_figure(
                est["shot"], est["tracking"], draws["shot"], draws["tracking"],
                os.path.join(temp_dir, "null.png"),
            )
            heat_path = create_exposure_heatmap(est["shot"], est["tracking"], os.path.join(temp_dir, "heat.png"))
            for path in (null_path, heat_path):
                with open(path, "rb") as f:
                    self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
                self.assertGreater(os.path.getsize(path), 20000)

    def test_missing_draw_column_is_reported(self):
        from permutation.null_figures import create_null_distribution_figure

        from permutation.permutation import null_column

        est, draws, _ = _synthetic_inference_tables()
        # first shot-level panel in the figure is distance / baseline / prior_make_streak
        needed = null_column("shot", "distance", "baseline_fixed_effects", "prior_make_streak")
        self.assertIn(needed, draws["shot"].columns)
        broken = draws["shot"].drop(columns=[needed])
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "missing column"):
                create_null_distribution_figure(
                    est["shot"], est["tracking"], broken, draws["tracking"],
                    os.path.join(temp_dir, "x.png"),
                )

    def test_returned_draws_line_up_with_the_estimate_table(self):
        from permutation.permutation import null_column

        shots = ShotTable(_sample_data())
        panel, _ = build_shot_panel(prepare_permutation_data(_sample_data()))
        specs = shot_model_specs()[:2]
        table, draws = run_permutation_inference(
            panel, specs, 12, 3, exposures=["prior_make_streak"], return_null=True
        )
        self.assertEqual(draws.shape, (12, len(table)))
        for _, row in table.iterrows():
            column = null_column(row["panel"], row["outcome"], row["specification"], row["exposure"])
            self.assertAlmostEqual(row["null_mean"], draws[column].mean(), places=12)
        plain = run_permutation_inference(panel, specs, 12, 3, exposures=["prior_make_streak"])
        self.assertIsInstance(plain, pd.DataFrame)


if __name__ == "__main__":
    unittest.main()

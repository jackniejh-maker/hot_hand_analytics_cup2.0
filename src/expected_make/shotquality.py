"""
Vendor `shotQuality` validation and calibration.

`shotQuality` is a SkillCorner-provided 0-100 score. The plan is explicit:
treat it as an external prior to be VALIDATED, not trusted blindly. Three
candidate probability mappings are built and compared:
  1. raw_naive     -- shotQuality / 100, interpreted directly as a probability
  2. platt         -- 1-D logistic regression of outcome ~ shotQuality
  3. isotonic      -- isotonic regression of outcome on shotQuality

All calibration fitting must be leakage-safe: never fit the mapping using
shots from the game being scored. This module exposes both an in-sample
fit (fit_all, for descriptive inspection of the shotQuality/outcome
relationship) and fold-respecting fit/predict helpers meant to be driven
from expected_make.cv.leave_one_game_out (or, in the interim, the diagnostic
K-fold) so the actual calibrated predictions used for evaluation are
always out-of-fold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import warnings
warnings.filterwarnings("ignore", message="Setting penalty=None.*")
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def raw_naive_probability(shot_quality: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(shot_quality, dtype=float) / 100.0, 1e-6, 1 - 1e-6)


@dataclass
class ShotQualityCalibrators:
    platt: LogisticRegression
    isotonic: IsotonicRegression


def fit_calibrators(shot_quality_train: np.ndarray, y_train: np.ndarray) -> ShotQualityCalibrators:
    x = np.asarray(shot_quality_train, dtype=float).reshape(-1, 1)
    y = np.asarray(y_train)

    platt = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000)
    platt.fit(x, y)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6)
    iso.fit(x.ravel(), y)

    return ShotQualityCalibrators(platt=platt, isotonic=iso)


def predict_calibrated(calibrators: ShotQualityCalibrators, shot_quality: np.ndarray) -> Dict[str, np.ndarray]:
    x = np.asarray(shot_quality, dtype=float).reshape(-1, 1)
    return {
        "platt": calibrators.platt.predict_proba(x)[:, 1],
        "isotonic": calibrators.isotonic.predict(x.ravel()),
    }


def describe_shot_quality(shot_quality: np.ndarray) -> Dict:
    x = np.asarray(shot_quality, dtype=float)
    valid = x[~np.isnan(x)]
    return {
        "n": int(len(x)), "n_missing": int(np.isnan(x).sum()),
        "min": float(valid.min()) if len(valid) else None,
        "max": float(valid.max()) if len(valid) else None,
        "mean": float(valid.mean()) if len(valid) else None,
        "median": float(np.median(valid)) if len(valid) else None,
        "std": float(valid.std()) if len(valid) else None,
    }

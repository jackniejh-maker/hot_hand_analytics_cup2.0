"""Small GLM engine with one absorbed high-cardinality factor.

Permutation stage models carry a player fixed effect (about 190 levels) next to a
handful of dense columns (exposure, controls, game/period dummies). Fitting
the full dummy design with a generic optimiser is slow, which makes
permutation inference impractical. Here the player effects are eliminated
exactly with a Schur complement, so each Newton step costs O(n q^2) for q
dense columns.

Objective (all families): ``sum(loss_i) + (ridge / 2) * ||coef||^2``, where
the ridge applies to every coefficient (dense and absorbed). With
``ridge = 1 / C`` this is exactly sklearn's ``LogisticRegression(C=C)``
objective, so the penalised Hessian is ``X'WX + ridge * I``.

Variance: cluster-robust sandwich ``H^-1 M H^-1`` with the *penalised*
Hessian ``H`` and a meat built from the unpenalised scores. The bread
penalty is ``ridge * I``. (The previous implementation used ``n * ridge * I``,
which is the penalty for a *mean*-scaled loss and understated the standard
errors.)

Offset: an optional fixed term with coefficient one enters the linear
predictor, ``eta = x @ beta + alpha[absorb] + offset`` (for example
``log(exposure)`` in a poisson rate model). For the gaussian family this is
the same as regressing ``y - offset``; ``fitted`` is still the mean of ``y``
(it includes the offset). Without an offset the arithmetic is unchanged.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy import sparse
from scipy.special import expit

FAMILIES = ("gaussian", "binomial", "poisson")


def _one_hot(codes: np.ndarray, levels: int) -> sparse.csr_matrix:
    n = len(codes)
    return sparse.csr_matrix(
        (np.ones(n), (codes, np.arange(n))), shape=(levels, n)
    )


def _mean_and_weight(family: str, eta: np.ndarray):
    if family == "gaussian":
        return eta, np.ones_like(eta)
    if family == "binomial":
        mu = expit(eta)
        return mu, np.clip(mu * (1.0 - mu), 1e-12, None)
    mu = np.exp(np.clip(eta, -30.0, 30.0))
    return mu, np.clip(mu, 1e-12, None)


def _loss(family: str, y: np.ndarray, eta: np.ndarray) -> float:
    if family == "gaussian":
        return 0.5 * float(np.sum((y - eta) ** 2))
    if family == "binomial":
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta))
    return float(np.sum(np.exp(np.clip(eta, -30.0, 30.0)) - y * eta))


def _solve(matrix: np.ndarray, rhs: np.ndarray, ridge: float) -> np.ndarray:
    if ridge > 0:
        return np.linalg.solve(matrix, rhs)
    return np.linalg.pinv(matrix, rcond=1e-10) @ rhs


def _invert(matrix: np.ndarray, ridge: float) -> np.ndarray:
    if ridge > 0:
        return np.linalg.inv(matrix)
    return np.linalg.pinv(matrix, rcond=1e-10)


def fit_absorbed_glm(
    y: np.ndarray,
    x: np.ndarray,
    absorb: np.ndarray,
    family: str,
    ridge: float,
    clusters: Optional[np.ndarray] = None,
    max_iter: int = 100,
    tol: float = 1e-9,
    *,
    offset: Optional[np.ndarray] = None,
) -> Dict:
    """Fit ``y ~ x`` with one absorbed factor; return coefficients and covariance.

    ``absorb`` and ``clusters`` are integer codes. Every absorbed level must
    occur at least once (re-code after dropping rows).

    ``offset`` (keyword-only) is an optional length-``n`` array of finite
    values added to the linear predictor with a fixed coefficient of one:
    ``eta = x @ beta + alpha[absorb] + offset``. It is used in the starting
    values, every Newton step, the objective and its convergence check, the
    fitted mean and the sandwich covariance. For the gaussian family it is
    equivalent to fitting ``y - offset``. ``None`` (the default) means no
    offset and gives results identical to the fit without the argument.
    """
    if family not in FAMILIES:
        raise ValueError(f"Unknown model family: {family}")
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    absorb = np.asarray(absorb, dtype=np.int64)
    n, q = x.shape
    if offset is not None:
        offset = np.asarray(offset, dtype=float)
        if offset.shape != (n,):
            raise ValueError(
                f"offset must have shape ({n},), got {offset.shape}"
            )
        if not np.all(np.isfinite(offset)):
            raise ValueError("offset must be finite (no NaN or inf values)")
    levels = int(absorb.max()) + 1
    d_abs = _one_hot(absorb, levels)

    def linear_predictor(b, a):
        eta = x @ b + a[absorb]
        if offset is not None:
            eta = eta + offset
        return eta

    beta = np.zeros(q)
    alpha = np.zeros(levels)
    if family == "poisson":
        if offset is None:
            alpha[:] = np.log(max(float(y.mean()), 1e-3))
        else:
            # Rate start: log(sum y / sum exp(offset)), so exp(eta) matches
            # the total count at the start.
            exposure = float(np.sum(np.exp(np.clip(offset, -30.0, 30.0))))
            alpha[:] = np.log(max(float(y.sum()) / exposure, 1e-3 * n / exposure))

    def objective(b, a):
        eta = linear_predictor(b, a)
        return _loss(family, y, eta) + 0.5 * ridge * (b @ b + a @ a)

    current = objective(beta, alpha)
    converged = False
    for _ in range(max_iter):
        eta = linear_predictor(beta, alpha)
        mu, w = _mean_and_weight(family, eta)
        r = y - mu
        g_d = x.T @ r - ridge * beta
        g_a = d_abs @ r - ridge * alpha
        wx = x * w[:, None]
        z = d_abs @ wx                      # levels x q
        denom = d_abs @ w + ridge           # levels
        schur = x.T @ wx + ridge * np.eye(q) - z.T @ (z / denom[:, None])
        step_d = _solve(schur, g_d - z.T @ (g_a / denom), ridge)
        step_a = (g_a - z @ step_d) / denom

        scale = 1.0
        for _halve in range(40):
            candidate = objective(beta + scale * step_d, alpha + scale * step_a)
            if candidate <= current + 1e-12 * (1.0 + abs(current)):
                break
            scale *= 0.5
        else:  # no improving step found
            break
        beta = beta + scale * step_d
        alpha = alpha + scale * step_a
        change = max(np.max(np.abs(scale * step_d)), np.max(np.abs(scale * step_a)))
        improvement = current - candidate
        current = candidate
        if change < tol or improvement < 1e-13 * (1.0 + abs(current)):
            converged = True
            break

    result = {"beta": beta, "alpha": alpha, "converged": converged, "n": n, "q": q}
    if clusters is None:
        return result

    # Sandwich at the solution.
    eta = linear_predictor(beta, alpha)
    mu, w = _mean_and_weight(family, eta)
    r = y - mu
    wx = x * w[:, None]
    z = d_abs @ wx
    denom = d_abs @ w + ridge
    schur = x.T @ wx + ridge * np.eye(q) - z.T @ (z / denom[:, None])
    bread = _invert(schur, ridge)
    x_tilde = x - (z / denom[:, None])[absorb]
    clusters = np.asarray(clusters, dtype=np.int64)
    n_clusters = int(clusters.max()) + 1
    cluster_scores = _one_hot(clusters, n_clusters) @ (x_tilde * r[:, None])
    meat = cluster_scores.T @ cluster_scores
    params = q + levels
    if n_clusters > 1 and n > params:
        correction = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - params))
    else:
        correction = 1.0
    result["cov_dense"] = correction * bread @ meat @ bread
    result["n_clusters"] = n_clusters
    result["fitted"] = mu
    return result

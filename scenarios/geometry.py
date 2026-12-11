"""Court geometry for the scenario stage: a fitted hoop position and distances to it.

Event-table locations (``location``, ``endLoc``, ...) are in feet with the
origin at the center of the court, and every event is oriented so that the
offensive hoop is on the negative-x side (``opendata-basketball/docs/PRIMER.md``,
"Coordinate system and units"). The hoop position is not taken from a court
template. :func:`fit_hoop` estimates it from the shots table, whose
``location`` is the shooter's ``[x, y]`` at release and whose ``distance`` is
the shooter-to-hoop distance at release, in feet
(``opendata-basketball/docs/data_dictionary/shots.md``). :func:`dist_to_hoop` then measures
any event-table location, such as a touch's start location, against the
fitted hoop.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

# a hoop whose median absolute residual reaches this many feet
# does not reproduce the vendor shot distances, so every distance-to-hoop
# measure built on it would be wrong.
MAX_MEDIAN_ABS_RESIDUAL_FT = 0.5
# The hoop has two unknowns (hx, hy); a third shot is the fewest that can
# disagree with a fit.
MIN_SHOTS_FOR_HOOP_FIT = 3


class HoopFitError(ValueError):
    """The fitted hoop does not reproduce the shot distances."""


def _as_locations(shot_location: ArrayLike) -> np.ndarray:
    loc = np.asarray(shot_location, dtype=float)
    if loc.ndim != 2 or loc.shape[1] != 2:
        raise ValueError(f"shot_location must have shape (n, 2); got {loc.shape}.")
    return loc


def hoop_fit_mask(shot_location: ArrayLike, shot_distance: ArrayLike) -> np.ndarray:
    """Boolean mask of the shots that :func:`fit_hoop` uses.

    A shot is used when its location and distance are both finite and its
    location lies on the negative-x side (``x < 0``), the offensive half-court
    in event-table coordinates. Shots released from the other half (backcourt
    heaves) and shots without a location or distance (pass them as NaN) are
    left out. Raises ``ValueError`` on mismatched shapes or a negative distance.
    """
    loc = _as_locations(shot_location)
    dist = np.asarray(shot_distance, dtype=float)
    if dist.shape != (loc.shape[0],):
        raise ValueError(
            f"shot_distance must have shape ({loc.shape[0]},) to match "
            f"shot_location; got {dist.shape}."
        )
    finite = np.isfinite(loc).all(axis=1) & np.isfinite(dist)
    if np.any(dist[finite] < 0):
        raise ValueError("shot_distance contains negative values; distances to the hoop are >= 0 ft.")
    use = np.zeros(len(dist), dtype=bool)
    use[finite] = loc[finite, 0] < 0
    return use


def _linearised_start(loc: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Closed-form starting hoop from the linearised range equations.

    Subtracting the mean over shots from ``||loc_i - h||^2 = d_i^2`` removes
    ``||h||^2`` and leaves equations linear in ``h``:
    ``2 (loc_i - mean(loc)) . h = (||loc_i||^2 - mean ||loc||^2) - (d_i^2 - mean d^2)``.
    Their least-squares solution is exact for noise-free distances. It is
    clipped into the negative-x half, where the refinement searches.
    """
    centered = loc - loc.mean(axis=0)
    loc_sq = (loc ** 2).sum(axis=1)
    dist_sq = dist ** 2
    rhs = (loc_sq - loc_sq.mean()) - (dist_sq - dist_sq.mean())
    start, *_ = np.linalg.lstsq(2.0 * centered, rhs, rcond=None)
    start[0] = min(start[0], 0.0)
    return start


def fit_hoop(
    shot_location: ArrayLike,
    shot_distance: ArrayLike,
    *,
    max_median_residual: float = MAX_MEDIAN_ABS_RESIDUAL_FT,
) -> tuple[np.ndarray, float]:
    """Least-squares hoop position from shot locations and shot distances.

    Finds the hoop ``h = (hx, hy)`` that minimises
    ``sum_i (||loc_i - h|| - dist_i)^2`` over the shots selected by
    :func:`hoop_fit_mask`: shots with a finite location and distance released
    from the negative-x side (``x < 0``). The search is bounded to the
    negative-x half (``hx <= 0``), the offensive hoop side in event-table
    coordinates. It starts from the closed-form solution of the linearised
    range equations and is refined with ``scipy.optimize.least_squares``.

    ``shot_location`` is an ``(n, 2)`` array of event-table ``[x, y]`` release
    locations in feet and ``shot_distance`` the ``n`` vendor shot distances in
    feet. Returns ``(hoop_xy, median_abs_residual)``: the fitted hoop as a
    length-2 array and the median of ``| ||loc_i - hoop|| - dist_i |`` over the
    shots used, in feet.

    Raises :class:`HoopFitError` (a ``ValueError``) when the optimiser does not
    converge or the median absolute residual is ``max_median_residual``
    (default 0.5 ft) or greater, because the shot locations and distances then
    disagree about where the hoop is. Raises ``ValueError``
    on malformed input, fewer than ``MIN_SHOTS_FOR_HOOP_FIT`` usable shots, or
    collinear shot locations (a mirror-image hoop would fit equally well).
    """
    loc_all = _as_locations(shot_location)
    dist_all = np.asarray(shot_distance, dtype=float)
    use = hoop_fit_mask(loc_all, dist_all)
    loc, dist = loc_all[use], dist_all[use]
    if len(dist) < MIN_SHOTS_FOR_HOOP_FIT:
        raise ValueError(
            f"fit_hoop needs at least {MIN_SHOTS_FOR_HOOP_FIT} shots with a finite "
            f"distance and a finite location on the negative-x side; got {len(dist)}."
        )
    if np.linalg.matrix_rank(loc - loc.mean(axis=0)) < 2:
        raise ValueError(
            "Shot locations are collinear, so the hoop is not identified "
            "(its mirror image across the line fits equally well)."
        )

    def residuals(hoop: np.ndarray) -> np.ndarray:
        return np.hypot(loc[:, 0] - hoop[0], loc[:, 1] - hoop[1]) - dist

    def jacobian(hoop: np.ndarray) -> np.ndarray:
        # d||loc_i - h|| / dh = (h - loc_i) / ||h - loc_i||; 0 where they coincide.
        diff = hoop - loc
        norm = np.hypot(diff[:, 0], diff[:, 1])[:, None]
        jac = np.zeros_like(diff)
        np.divide(diff, norm, out=jac, where=norm > 0)
        return jac

    fit = least_squares(
        residuals,
        _linearised_start(loc, dist),
        jac=jacobian,
        bounds=([-np.inf, -np.inf], [0.0, np.inf]),
    )
    hoop = np.array(fit.x, dtype=float)
    if not fit.success:
        raise HoopFitError(f"Least-squares hoop fit did not converge: {fit.message}")
    median_abs = float(np.median(np.abs(residuals(hoop))))
    if median_abs >= max_median_residual:
        raise HoopFitError(
            f"Hoop fit at ({hoop[0]:.3f}, {hoop[1]:.3f}) ft has a median absolute "
            f"distance residual of {median_abs:.3f} ft over {len(dist)} shots; it "
            f"must be below {max_median_residual} ft. The shot locations and "
            f"distances disagree about where the hoop is."
        )
    return hoop, median_abs


def dist_to_hoop(xy: ArrayLike, hoop_xy: ArrayLike) -> np.ndarray | float:
    """Euclidean distance in feet from event-table location(s) to the hoop.

    ``xy`` is one point ``[x, y]`` (returns a NumPy float) or an ``(n, 2)``
    array (returns shape ``(n,)``); ``hoop_xy`` is the hoop from
    :func:`fit_hoop`. A missing coordinate passed as NaN gives a NaN distance.
    """
    points = np.asarray(xy, dtype=float)
    hoop = np.asarray(hoop_xy, dtype=float)
    if points.ndim not in (1, 2) or points.shape[-1] != 2:
        raise ValueError(f"xy must have shape (2,) or (n, 2); got {points.shape}.")
    if hoop.shape != (2,):
        raise ValueError(f"hoop_xy must have shape (2,); got {hoop.shape}.")
    return np.hypot(points[..., 0] - hoop[0], points[..., 1] - hoop[1])

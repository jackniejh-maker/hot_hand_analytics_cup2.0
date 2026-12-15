"""
Make-vs-miss stage -- null-distribution summary and empirical p-values.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def summarize_null(observed: float, null_draws: np.ndarray, two_sided: bool = True) -> Dict:
    """`null_draws` must NOT include the observed statistic itself --
    callers pass `all_draws[1:]` when row 0 of the permutation matrix was
    the real data (see permute.generate_permutations).

    Empirical p-value uses the standard finite-sample correction
   : p = (1 + #{|T*| >= |T_obs|}) / (1 + B).
    """
    null_draws = null_draws[~np.isnan(null_draws)]
    B = len(null_draws)
    if two_sided:
        exceed = np.sum(np.abs(null_draws) >= np.abs(observed))
    else:
        exceed = np.sum(null_draws >= observed) if observed >= 0 else np.sum(null_draws <= observed)
    p_value = (1 + exceed) / (1 + B)

    # the literal |T*|>=|T_obs| formula implicitly assumes a null
    # centered near 0. Several statistics in this analysis have a null
    # distribution that is NOT centered at 0 -- a real, verified property of
    # pooling within-group permutations across heterogeneous player-games
    # (see STAGE5_PERMUTATION_RESULTS.md), not a bug. When that happens,
    # comparing |T*| to |T_obs| can be misleading (e.g. an observed value
    # closer to 0 than a negatively-shifted null reads as a huge p-value in
    # the |T| formula even though it sits on one clear side of the null).
    # This rank-based two-sided p-value -- "how extreme is T_obs's position
    # in the null's own empirical distribution" -- is reported alongside the
    # literal formula for exactly this reason, and is the one used for
    # interpretation whenever the two disagree.
    below = np.mean(null_draws <= observed)
    above = np.mean(null_draws >= observed)
    p_rank = 2 * min(below, above)
    p_rank = min(p_rank, 1.0)
    p_rank = (1 + p_rank * B) / (1 + B)  # same finite-sample correction, applied to the rank-based count

    return {
        "observed": float(observed),
        "n_permutations": int(B),
        "null_mean": float(np.mean(null_draws)),
        "null_sd": float(np.std(null_draws, ddof=1)),
        "null_p2.5": float(np.percentile(null_draws, 2.5)),
        "null_p97.5": float(np.percentile(null_draws, 97.5)),
        "empirical_p_value_two_sided": float(p_value) if two_sided else None,
        "empirical_p_value_one_sided": float(p_value) if not two_sided else None,
        "empirical_p_value_rank_based": float(p_rank),
        "z_like_score": float((observed - np.mean(null_draws)) / np.std(null_draws, ddof=1)) if np.std(null_draws, ddof=1) > 0 else None,
    }


def classify_outcome(summary: Dict, small_effect_threshold: float = 0.02) -> str:
    """The three pre-specified interpretation categories, applied
    mechanically from the p-value and effect size -- not chosen after
    looking at which label sounds best.
    """
    p = summary["empirical_p_value_rank_based"]
    effect = abs(summary["observed"] - summary["null_mean"])
    if p is None or p > 0.10:
        return "A: near the null center -- little evidence of sequential dependence beyond the randomized ordering"
    if effect < small_effect_threshold:
        return "B: statistically distinguishable from the null but the effect is small -- magnitude/mechanism need further analysis"
    return "C: substantially outside the null distribution -- evidence of temporal-ordering information beyond the within-player/game null; proceed to investigate mechanism"

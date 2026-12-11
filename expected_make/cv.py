"""
Cross-validation schemes for the expected-make stage.

`leave_one_game_out` is THE mandatory scheme.
It is written generically -- it will do the right thing the moment more
games are available -- and refuses to silently substitute a different
scheme when fewer than 2 games are present, per the analysis plan's "never allow a
shot's own outcome to influence its predicted probability" / "never use
random shot-level K-fold" instructions.

`shot_level_kfold_DIAGNOSTIC_ONLY` exists purely because, in this
environment, only 1 game of the ingest stage output is currently available and
LOGO CV cannot run at all. It is a fallback for producing *some*
non-degenerate out-of-sample signal in the interim -- it is explicitly
named and documented as NOT satisfying the analysis plan's requirement, is never
used for final model selection, and must be replaced by
`leave_one_game_out` the moment >=2 games are available.
"""
from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


class InsufficientGamesError(ValueError):
    """Raised when leave-one-game-out CV is requested but fewer than 2
    distinct games are present. This is intentionally a hard failure, not
    a warning -- a caller that ignores this and proceeds anyway would be
    reporting a meaningless "out-of-fold" result.
    """


def leave_one_game_out(df: pd.DataFrame, game_col: str = "gameId") -> Iterator[Tuple[np.ndarray, np.ndarray, object]]:
    """Yield (train_idx, test_idx, held_out_game_id) for each distinct game
    in df, training on every OTHER game. Positional (iloc-style) indices
    into df, assuming df.index is a simple RangeIndex (callers should
    reset_index(drop=True) first -- enforced here defensively).

    Raises InsufficientGamesError if df has fewer than 2 distinct games --
    this is the honest behavior when only one game's ingest stage output is
    available: there is no "other games" to train on, so LOGO CV cannot
    produce a real out-of-fold prediction, only a vacuous one.
    """
    if not df.index.equals(pd.RangeIndex(len(df))):
        raise ValueError("leave_one_game_out requires a reset RangeIndex on df (call df.reset_index(drop=True)).")

    games = df[game_col].unique()
    if len(games) < 2:
        raise InsufficientGamesError(
            f"leave_one_game_out requires >= 2 distinct games; found {len(games)} "
            f"({list(games)}). Cannot train on 'the other games' when there are none. "
            "This must be resolved by supplying more games' ingest stage output, not by "
            "falling back to a different CV scheme for the primary result."
        )

    idx_all = np.arange(len(df))
    for g in sorted(games):
        test_mask = (df[game_col] == g).to_numpy()
        test_idx = idx_all[test_mask]
        train_idx = idx_all[~test_mask]
        yield train_idx, test_idx, g


def shot_level_kfold_DIAGNOSTIC_ONLY(df: pd.DataFrame, y_col: str = "Y_raw", n_splits: int = 5,
                                      seed: int = 20260916) -> Iterator[Tuple[np.ndarray, np.ndarray, object]]:
    """NON-CANONICAL. Stratified shot-level K-fold, for rough sanity-
    checking ONLY while fewer than 2 games are available.

    This is exactly the "random shot-level K-fold CV" the research plan
    explicitly says not to use as the evaluation method. It is
    provided anyway, under an unmistakably-named function, because the
    alternative with n_games=1 is to report literally no out-of-sample
    signal at all. Every consumer of this function's output MUST label
    results as "shot-level K-fold (diagnostic, not LOGO)" and must not use
    them for final model selection or for the frozen expected-make dataset.
    """
    if df[y_col].nunique() < 2:
        raise ValueError(f"{y_col} has fewer than 2 classes; cannot stratify.")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    idx_all = np.arange(len(df))
    for fold_id, (train_idx, test_idx) in enumerate(skf.split(idx_all, df[y_col])):
        yield train_idx, test_idx, f"fold_{fold_id}"

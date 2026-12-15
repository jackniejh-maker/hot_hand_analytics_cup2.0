"""Common scalar and canonical-identity checks for the scenario stage panels."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ingest.canonicalize import CanonicalizationResult


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict, np.ndarray)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def check_canonical_ids(
    panel: pd.DataFrame,
    player_ids: np.ndarray,
    canonical: CanonicalizationResult,
    *,
    entity: str,
    id_column: str,
    raw_id: str,
) -> None:
    expected = np.array(
        [int(canonical.canonicalize(int(player_id))) for player_id in player_ids],
        dtype=np.int64,
    )
    bad = expected != panel["canonical_player_id"].to_numpy(dtype=np.int64)
    if bad.any():
        ids = panel.loc[bad, id_column].astype(str).tolist()[:5]
        raise ValueError(
            f"{int(bad.sum())} {entity} have a {raw_id} that does not canonicalize to their "
            f"canonical_player_id (first: {ids}); {raw_id} must be the raw tracking id."
        )

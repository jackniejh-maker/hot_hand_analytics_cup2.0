"""
Player-ID canonicalization.

KNOWN_ISSUES.md documents that 9 players in ACB 2025-2026 appear under two
different player_id values across games (same person, different id in
different games -- never both ids within a single game). player_id_aliases.csv
maps every affected player_id to one canonical_player_id.

This module builds a deterministic id -> canonical_id mapping and a
validation report. It does NOT use player names as a substitute for the
alias file; names are only used to *sanity-check* the alias file itself
(flagging any alias pair whose names look implausibly different, which
would suggest two distinct people were incorrectly merged).
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import pandas as pd


NAME_SIMILARITY_REVIEW_THRESHOLD = 0.5  # below this, flag for manual review


@dataclass
class CanonicalizationResult:
    mapping: Dict[int, int]                       # source player_id -> canonical_player_id
    name_by_canonical: Dict[int, str]              # canonical_player_id -> canonical_player_name (from alias file)
    alias_table: pd.DataFrame                      # the raw alias table, plus a computed name-similarity column
    low_similarity_pairs: pd.DataFrame             # subset of alias_table flagged for manual review
    affected_source_ids: List[int] = field(default_factory=list)

    def canonicalize(self, player_id) -> int:
        """Map a raw player_id to its canonical id. Unmapped ids (the
        overwhelming majority) pass through unchanged (identity mapping).
        Returns pd.NA if player_id is null/NaN.
        """
        if player_id is None or (isinstance(player_id, float) and pd.isna(player_id)):
            return pd.NA
        player_id = int(player_id)
        return self.mapping.get(player_id, player_id)


def build_canonicalization(alias_df: pd.DataFrame) -> CanonicalizationResult:
    """Build the id->canonical_id mapping and a validation report from
    player_id_aliases.csv (already loaded as a DataFrame; see loading.py).

    Verification performed here:
      * every (player_id -> canonical_player_id) pair is deterministic
        (a player_id never maps to two different canonical ids)
      * a lightweight name-similarity check between player_name and
        canonical_player_name for each row, to catch the case where two
        genuinely different people were accidentally aliased together.
        This is a heuristic sanity check, not a replacement for the alias
        file -- rows below the threshold are reported, never auto-corrected.
    """
    df = alias_df.copy()

    mapping: Dict[int, int] = {}
    name_by_canonical: Dict[int, str] = {}
    conflicts = []
    for _, row in df.iterrows():
        pid = int(row["player_id"])
        cid = int(row["canonical_player_id"])
        if pid in mapping and mapping[pid] != cid:
            conflicts.append((pid, mapping[pid], cid))
        mapping[pid] = cid
        name_by_canonical[cid] = row["canonical_player_name"]

    if conflicts:
        raise ValueError(
            "player_id_aliases.csv contains a non-deterministic mapping: "
            f"the same player_id maps to more than one canonical_player_id: {conflicts}"
        )

    def _similarity(a, b) -> float:
        a = "" if pd.isna(a) else str(a)
        b = "" if pd.isna(b) else str(b)
        return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()

    df["name_similarity"] = df.apply(
        lambda r: _similarity(r["player_name"], r["canonical_player_name"]), axis=1
    )
    low_similarity = df[df["name_similarity"] < NAME_SIMILARITY_REVIEW_THRESHOLD].copy()

    affected_source_ids = sorted(set(df["player_id"].astype(int)) - set(df["canonical_player_id"].astype(int)))
    # (ids that are *only* ever a source, never themselves canonical, i.e. ids
    # that get rewritten -- distinguishes "canonical already" rows like
    # 59129->59129 from true aliasing rows like 59237->59129.)
    truly_aliased = df[df["player_id"] != df["canonical_player_id"]].copy()

    return CanonicalizationResult(
        mapping=mapping,
        name_by_canonical=name_by_canonical,
        alias_table=df,
        low_similarity_pairs=low_similarity,
        affected_source_ids=sorted(truly_aliased["player_id"].astype(int).tolist()),
    )

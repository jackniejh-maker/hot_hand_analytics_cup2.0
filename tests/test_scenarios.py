"""Tests for the scenario stage: scenario tests on the 10 tracked ACB games.

Synthetic fixtures check the logic. Checks on real data are skipped when the
hotness dataset or the tracking payloads are absent, as in
``tests/test_permutation.py``.
"""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from permutation.permutation import ShotTable
from permutation.tracking import discover_tracking_files

HOTNESS_PATH = os.path.join("output/hotness", "stage4_hotness_dataset.csv")

requires_hotness = unittest.skipUnless(os.path.exists(HOTNESS_PATH), "Hotness stage dataset not present")
requires_tracking = unittest.skipUnless(bool(discover_tracking_files()), "tracking payloads not downloaded")


def _p1_random_p(rng):
    """One expected-make probability for the Property 1 generators.

    Mixes continuous values, repeated values (which can put z exactly on a
    tier threshold, as repeated zone_ability_fg_pct values do), the
    zero-variance edges 0 and 1, and NaN (a shot without an expectation).
    """
    u = rng.random()
    if u < 0.15:
        return np.nan
    if u < 0.40:
        return float(rng.choice([0.25, 0.4, 0.5, 0.6]))
    if u < 0.45:
        return float(rng.choice([0.0, 1.0]))
    return float(rng.uniform(0.05, 0.95))


def _p1_changed_p(rng, old):
    """A ``_p1_random_p`` draw that differs from ``old`` (NaN differs from any number)."""
    while True:
        new = _p1_random_p(rng)
        if np.isnan(new) != np.isnan(old) or (not np.isnan(old) and new != old):
            return new


def _p1_differences(before, after):
    """Per anomaly quantity, a boolean array marking where two results differ.

    Tiers compare as labels, with None and NaN both meaning undefined. Numbers
    compare exactly, NaN equal to NaN: a value built from the same earlier
    shots must come out bit-for-bit the same.
    """
    out = {}
    for name, a in before.items():
        b = after[name]
        if name == "tier":
            a = np.array([x if isinstance(x, str) else "" for x in a])
            b = np.array([x if isinstance(x, str) else "" for x in b])
            out[name] = a != b
        else:
            a = np.asarray(a, dtype=float)
            b = np.asarray(b, dtype=float)
            out[name] = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return out


def _p1_sequence(rng):
    """One random player-game for ``as_of_anomaly``: (y, p), short lengths common.

    The make rate is cold, average or hot so that every tier occurs.
    """
    n = int(rng.choice([1, 2, 3, 4, 5, 6, 8, 12, 20]))
    p = np.array([_p1_random_p(rng) for _ in range(n)])
    y = (rng.random(n) < rng.choice([0.1, 0.45, 0.9])).astype(float)
    return y, p


def _p1_mutate_sequence(rng, y, p, start):
    """Copies of ``y`` and ``p`` with a random non-empty set of positions >= ``start`` changed.

    Each chosen shot gets its make flipped, its expectation changed, or both.
    Returns the copies and the changed positions.
    """
    y, p = y.copy(), p.copy()
    positions = start + np.flatnonzero(rng.random(len(y) - start) < 0.5)
    if positions.size == 0:
        positions = np.array([int(rng.integers(start, len(y)))])
    for i in positions:
        kind = int(rng.integers(3))  # 0: make, 1: expectation, 2: both
        if kind != 1:
            y[i] = 1.0 - y[i]
        if kind != 0:
            p[i] = _p1_changed_p(rng, p[i])
    return y, p, positions


def _p1_shot_frame(rng):
    """Synthetic hotness stage shots: two games x players 7-9, 0 to 8 shots per player-game.

    Player ids repeat across games and frame numbers overlap between games, so
    only the (game, player) grouping keeps player-games apart. The make rate
    is cold, average or hot per player-game; zone_ability_fg_pct repeats two
    season values within a player-game, as in the real data. Rows come out of
    time order (ShotTable sorts them).
    """
    rows = []
    for game in (1, 2):
        for player in (7, 8, 9):
            n = int(rng.integers(0, 9))
            if (game, player) == (1, 7):
                n = max(n, 1)  # the shot table is never empty
            frames = int(rng.integers(0, 50)) + np.cumsum(rng.integers(1, 300, size=n))
            make_rate = float(rng.choice([0.15, 0.45, 0.85]))
            zone_values = rng.choice([0.3, 0.4, 0.5, 0.55], size=2)
            for i in range(n):
                y = float(rng.random() < make_rate)
                p_q = np.nan if rng.random() < 0.15 else float(rng.uniform(0.2, 0.8))
                p_s = np.nan if rng.random() < 0.1 else float(rng.choice(zone_values))
                rows.append({
                    "gameId": game, "canonical_player_id": player, "startFrame": int(frames[i]),
                    "shotId": f"{game}-{player}-{i}", "possessionId": f"P{game}-{player}-{i}",
                    "Y_raw": y, "p_primary": p_q, "residual_primary": y - p_q,
                    "zone_ability_fg_pct": p_s, "player_prior_fg_pct": 0.45,
                })
    shots = pd.DataFrame(rows)
    return shots.sample(frac=1.0, random_state=int(rng.integers(2**31))).reset_index(drop=True)


def _p1_panel(shots, rng):
    """Reference points per (game, player): each own shot's frame plus 3 random frames.

    The random frames fall before, between or after the shots. Player 10 has
    rows but never shoots (group -1). Rows are shuffled and keep a
    non-default index.
    """
    top = int(shots["startFrame"].max()) + 100
    rows = []
    for game in (1, 2):
        for player in (7, 8, 9, 10):
            own = shots.loc[(shots["gameId"] == game) & (shots["canonical_player_id"] == player), "startFrame"]
            frames = own.tolist() + rng.integers(0, top, size=3).tolist()
            rows.extend({"gameId": game, "canonical_player_id": player, "reference_frame": int(f)} for f in frames)
    return pd.DataFrame(rows).sample(frac=1.0, random_state=int(rng.integers(2**31)))


def _p1_cutoffs(shots, rng):
    """Per player-game, the frame from which its shots are changed.

    Usually one of its own shot frames, so the row at that shot is checked
    while its own shot changes; otherwise a random frame, possibly before the
    first shot or after the last.
    """
    top = int(shots["startFrame"].max()) + 100
    cutoffs = {}
    for (game, player), frames in shots.groupby(["gameId", "canonical_player_id"])["startFrame"]:
        if rng.random() < 0.7:
            cutoffs[(int(game), int(player))] = int(rng.choice(frames.to_numpy()))
        else:
            cutoffs[(int(game), int(player))] = int(rng.integers(0, top))
    return cutoffs


def _p1_mutate_from(shots, cutoffs, rng):
    """Copy of ``shots`` with every shot at or after its player-game's cutoff frame changed.

    Each such shot gets at least one of: make flipped, p_primary changed,
    zone_ability_fg_pct changed. Frames stay put, so slots keep their order.
    """
    y = shots["Y_raw"].to_numpy(dtype=float).copy()
    q = shots["p_primary"].to_numpy(dtype=float).copy()
    s = shots["zone_ability_fg_pct"].to_numpy(dtype=float).copy()
    keys = zip(shots["gameId"].tolist(), shots["canonical_player_id"].tolist())
    cutoff = np.array([cutoffs[key] for key in keys])
    for i in np.flatnonzero(shots["startFrame"].to_numpy() >= cutoff):
        flip, change_q, change_s = rng.random(3) < 0.5
        if not (flip or change_q or change_s):
            flip = True
        if flip:
            y[i] = 1.0 - y[i]
        if change_q:
            q[i] = _p1_changed_p(rng, q[i])
        if change_s:
            s[i] = _p1_changed_p(rng, s[i])
    return shots.assign(Y_raw=y, p_primary=q, zone_ability_fg_pct=s, residual_primary=y - q)


def _p1_attached(panel, table, column, suffix):
    """``attach_anomaly``'s five anomaly columns for ``panel``, keyed by unsuffixed name."""
    from scenarios.anomaly import ANOMALY_COLUMNS, attach_anomaly

    out = attach_anomaly(panel, table, column, suffix)
    return {name: out[name + suffix].to_numpy() for name in ANOMALY_COLUMNS}


def _p1_player_game_shots(shots, game, player, column):
    """One player-game's shots in time order, for failure messages."""
    mine = shots[(shots["gameId"] == game) & (shots["canonical_player_id"] == player)]
    return mine.sort_values("startFrame")[["startFrame", "Y_raw", column]].to_string(index=False)


class TestAnomalyLeakageProperty(unittest.TestCase):
    """Property 1 (anomaly leakage safety): a reference point's z, tier, prior
    makes and prior make streak depend only on its player-game's earlier shots;
    changing its own shot or any later shot never changes them.

    """

    def test_as_of_anomaly_elements_ignore_the_slot_and_every_later_shot(self):
        """300 random sequences; for every slot t, change shots at positions >= t and
        compare elements 0..t of all five quantities."""
        from scenarios.anomaly import TIERS, as_of_anomaly

        rng = np.random.default_rng(4601)
        tiers_seen = set()
        for iteration in range(300):
            y, p = _p1_sequence(rng)
            before = as_of_anomaly(y, p)
            tiers_seen.update(before["tier"])
            for t in range(len(y)):
                y2, p2, changed = _p1_mutate_sequence(rng, y, p, t)
                after = as_of_anomaly(y2, p2)
                leaked = [name for name, d in _p1_differences(before, after).items() if d[: t + 1].any()]
                if leaked:
                    name = leaked[0]
                    self.fail(
                        f"iteration {iteration}: changing shots {changed.tolist()} (slot {t} or later) "
                        f"changed {leaked} at elements 0..{t}\n"
                        f"  y  = {y.tolist()}\n  p  = {p.tolist()}\n"
                        f"  y' = {y2.tolist()}\n  p' = {p2.tolist()}\n"
                        f"  {name} before: {before[name][: t + 1].tolist()}\n"
                        f"  {name} after:  {after[name][: t + 1].tolist()}"
                    )
                # The boundary is tight: element t + 1 does read shot t, so the
                # check above cannot pass by ignoring every shot.
                self.assertEqual(
                    abs(int(after["prior_makes"][t + 1]) - int(before["prior_makes"][t + 1])),
                    int(y2[t] != y[t]),
                    msg=f"iteration {iteration}, slot {t}: element {t + 1} must count shot {t}",
                )
        self.assertEqual(tiers_seen, set(TIERS) | {None})  # the generator reaches every tier

    def test_attach_anomaly_rows_ignore_their_own_and_later_shots(self):
        """100 random shot tables and panels; per player-game, change every shot at or
        after a cutoff frame and compare the anomaly columns of the rows whose
        reference frame is at or before that cutoff, for z_q and z_season."""
        from scenarios.anomaly import ANOMALY_DEFINITIONS

        rng = np.random.default_rng(4602)
        own_shot_rows = changed_rows = 0
        for iteration in range(100):
            shots = _p1_shot_frame(rng)
            panel = _p1_panel(shots, rng)
            cutoffs = _p1_cutoffs(shots, rng)
            mutated = _p1_mutate_from(shots, cutoffs, rng)

            keys = list(zip(panel["gameId"].tolist(), panel["canonical_player_id"].tolist()))
            reference = panel["reference_frame"].to_numpy(dtype=float)
            cutoff = np.array([cutoffs.get(key, np.inf) for key in keys], dtype=float)
            # Every changed shot of the row's player-game is at or after its reference frame.
            protected = reference <= cutoff
            shot_keys = set(zip(
                shots["gameId"].tolist(), shots["canonical_player_id"].tolist(), shots["startFrame"].tolist()
            ))
            own_shot = np.array([(g, pl, int(f)) in shot_keys for (g, pl), f in zip(keys, reference)])
            own_shot_rows += int((own_shot & (reference == cutoff)).sum())

            tables = (ShotTable(shots), ShotTable(mutated))
            for definition, column in ANOMALY_DEFINITIONS.items():
                suffix = f"_{definition}"
                before = _p1_attached(panel, tables[0], column, suffix)
                after = _p1_attached(panel, tables[1], column, suffix)
                differences = _p1_differences(before, after)
                for name, d in differences.items():
                    bad = np.flatnonzero(d & protected)
                    if bad.size:
                        i = int(bad[0])
                        game, player = keys[i]
                        self.fail(
                            f"iteration {iteration}, {column}: row (game {game}, player {player}, "
                            f"reference_frame {int(reference[i])}) changed {name}{suffix} from "
                            f"{before[name][i]!r} to {after[name][i]!r}, although only shots at "
                            f"frame >= {cutoff[i]:g} changed\n"
                            f"shots before:\n{_p1_player_game_shots(shots, game, player, column)}\n"
                            f"shots after:\n{_p1_player_game_shots(mutated, game, player, column)}"
                        )
                changed_rows += int(np.any(list(differences.values()), axis=0)[~protected].sum())
        self.assertGreater(own_shot_rows, 0)  # rows whose own shot changed were checked
        self.assertGreater(changed_rows, 0)   # rows after a changed shot do see it


class TestAnomalyUnit(unittest.TestCase):
    """worked examples for ``scenarios.anomaly``.

    Expected values are worked out by hand in the comments, not recomputed
    with the anomaly formula.

    _Requirements: 1.1, 1.3, 1.5_
    """

    @staticmethod
    def _shot_table(sequences):
        """ShotTable from ``{(gameId, canonical_player_id): (makes, p_primary)}``.

        Shot ``i`` of a player-game starts at frame ``1000 + 250 * i``. The
        columns are the ones ShotTable and attach_shot_context read, as in the
        ``tests/test_permutation.py`` fixtures.
        """
        rows = []
        for (game, player), (makes, probs) in sequences.items():
            for i, (y, p) in enumerate(zip(makes, probs)):
                rows.append({
                    "gameId": game, "canonical_player_id": player, "startFrame": 1000 + 250 * i,
                    "shotId": f"{game}-{player}-{i}", "possessionId": f"P{game}-{player}-{i}",
                    "Y_raw": float(y), "p_primary": p, "residual_primary": y - p,
                    "player_prior_fg_pct": 0.45,
                })
        return ShotTable(pd.DataFrame(rows))

    @staticmethod
    def _shot_rows(shots):
        """Shot panel: one row per shot, whose reference frame is the shot's own start frame."""
        frame = shots.frame
        return pd.DataFrame({
            "gameId": frame["gameId"],
            "canonical_player_id": frame["canonical_player_id"],
            "reference_frame": frame["startFrame"],
        })

    @staticmethod
    def _row_values(attached, i):
        """(z, tier, n_prior, prior_makes, prior_make_streak) of row ``i``; an undefined z is None."""
        z = float(attached["z"].iloc[i])
        return (
            None if np.isnan(z) else z,
            attached["tier"].iloc[i],
            int(attached["n_prior"].iloc[i]),
            int(attached["prior_makes"].iloc[i]),
            int(attached["prior_make_streak"].iloc[i]),
        )

    def test_hand_computed_z_on_a_five_shot_sequence(self):
        """Every element 0..5 of a sequence with mixed shot difficulty."""
        from scenarios.anomaly import as_of_anomaly

        # slot  y    p    y - p   p(1 - p)
        #   0   1   0.1   +0.9     0.09
        #   1   1   0.8   +0.2     0.16
        #   2   1   0.6   +0.4     0.24
        #   3   0   0.8   -0.8     0.16
        #   4   1   0.2   +0.8     0.16
        # Element k sums the first k shots (slots 0 .. k-1):
        #   k   sum(y - p)   sum p(1 - p)   square root   z
        #   0      0.0           0.00            -        undefined (no prior shot)
        #   1      0.9           0.09           0.3       0.9 / 0.3 = 3
        #   2      1.1           0.25           0.5       1.1 / 0.5 = 2.2
        #   3      1.5           0.49           0.7       1.5 / 0.7 = 2.142857...
        #   4      0.7           0.65           0.806226  0.7 / 0.806226 = 0.868243...
        #   5      1.5           0.81           0.9       1.5 / 0.9 = 1.666667...
        out = as_of_anomaly([1, 1, 1, 0, 1], [0.1, 0.8, 0.6, 0.8, 0.2])

        self.assertTrue(np.isnan(out["z"][0]))
        np.testing.assert_allclose(
            out["z"][1:],
            [3.0, 2.2, 2.142857142857143, 0.8682431421244592, 1.6666666666666667],
            rtol=0, atol=1e-12,
        )
        # z >= 2 at k = 1 and 2, but with fewer than 3 prior shots there is no tier yet.
        self.assertEqual(list(out["tier"]), [None, None, None, "far", "ordinary", "moderate"])
        self.assertEqual(list(out["n_prior"]), [0, 1, 2, 3, 4, 5])
        self.assertEqual(list(out["prior_makes"]), [0, 1, 2, 3, 3, 4])
        # The miss at slot 3 resets the streak.
        self.assertEqual(list(out["prior_make_streak"]), [0, 1, 2, 3, 0, 1])

    def test_a_shot_row_never_sees_its_own_shot(self):
        """A shot row reads k = its slot; flipping its make leaves the row alone and moves the next row."""
        from scenarios.anomaly import attach_anomaly

        # Player 7 shoots in both games, at the same frame numbers.
        sequences = {
            (1, 7): ([1, 0, 1, 1, 0], [0.5, 0.4, 0.6, 0.3, 0.5]),
            (1, 9): ([0, 1, 1, 1], [0.45, 0.55, 0.35, 0.5]),
            (2, 7): ([1, 1, 0, 1, 1], [0.6, 0.5, 0.4, 0.7, 0.2]),
        }
        shots = self._shot_table(sequences)
        base = attach_anomaly(self._shot_rows(shots), shots)
        np.testing.assert_array_equal(base["k"].to_numpy(), shots.slot)
        np.testing.assert_array_equal(base["n_prior"].to_numpy(), shots.slot)

        for g, key in enumerate(shots.keys):
            makes, probs = sequences[key]
            positions = shots.groups[g]
            for t in range(len(makes)):
                with self.subTest(player_game=key, slot=t):
                    flipped = list(makes)
                    flipped[t] = 1 - flipped[t]
                    table = self._shot_table({**sequences, key: (flipped, probs)})
                    # Same frames, so the rows line up position by position.
                    np.testing.assert_array_equal(table.frame["shotId"], shots.frame["shotId"])
                    after = attach_anomaly(self._shot_rows(table), table)

                    own = int(positions[t])
                    self.assertEqual(self._row_values(after, own), self._row_values(base, own))
                    if t + 1 < len(makes):
                        following = int(positions[t + 1])
                        z_before, _, _, makes_before, streak_before = self._row_values(base, following)
                        z_after, _, _, makes_after, streak_after = self._row_values(after, following)
                        self.assertNotEqual(z_after, z_before)
                        self.assertEqual(makes_after - makes_before, flipped[t] - makes[t])
                        self.assertNotEqual(streak_after, streak_before)

    def test_five_straight_makes_at_p_04_reach_the_far_tier(self):
        """Positive control: a short hot run reaches the far tier."""
        from scenarios.anomaly import as_of_anomaly, attach_anomaly

        # k = 5: sum(y - p) = 5 x 0.6 = 3.0 and sum p(1 - p) = 5 x 0.24 = 1.2,
        # so z = 3 / sqrt(1.2) = sqrt(7.5) = 2.7386...
        out = as_of_anomaly([1, 1, 1, 1, 1], [0.4] * 5)
        self.assertAlmostEqual(out["z"][5], 2.7386127875258306, places=12)
        self.assertEqual(out["tier"][5], "far")
        self.assertEqual(out["prior_makes"][5], 5)
        self.assertEqual(out["prior_make_streak"][5], 5)

        # The same run on a panel: a chance just after the fifth make (frame 2000) reads k = 5.
        shots = self._shot_table({(1, 7): ([1, 1, 1, 1, 1], [0.4] * 5)})
        chance = pd.DataFrame({"gameId": [1], "canonical_player_id": [7], "reference_frame": [2001]})
        attached = attach_anomaly(chance, shots)
        self.assertEqual(int(attached["k"].iloc[0]), 5)
        self.assertEqual(attached["tier"].iloc[0], "far")
        self.assertAlmostEqual(float(attached["z"].iloc[0]), 2.7386127875258306, places=12)

    def test_prior_makes_count_every_make_since_the_first_shot(self):
        """Makes before z first reaches 1 are counted: prior makes have no run start."""
        from scenarios.anomaly import PRIOR_MAKES_LATE_MIN, as_of_anomaly

        # p = 0.6 for every shot: a make adds +0.4 and a miss -0.6 to sum(y - p),
        # and every shot adds 0.24 to sum p(1 - p).
        #   k   shots so far   makes   sum(y - p)   sum p(1 - p)   z
        #   1   1                1        0.4           0.24        0.4 / 0.490 = 0.82
        #   2   1 0              1       -0.2           0.48       -0.2 / 0.693 = -0.29
        #   3   1 0 1            2        0.2           0.72        0.2 / 0.849 = 0.24
        #   4   1 0 1 1          3        0.6           0.96        0.6 / 0.980 = 0.61
        #   5   1 0 1 1 1        4        1.0           1.20        1.0 / 1.095 = 0.91
        #   6   1 0 1 1 1 1      5        1.4           1.44        1.4 / 1.2 = 1.1667
        # z first reaches 1 at k = 6, after all five makes.
        out = as_of_anomaly([1, 0, 1, 1, 1, 1], [0.6] * 6)

        self.assertTrue((out["z"][1:6] < 1).all())
        self.assertAlmostEqual(out["z"][6], 1.1666666666666667, places=12)
        self.assertEqual(
            list(out["tier"]), [None, None, None, "ordinary", "ordinary", "ordinary", "moderate"]
        )
        self.assertEqual(list(out["prior_makes"]), [0, 1, 1, 2, 3, 4, 5])
        self.assertEqual(list(out["prior_make_streak"]), [0, 1, 0, 1, 2, 3, 4])
        # At the first moderate-tier point all five makes count, including the
        # first-shot make that the streak of 4 leaves out. A count started where
        # z first reached 1 would be 0. The point already falls in Scenario C's
        # late group.
        self.assertGreater(out["prior_makes"][6], out["prior_make_streak"][6])
        self.assertGreaterEqual(out["prior_makes"][6], PRIOR_MAKES_LATE_MIN)

    @requires_hotness
    def test_hotness_shot_tier_counts_and_slots(self):
        """z_q tiers of the 1,459 hotness stage shots; each shot row counts exactly the shots before its slot."""
        from scenarios.anomaly import TIERS, attach_anomaly
        from scenarios.opportunity import load_shot_table

        shots = load_shot_table(HOTNESS_PATH)
        attached = attach_anomaly(self._shot_rows(shots), shots, "p_primary")

        self.assertEqual(len(attached), 1459)
        np.testing.assert_array_equal(attached["n_prior"].to_numpy(), shots.slot)
        counts = {tier: int((attached["tier"] == tier).sum()) for tier in TIERS}
        counts["undefined"] = int(attached["tier"].isna().sum())
        self.assertEqual(
            counts, {"reference": 419, "ordinary": 275, "moderate": 144, "far": 29, "undefined": 592}
        )


def _p2_reference_tier(z):
    """Tier of a finite ``z`` from the fixed thresholds, restated for the Property 2 tests.

    reference z < 0, ordinary 0 <= z < 1, moderate 1 <= z < 2, far z >= 2. A
    value within ``Z_SNAP_TOLERANCE`` of 0, 1 or 2 counts as on it, and a value
    on a threshold takes the upper tier.
    """
    from scenarios.anomaly import Z_SNAP_TOLERANCE

    for bound in (0.0, 1.0, 2.0):
        if abs(z - bound) <= Z_SNAP_TOLERANCE:
            z = bound
    if z < 0.0:
        return "reference"
    if z < 1.0:
        return "ordinary"
    if z < 2.0:
        return "moderate"
    return "far"


def _p2_random_shots(rng, n):
    """``n`` random shots ``(y, p)``: p mostly in [0.02, 0.98], about 10% missing, 10% exactly 0 or 1.

    A shot without an informative p is a make with probability 0.5, so a
    zero-variance shot often has y != p.
    """
    u = rng.random(n)
    p = rng.uniform(0.02, 0.98, n)
    p[u < 0.1] = np.nan
    degenerate = (u >= 0.1) & (u < 0.2)
    p[degenerate] = rng.integers(0, 2, int(degenerate.sum())).astype(float)
    y = (rng.random(n) < np.where(u >= 0.2, p, 0.5)).astype(float)
    return y, p


def _p2_reference_sums(y, p):
    """z, its numerator and its variance sum before each of the ``n + 1`` reference points.

    Direct ``math.fsum`` sums over the prior shots with a known p (a missing p
    adds nothing to either sum, as ``scenarios.anomaly`` documents). z is NaN
    where the variance sum is 0.
    """
    import math

    n = len(y)
    z = np.full(n + 1, np.nan)
    numerator = np.zeros(n + 1)
    variance = np.zeros(n + 1)
    for k in range(n + 1):
        known = [i for i in range(k) if not np.isnan(p[i])]
        numerator[k] = math.fsum(y[i] - p[i] for i in known)
        variance[k] = math.fsum(p[i] * (1.0 - p[i]) for i in known)
        if variance[k] > 0:
            z[k] = numerator[k] / math.sqrt(variance[k])
    return z, numerator, variance


def _p2_naive_z(y, p):
    """z over all of ``y`` from plain left-to-right float sums, without snapping."""
    import math

    total = variance = 0.0
    for made, prob in zip(y, p):
        total += made - prob
        variance += prob * (1.0 - prob)
    return total / math.sqrt(variance)


def _p2_shot_table(rng):
    """Synthetic ShotTable: 12 player-games of 1 to 14 shots spread over three games.

    ``p_primary`` is continuous with some missing values. ``zone_ability_fg_pct``
    repeats a few season ratios (so z can land on a threshold) and has some 0,
    1 and missing values; the 8-shot player-game has no known value at all, so
    its z_season variance sum is 0 throughout. Rows come out of time order
    (ShotTable sorts them).
    """
    rows = []
    for g, n in enumerate((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14)):
        p_q = rng.uniform(0.05, 0.95, n)
        p_q[rng.random(n) < 0.1] = np.nan
        p_s = rng.choice([0.2, 0.25, 0.4, 0.5, 0.0, 1.0, np.nan], size=n, p=[0.25, 0.2, 0.2, 0.2, 0.05, 0.05, 0.05])
        if n == 8:
            p_s[:] = np.nan
        made = (rng.random(n) < np.where(np.isnan(p_q), 0.5, p_q)).astype(float)
        for i in range(n):
            rows.append({
                "gameId": 1 + g % 3, "canonical_player_id": 20 + g, "startFrame": 40 * i + g,
                "Y_raw": made[i], "p_primary": p_q[i], "residual_primary": made[i] - p_q[i],
                "zone_ability_fg_pct": p_s[i],
            })
    frame = pd.DataFrame(rows).sample(frac=1.0, random_state=int(rng.integers(2**31)))
    return ShotTable(frame)


class TestTierRulesProperty(unittest.TestCase):
    """Property 2 (tier minimum history): a reference point with fewer than 3
    prior shots, or with a zero variance sum, has no tier and belongs to no
    comparison or baseline group; with at least 3 prior shots and a positive
    variance sum it has exactly one tier, the one the fixed thresholds give;
    each permutation draw rebuilds the tiers from the permuted order.

    """

    def _assert_same(self, actual, expected, msg):
        """Exact equality of one anomaly quantity: tiers as label lists, numbers with NaN == NaN."""
        if np.asarray(expected).dtype == object:
            self.assertEqual(list(actual), list(expected), msg=msg)
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=msg)

    def _assert_undefined_rows_in_no_group(self, values, context=""):
        """No ``GROUP_PREDICATES`` group admits a row whose tier is undefined."""
        from scenarios.spec import GROUP_PREDICATES

        undefined = np.array([tier is None for tier in values["tier"]], dtype=bool)
        for label, predicate in GROUP_PREDICATES.items():
            admitted = np.flatnonzero(np.asarray(predicate(values)) & undefined)
            if admitted.size:
                self.fail(f"{context}group {label!r} admits rows {admitted.tolist()} with an undefined tier")

    def test_fewer_than_three_prior_shots_leave_the_tier_undefined(self):
        """tier_of with 0, 1 or 2 prior shots on 206 z values, and elements k < 3 of
        200 random sequences of 0 to 12 shots, whatever their z."""
        from scenarios.anomaly import TIERS, as_of_anomaly, tier_of

        rng = np.random.default_rng(4621)
        for z in np.r_[rng.uniform(-6.0, 6.0, 200), 0.0, -0.0, 1.0, 2.0, 10.0, -10.0]:
            for n_prior in (0, 1, 2):
                self.assertIsNone(tier_of(z, n_prior), msg=f"tier_of({z!r}, {n_prior})")
        would_be = set()  # tiers the early z values would get with enough history
        for iteration in range(200):
            y, p = _p2_random_shots(rng, int(rng.integers(0, 13)))
            out = as_of_anomaly(y, p)
            context = f"iteration {iteration}: y = {y.tolist()}, p = {p.tolist()}: "
            for k in range(min(3, len(y) + 1)):
                self.assertIsNone(out["tier"][k], msg=f"{context}element {k}")
                if np.isfinite(out["z"][k]):
                    would_be.add(_p2_reference_tier(out["z"][k]))
            self._assert_undefined_rows_in_no_group(out, context)
        self.assertEqual(would_be, set(TIERS))  # the early z values span every tier's range

    def test_zero_variance_leaves_z_and_tier_undefined(self):
        """150 random sequences whose first m >= 3 shots all have p in {0, 1}, p missing,
        or a mix of both: z and tier stay undefined through element m, z is never
        infinite although its numerator often is not 0, and the first shot with a
        positive variance defines both."""
        from scenarios.anomaly import TIERS, as_of_anomaly, tier_of

        for n_prior in range(3, 30):
            self.assertIsNone(tier_of(np.nan, n_prior))
            self.assertIsNone(tier_of(None, n_prior))
        rng = np.random.default_rng(4622)
        prefixes = {
            "p in {0, 1}": lambda m: rng.integers(0, 2, m).astype(float),
            "p missing": lambda m: np.full(m, np.nan),
            "p in {0, 1} or missing": lambda m: rng.choice([0.0, 1.0, np.nan], size=m),
        }
        checked = dict.fromkeys(prefixes, 0)  # zero-variance elements with at least 3 prior shots
        nonzero_numerator = 0
        for iteration in range(150):
            kind = list(prefixes)[iteration % 3]
            n = int(rng.integers(3, 13))
            m = int(rng.integers(3, n + 1))
            y_rest, p_rest = _p2_random_shots(rng, n - m)
            if n > m:
                p_rest[0] = rng.uniform(0.02, 0.98)  # shot m is the first with a positive variance
            y = np.r_[rng.integers(0, 2, m).astype(float), y_rest]
            p = np.r_[prefixes[kind](m), p_rest]
            out = as_of_anomaly(y, p)
            _, numerator, variance = _p2_reference_sums(y, p)
            context = f"iteration {iteration} ({kind}): y = {y.tolist()}, p = {p.tolist()}: "
            self.assertFalse(np.isinf(out["z"]).any(), msg=f"{context}z = {out['z'].tolist()}")
            np.testing.assert_array_equal(np.isnan(out["z"]), variance == 0, err_msg=context)
            for k in range(m + 1):  # every prior shot has zero variance
                self.assertTrue(np.isnan(out["z"][k]), msg=f"{context}element {k}")
                self.assertIsNone(out["tier"][k], msg=f"{context}element {k}")
                if k >= 3:
                    checked[kind] += 1
                    nonzero_numerator += int(numerator[k] != 0)
            for k in range(m + 1, n + 1):  # at least 4 prior shots and a positive variance sum
                self.assertIn(out["tier"][k], TIERS, msg=f"{context}element {k}")
            self._assert_undefined_rows_in_no_group(out, context)
        for kind, count in checked.items():
            self.assertGreater(count, 0, msg=kind)
        self.assertGreater(nonzero_numerator, 0)  # a zero denominator under a nonzero numerator too

    def test_defined_tiers_follow_the_fixed_thresholds(self):
        """tier_of on 300 random z and on, within and beyond the snap tolerance of 0, 1
        and 2; every element of 200 random sequences: with at least 3 prior shots
        and a positive variance sum, exactly one tier, the one the thresholds give."""
        from scenarios.anomaly import (
            HOT_THRESHOLDS,
            MIN_PRIOR_SHOTS_FOR_TIER,
            TIERS,
            Z_SNAP_TOLERANCE,
            as_of_anomaly,
            tier_of,
        )

        self.assertEqual(MIN_PRIOR_SHOTS_FOR_TIER, 3)
        self.assertEqual(TIERS, ("reference", "ordinary", "moderate", "far"))
        self.assertEqual(HOT_THRESHOLDS, {
            "reference": (None, 0.0), "ordinary": (0.0, 1.0), "moderate": (1.0, 2.0), "far": (2.0, None),
        })
        self.assertTrue(0.0 < Z_SNAP_TOLERANCE < 1e-6)  # snapping absorbs rounding only

        rng = np.random.default_rng(4623)
        for z in np.r_[rng.normal(0.5, 2.0, 200), rng.uniform(-4.0, 6.0, 100)]:
            n_prior = int(rng.integers(3, 40))
            self.assertEqual(tier_of(z, n_prior), _p2_reference_tier(z), msg=f"tier_of({z!r}, {n_prior})")

        # On a threshold or within the snap tolerance of it: the upper tier.
        # Farther below it: the lower tier.
        lower = {0.0: "reference", 1.0: "ordinary", 2.0: "moderate"}
        upper = {0.0: "ordinary", 1.0: "moderate", 2.0: "far"}
        tol = Z_SNAP_TOLERANCE
        inside = tol * np.r_[1e-6, 1e-3, 0.5, 0.9, 10.0 ** rng.uniform(-6.0, np.log10(0.9), 100)]
        outside = np.r_[2.0 * tol, 1e-6, 0.25, 10.0 ** rng.uniform(np.log10(2.0 * tol), np.log10(0.49), 100)]
        self.assertEqual(tier_of(-0.0, 3), "ordinary")
        for bound in (0.0, 1.0, 2.0):
            self.assertEqual(tier_of(bound, 3), upper[bound])
            for delta in inside:
                self.assertEqual(tier_of(bound - delta, 3), upper[bound], msg=f"{bound} - {delta!r}")
                self.assertEqual(tier_of(bound + delta, 3), upper[bound], msg=f"{bound} + {delta!r}")
            for delta in outside:
                self.assertEqual(tier_of(bound - delta, 3), lower[bound], msg=f"{bound} - {delta!r}")
                self.assertEqual(tier_of(bound + delta, 3), upper[bound], msg=f"{bound} + {delta!r}")

        tiers_seen = set()
        for iteration in range(200):
            y, p = _p2_random_shots(rng, int(rng.integers(3, 15)))
            out = as_of_anomaly(y, p)
            z_ref, _, variance = _p2_reference_sums(y, p)
            context = f"iteration {iteration}: y = {y.tolist()}, p = {p.tolist()}: "
            np.testing.assert_array_equal(out["n_prior"], np.arange(len(y) + 1), err_msg=context)
            np.testing.assert_allclose(out["z"], z_ref, rtol=0.0, atol=2.0 * tol, err_msg=context)
            for k in range(len(y) + 1):
                tier = out["tier"][k]
                where = f"{context}element {k}, z = {z_ref[k]!r}"
                self.assertEqual(tier, tier_of(out["z"][k], out["n_prior"][k]), msg=where)
                if k >= 3 and variance[k] > 0:
                    self.assertIn(tier, TIERS, msg=where)
                    self.assertEqual(tier, _p2_reference_tier(z_ref[k]), msg=where)
                    tiers_seen.add(tier)
                else:
                    self.assertIsNone(tier, msg=where)
        self.assertEqual(tiers_seen, set(TIERS))

    def test_exact_ties_take_the_upper_tier_in_every_shot_order(self):
        """Shot sets whose z is exactly 0, 1 or 2 for the decimal p, in 100 random orders
        each. Plain float sums land about 1e-16 to either side depending on the
        order; z is set onto the threshold and takes the upper tier every time."""
        from scenarios.anomaly import as_of_anomaly

        rng = np.random.default_rng(4624)
        cases = (  # (p, shots, makes, z, tier); e.g. 3 of 9 at 0.2: (3 - 1.8) / sqrt(9 x 0.16) = 1
            (0.4, 5, 2, 0.0, "ordinary"),
            (0.2, 5, 1, 0.0, "ordinary"),
            (0.1, 4, 1, 1.0, "moderate"),
            (0.2, 9, 3, 1.0, "moderate"),
            (0.1, 16, 4, 2.0, "far"),
            (0.2, 36, 12, 2.0, "far"),
        )
        for p0, n, makes, threshold, tier in cases:
            off_threshold = 0
            for _ in range(100):
                y = rng.permutation(np.r_[np.ones(makes), np.zeros(n - makes)])
                p = np.full(n, p0)
                out = as_of_anomaly(y, p)
                context = f"p = {p0}, y = {y.tolist()}"
                self.assertEqual(out["z"][n], threshold, msg=context)
                self.assertEqual(out["tier"][n], tier, msg=context)
                off_threshold += int(_p2_naive_z(y, p) != threshold)
            self.assertGreater(off_threshold, 0, msg=f"p = {p0}, {makes} of {n}: rounding never moved z")

    def test_tiers_are_rebuilt_from_the_permuted_order(self):
        """150 ShotTable.draw permutations of a 12 player-game table, for p_primary and
        zone_ability_fg_pct: flat_anomaly equals as_of_anomaly on each permuted
        player-game, the same twice over, and its rows follow the tier rules."""
        from scenarios.anomaly import ANOMALY_COLUMNS, anomaly_at, as_of_anomaly, flat_anomaly, tier_of

        rng = np.random.default_rng(4625)
        shots = _p2_shot_table(rng)
        lengths = np.array([len(ix) for ix in shots.groups])
        full_game = shots.offsets + lengths  # element k = n reads all of a player-game's shots
        # Panel rows (slot attributes, fixed across draws): random (player-game, k)
        # pairs, plus rows of players with no shot in the game.
        group = rng.integers(0, len(lengths), 60)
        flat_index = np.r_[shots.offsets[group] + rng.integers(0, lengths[group] + 1), np.full(5, -1)]
        columns = ("p_primary", "zone_ability_fg_pct")
        observed = {column: flat_anomaly(shots, column) for column in columns}
        for column in columns:
            np.testing.assert_array_equal(observed[column]["_offsets"], shots.offsets)
            self.assertTrue(any(tier is not None for tier in observed[column]["tier"]))

        reordered = 0
        for draw in range(150):
            perm = shots.draw(rng)
            perm_before = perm.copy()
            for column in columns:
                p = shots.frame[column].to_numpy(dtype=float)
                flat = flat_anomaly(shots, column, perm)
                again = flat_anomaly(shots, column, perm)
                context = f"draw {draw}, {column}: "
                for name in ANOMALY_COLUMNS + ("_offsets",):
                    self._assert_same(again[name], flat[name], f"{context}recomputed {name}")
                for g, ix in enumerate(shots.groups):
                    source = perm[ix]  # whole shots: the make and its expectation move together
                    expected = as_of_anomaly(shots.y[source], p[source])
                    start = shots.offsets[g]
                    where = (f"{context}player-game {shots.keys[g]}, permuted y = {shots.y[source].tolist()}, "
                             f"p = {p[source].tolist()}: ")
                    for name in ANOMALY_COLUMNS:
                        self._assert_same(flat[name][start:start + len(ix) + 1], expected[name], where + name)
                tiers = flat["tier"]
                self.assertEqual(list(tiers), [tier_of(z, n) for z, n in zip(flat["z"], flat["n_prior"])], msg=context)
                self.assertTrue(all(tier is None for tier in tiers[flat["n_prior"] < 3]), msg=context)
                # The full-game element uses every shot, so its tier is the same in every order.
                self.assertEqual(list(tiers[full_game]), list(observed[column]["tier"][full_game]), msg=context)
                rows = anomaly_at(flat, flat_index)
                self.assertEqual(list(rows["tier"]), [tiers[i] if i >= 0 else None for i in flat_index], msg=context)
                self._assert_undefined_rows_in_no_group(rows, context)
                reordered += int(list(tiers) != list(observed[column]["tier"]))
            np.testing.assert_array_equal(perm, perm_before)  # the draw itself is left unchanged
        self.assertGreater(reordered, 0)  # permuted orders do change tiers


def _p11_first_difference(expected, actual):
    """Where two renders first differ, for failure messages: the offset and both lines there.

    Bytes are decoded as UTF-8 first (undecodable bytes replaced); repr shows
    carriage returns and other control characters.
    """
    if isinstance(expected, bytes):
        expected = expected.decode("utf-8", "replace")
    if isinstance(actual, bytes):
        actual = actual.decode("utf-8", "replace")
    n = min(len(expected), len(actual))
    i = next((k for k in range(n) if expected[k] != actual[k]), n)
    line = expected.count("\n", 0, i)  # the same in both: they agree before offset i
    want = expected.split("\n")[line]
    got = actual.split("\n")[line]
    return (
        f"first difference at character {i} (lengths {len(expected)} and {len(actual)}), "
        f"line {line + 1}:\n  expected {want!r}\n  actual   {got!r}"
    )


def _p11_random_target(rng, root):
    """A random ``write_scenario_spec`` target under ``root``, the test's working directory.

    Zero to three folders and a file name from small pools, so draws often
    reuse a folder or overwrite an earlier file; names include spaces, dots and
    non-ASCII letters. The target is absolute or relative, a str or a
    pathlib.Path. Returns the target and its absolute path.
    """
    import pathlib

    folders = ("a", "b", "out put", "spec.v2", "donn\u00e9es", "\u03a9")
    names = ("SCENARIO_SPEC.md", "spec copy.md", "sp\u00e9c.md", "SPEC")
    parts = [str(rng.choice(folders)) for _ in range(int(rng.integers(0, 4)))]
    relative = os.path.join(*parts, str(rng.choice(names)))
    target = relative if rng.random() < 0.5 else os.path.join(root, relative)
    if rng.random() < 0.5:
        target = pathlib.Path(target)
    return target, os.path.join(root, relative)


def _p11_accessed(events):
    """Recorded audit events as a set of (event, path), paths absolute and case-normalized."""
    accessed = set()
    for event, args in events:
        path = args[0] if args else None
        try:
            path = os.path.normcase(os.path.abspath(os.fsdecode(path)))
        except TypeError:  # a file descriptor or no path
            path = repr(path)
        accessed.add((event, path))
    return accessed


class TestSpecHashProperty(unittest.TestCase):
    """Property 11 (deterministic spec hash): every render of the pre-registered
    specification gives the same SCENARIO_SPEC.md bytes and SHA-256, whatever
    the order of render, hash and write calls, the output path or the process;
    rendering and hashing open no file, so no data is loaded.

    No hash value is hard-coded, so an intended change to the specification
    changes the hash without breaking these tests.

    """

    # The audit events a data load or a search for data files raises.
    WATCHED_EVENTS = ("open", "os.listdir", "os.scandir", "glob.glob")
    # Audit hooks cannot be removed, so setUpClass installs one hook per process.
    # It records only while _audit["events"] is a list (see _file_access).
    _audit = None

    @classmethod
    def setUpClass(cls):
        import sys

        if TestSpecHashProperty._audit is None:
            state = {"events": None}

            def hook(event, args, state=state, watched=frozenset(cls.WATCHED_EVENTS)):
                events = state["events"]
                if events is not None and event in watched:
                    events.append((event, args))

            sys.addaudithook(hook)
            TestSpecHashProperty._audit = state

    def _file_access(self, func, *args):
        """``func(*args)`` and the (event, args) pairs the audit hook recorded during the call."""
        state = TestSpecHashProperty._audit
        state["events"] = events = []
        try:
            return func(*args), events
        finally:
            state["events"] = None

    def test_renders_hashes_and_writes_agree_in_any_order_and_path(self):
        """200 iterations, each calling render_scenario_spec, spec_hash and
        write_scenario_spec once in random order plus up to two extra random
        calls, with a temporary folder as the working directory. Every render
        equals the first; spec_hash and every returned digest equal the SHA-256
        of its UTF-8 bytes; every target (new or existing, absolute or relative,
        str or Path) then holds exactly those bytes, which have LF line endings
        and end in one newline."""
        import hashlib

        from scenarios.spec import render_scenario_spec, spec_hash, write_scenario_spec

        first = render_scenario_spec()
        self.assertIsInstance(first, str)
        expected = first.encode("utf-8")
        digest = hashlib.sha256(expected).hexdigest()
        self.assertNotIn(b"\r", expected)
        self.assertTrue(expected.endswith(b"\n") and not expected.endswith(b"\n\n"), msg=repr(expected[-60:]))

        rng = np.random.default_rng(4631)
        calls = dict.fromkeys(("render", "hash", "write"), 0)
        written, overwrites = set(), 0
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as root:
            os.chdir(root)  # relative targets land in root, never in the workspace
            try:
                for iteration in range(200):
                    extra = rng.choice(list(calls), size=int(rng.integers(0, 3))).tolist()
                    for call in rng.permutation(list(calls) + extra).tolist():
                        calls[call] += 1
                        where = f"iteration {iteration}, {call} call {calls[call]}"
                        if call == "render":
                            text = render_scenario_spec()
                            if text != first:
                                self.fail(f"{where}: the render changed; {_p11_first_difference(first, text)}")
                        elif call == "hash":
                            self.assertEqual(spec_hash(), digest, msg=where)
                        else:
                            target, path = _p11_random_target(rng, root)
                            overwrites += os.path.exists(path)
                            returned = write_scenario_spec(target)
                            with open(path, "rb") as handle:
                                data = handle.read()
                            if data != expected:
                                self.fail(f"{where}: {target!r} holds other bytes; {_p11_first_difference(expected, data)}")
                            self.assertEqual(returned, hashlib.sha256(data).hexdigest(), msg=f"{where}: {target!r}")
                            self.assertEqual(returned, digest, msg=f"{where}: {target!r}")  # = spec_hash()
                            written.add(path)
            finally:
                os.chdir(cwd)
        self.assertGreaterEqual(min(calls.values()), 200)
        self.assertGreater(len(written), 1)  # several different paths ...
        self.assertGreater(overwrites, 0)    # ... and rewrites of an existing file

    def test_fresh_processes_with_other_hash_seeds_give_the_same_hash(self):
        """Three fresh interpreters with PYTHONHASHSEED 0, 12345 and random each
        render once and hash: both digests equal this process's spec_hash(), and
        that first render opens no file. A str hash probe takes three different
        values, so the hash seeds (and with them set and dict orders of strings)
        really differ."""
        import json
        import subprocess
        import sys
        import textwrap

        from scenarios.spec import spec_hash

        script = textwrap.dedent("""\
            import hashlib, json, os, sys
            sys.path[:0] = [sys.argv[1], os.path.join(sys.argv[1], "src")]
            import scenarios.spec as spec

            access, recording = [], [True]
            def hook(event, args, access=access, recording=recording, watched=frozenset(sys.argv[2:])):
                if recording[0] and event in watched:
                    access.append(f"{event} {args!r}")
            sys.addaudithook(hook)  # after the import, before this process's first render
            text = spec.render_scenario_spec()
            digest = spec.spec_hash()
            recording[0] = False
            print(json.dumps({
                "spec_hash": digest,
                "render_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "file_access": access,
                "hash_randomization": sys.flags.hash_randomization,
                "str_hash": hash("stage46 spec hash probe"),
            }))
        """)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        seeds = ("0", "12345", "random")
        processes = {
            seed: subprocess.Popen(
                [sys.executable, "-c", script, root, *self.WATCHED_EVENTS],
                cwd=root, env={**os.environ, "PYTHONHASHSEED": seed},
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
            )
            for seed in seeds
        }
        try:
            outputs = {seed: process.communicate(timeout=300) for seed, process in processes.items()}
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.kill()
                    process.communicate()

        expected = spec_hash()
        results = {}
        for seed in seeds:
            stdout, stderr = outputs[seed]
            context = f"PYTHONHASHSEED={seed}"
            self.assertEqual(processes[seed].returncode, 0, msg=f"{context}:\n{stderr}")
            results[seed] = result = json.loads(stdout.strip().splitlines()[-1])
            self.assertEqual(result["spec_hash"], expected, msg=context)
            self.assertEqual(result["render_sha256"], expected, msg=context)
            self.assertEqual(result["file_access"], [], msg=f"{context}: the first render or hash accessed files")
        self.assertEqual(results["0"]["hash_randomization"], 0)  # the variable reached the child
        probes = {seed: result["str_hash"] for seed, result in results.items()}
        self.assertEqual(len(set(probes.values())), len(seeds), msg=probes)

    def test_rendering_and_hashing_open_no_file(self):
        """An audit hook records file opens and directory listings: none during
        render_scenario_spec and spec_hash; only the target's open during
        write_scenario_spec; and the open of a CSV read with pandas, so the hook
        does see a data load. (A process's first render is checked in fresh
        processes by the hash-seed test.)"""
        import hashlib

        from scenarios.spec import render_scenario_spec, spec_hash, write_scenario_spec

        (text, digest), events = self._file_access(lambda: (render_scenario_spec(), spec_hash()))
        self.assertEqual(events, [], msg="render_scenario_spec or spec_hash accessed files")
        self.assertEqual(digest, hashlib.sha256(text.encode("utf-8")).hexdigest())

        with tempfile.TemporaryDirectory() as root:
            target = os.path.join(root, "new folder", "SCENARIO_SPEC.md")
            returned, events = self._file_access(write_scenario_spec, target)
            self.assertEqual(returned, digest)
            self.assertEqual(_p11_accessed(events), {("open", os.path.normcase(os.path.abspath(target)))}, msg=events)

            data_file = os.path.join(root, "rows.csv")
            with open(data_file, "w", encoding="utf-8") as handle:
                handle.write("tier,z\nfar,2.5\n")
            frame, events = self._file_access(pd.read_csv, data_file)
            self.assertEqual(frame.shape, (1, 2))
            self.assertIn(("open", os.path.normcase(os.path.abspath(data_file))), _p11_accessed(events))


class TestSpecRegistryUnit(unittest.TestCase):
    """the frozen pre-registration in ``scenarios.spec``.

    Components name registry measures, valid groups and valid directions;
    unknown names raise SpecificationError at construction, before any data is
    loaded; primary counts are A 4, B 4, C 4, D 2, E 3, F 4; the Scenario C and
    E groups follow their definitions; margins follow the frozen rule The
    expected tables are copied from design.md ("Pre-registered components per
    scenario", "Measure registry", "Access-mechanism signatures"), not read
    from the module.

    _Requirements: 2.1, 2.2, 2.5, 2.7, 2.8, 2.9_
    """

    EXPECTED_SCENARIOS = (
        ("A", "Ordinary hot streak"),
        ("B", "Unexpected breakout"),
        ("C", "Delayed defensive recognition"),
        ("D", "Defensive overreaction"),
        ("E", "Confidence without improved efficiency"),
        ("F", "Successful defensive adaptation"),
    )

    # (scenario, role, primary, measure, comparison, baseline, direction)
    EXPECTED_COMPONENTS = (
        # A. Ordinary: ordinary vs reference, no change anywhere.
        ("A", "defense", True, "touch_defender_distance", "ordinary", "reference", "no_change"),
        ("A", "defense", True, "aggressive_pick_coverage", "ordinary", "reference", "no_change"),
        ("A", "offense", True, "p_primary", "ordinary", "reference", "no_change"),
        ("A", "offense", True, "self_created", "ordinary", "reference", "no_change"),
        # B. Breakout: far vs reference.
        ("B", "defense", True, "touch_defender_distance", "far", "reference", "no_change"),
        ("B", "defense", True, "n_def_within_6ft_start", "far", "reference", "no_change"),
        ("B", "offense", True, "self_created", "far", "reference", "increase"),
        ("B", "offense", True, "p_primary", "far", "reference", "decrease"),
        # C. Delayed recognition: early vs reference, late vs early.
        ("C", "defense", True, "shot_defender_distance", "early", "reference", "not_lower"),
        ("C", "defense", True, "shot_defender_distance", "late", "early", "decrease"),
        ("C", "offense", True, "p_primary", "early", "reference", "not_lower"),
        ("C", "offense", True, "contested", "late", "early", "increase"),
        # D. Overreaction: moderate vs reference. The table names the secondary
        # measures (the four other access measures, release time, pass-out
        # rate); their directions follow the scenario's "fewer touches, quicker
        # shots, or passes out of opportunities".
        ("D", "defense", True, "denial_share", "moderate", "reference", "increase"),
        ("D", "offense", True, "any_touch", "moderate", "reference", "decrease"),
        ("D", "offense", False, "touch_count", "moderate", "reference", "decrease"),
        ("D", "offense", False, "touches_per_100_poss", "moderate", "reference", "decrease"),
        ("D", "offense", False, "first_touch_hazard", "moderate", "reference", "decrease"),
        ("D", "offense", False, "passes_received", "moderate", "reference", "decrease"),
        ("D", "offense", False, "release_time", "moderate", "reference", "decrease"),
        ("D", "offense", False, "passed_out", "moderate", "reference", "increase"),
        # E. Confidence without efficiency: streak_low_z vs reference_no_streak.
        ("E", "defense", True, "touch_defender_distance", "streak_low_z", "reference_no_streak", "no_change"),
        ("E", "offense", True, "self_created", "streak_low_z", "reference_no_streak", "increase"),
        ("E", "offense", True, "p_primary", "streak_low_z", "reference_no_streak", "decrease"),
        ("E", "offense", False, "current_residual", "streak_low_z", "reference_no_streak", "not_higher"),
        # F. Successful adaptation: far vs reference.
        ("F", "defense", True, "touch_defender_distance", "far", "reference", "decrease"),
        ("F", "offense", True, "catch_and_shoot", "far", "reference", "increase"),
        ("F", "offense", True, "self_created", "far", "reference", "decrease"),
        ("F", "offense", True, "catch_dist_to_hoop", "far", "reference", "increase"),
    )

    # measure -> (panel, family)
    EXPECTED_MEASURES = {
        "p_primary": ("shot", "gaussian"),
        "self_created": ("shot", "binomial"),
        "catch_and_shoot": ("shot", "binomial"),
        "contested": ("shot", "binomial"),
        "shot_defender_distance": ("shot", "gaussian"),
        "current_residual": ("shot", "gaussian"),
        "catch_dist_to_hoop": ("touch", "gaussian"),
        "touch_defender_distance": ("touch", "gaussian"),
        "n_def_within_6ft_start": ("touch", "poisson"),
        "aggressive_pick_coverage": ("touch", "binomial"),
        "passed_out": ("touch", "binomial"),
        "release_time": ("touch", "gaussian"),
        "any_touch": ("opportunity", "binomial"),
        "touch_count": ("opportunity", "poisson"),
        "touches_per_100_poss": ("player_possession", "poisson"),
        "first_touch_hazard": ("person_second", "binomial"),
        "passes_received": ("opportunity", "poisson"),
        "denial_share": ("opportunity", "gaussian"),
        "passes_per_open_second": ("opportunity", "poisson"),
    }

    # (mechanism, access, off-ball pressure, passes per open second, access after lineup control)
    EXPECTED_MECHANISMS = (
        ("restriction", "decrease", "increase", "no_change", "stays"),
        ("teammate_choice", "decrease", "no_change", "decrease", "stays"),
        ("fewer_opportunities", "decrease", "no_change", "no_change", "shrinks_half"),
    )

    # Tier values of the group grids; None is an undefined tier (fewer than 3
    # prior shots or a zero variance sum).
    GRID_TIERS = ("reference", "ordinary", "moderate", "far", None)

    # (case, class, arguments, the unknown name, a valid name for the same slot)
    BAD_NAMES = (
        ("unknown measure", "Component",
         ("A", "offense", True, "no_such_measure", "ordinary", "reference", "no_change"),
         "no_such_measure", "p_primary"),
        ("misspelt measure", "Component",
         ("B", "defense", True, "n_def_within_6ft", "far", "reference", "no_change"),
         "n_def_within_6ft", "n_def_within_6ft_start"),
        ("unknown comparison group", "Component",
         ("A", "offense", True, "p_primary", "scorching", "reference", "no_change"), "scorching", "ordinary"),
        ("unknown baseline group", "Component",
         ("A", "offense", True, "p_primary", "ordinary", "Reference", "no_change"), "Reference", "reference"),
        ("unknown direction", "Component",
         ("B", "offense", True, "self_created", "far", "reference", "up"), "up", "increase"),
        ("misspelt direction", "Component",
         ("E", "offense", False, "current_residual", "streak_low_z", "reference_no_streak", "not-higher"),
         "not-higher", "not_higher"),
        ("unknown tier", "GroupPredicate", ("scorching", ("blazing",)), "blazing", "far"),
        ("misspelt tier", "GroupPredicate", ("hot", ("moderate", "Far")), "Far", "far"),
        ("unknown count column", "GroupPredicate",
         ("hot", ("far",), (("prior_misses", ">=", 2),)), "prior_misses", "prior_makes"),
        ("unknown signature direction", "MechanismSignature",
         ("restriction", "down", "increase", "no_change", "stays"), "down", "decrease"),
    )

    # Run in a fresh interpreter (argv[1] = workspace root, BAD_NAMES as JSON on
    # stdin). An audit hook records file opens and directory listings while
    # scenarios.spec is imported and while each BAD_NAMES object is constructed;
    # one JSON line reports them with the construction results.
    NO_DATA_SCRIPT = """\
        import json, os, site, sys
        sys.path[:0] = [sys.argv[1], os.path.join(sys.argv[1], "src")]
        cases = json.loads(sys.stdin.read())
        watched = frozenset(("open", "os.listdir", "os.scandir", "glob.glob", "glob.glob/2"))
        events, phase = [], ["import"]

        def hook(event, args):
            if event in watched and phase[0] != "report":
                events.append((phase[0], event, args[0] if args else None))

        sys.addaudithook(hook)
        import scenarios.spec as spec

        phase[0] = "construct"
        results = []
        for label, cls, args, bad, good in cases:
            try:
                getattr(spec, cls)(*args)
            except Exception as exc:
                results.append([label, type(exc).__name__, isinstance(exc, spec.SpecificationError), str(exc)])
            else:
                results.append([label, None, False, ""])
        phase[0] = "report"

        def path_text(value):
            try:
                return os.fsdecode(os.fspath(value))
            except TypeError:  # a file descriptor or no path
                return None

        libraries = {sys.prefix, sys.base_prefix, sys.exec_prefix, site.getusersitepackages(), *site.getsitepackages()}
        print(json.dumps({
            "cwd": os.getcwd(),
            "library_dirs": sorted(libraries),
            "events": [[p, e, path_text(a)] for p, e, a in events],
            "results": results,
        }))
        """

    @staticmethod
    def _under(path, directory):
        """True when ``path`` is ``directory`` or lies inside it."""
        path = os.path.normcase(os.path.abspath(path))
        directory = os.path.normcase(os.path.abspath(directory))
        try:
            return os.path.commonpath([path, directory]) == directory
        except ValueError:  # on different drives
            return False

    @classmethod
    def _reads_data(cls, event, path, root, libraries):
        """True when an audited open or directory listing reads or looks for data.

        Interpreter and site-packages files never count (numpy reads its own
        dist-info at import). Inside the workspace, opening anything but Python
        source or bytecode counts, and so does listing or globbing outside the
        Python packages: the import system lists only the root and package
        directories.
        """
        if path is None or not cls._under(path, root) or any(cls._under(path, d) for d in libraries):
            return False
        relative = os.path.relpath(os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(root)))
        parts = relative.split(os.sep)
        if event == "open":
            return "__pycache__" not in parts and os.path.splitext(path)[1].lower() not in (".py", ".pyc")
        if parts[0] == "src":  # src/ is an import root: its packages are libraries too
            return len(parts) > 1 and not os.path.isfile(os.path.join(root, "src", parts[1], "__init__.py"))
        return relative != os.curdir and not os.path.isfile(os.path.join(root, parts[0], "__init__.py"))

    @staticmethod
    def _replace_name(value, bad, good):
        """``value`` with every element equal to ``bad``, in nested tuples too, replaced by ``good``."""
        if isinstance(value, tuple):
            return tuple(TestSpecRegistryUnit._replace_name(v, bad, good) for v in value)
        return good if value == bad else value

    @staticmethod
    def _immutable(value):
        """True for scalars, components and tuples of them at any depth."""
        from scenarios.spec import Component

        if isinstance(value, tuple):
            return all(TestSpecRegistryUnit._immutable(v) for v in value)
        return value is None or isinstance(value, (str, bool, int, float, Component))

    def _memberships(self, label, rows):
        """Membership of each row in group ``label``, the same in every call mode.

        The predicate is called on each row as a dict and as a DataFrame row
        (each must return a bool), and on the DataFrame, on a dict of column
        arrays and, with ``suffix="_q"``, on suffixed columns beside unsuffixed
        all-missing decoys (each must return a boolean array).
        """
        from scenarios.spec import GROUP_PREDICATES

        predicate = GROUP_PREDICATES[label]
        frame = pd.DataFrame(rows)
        single = []
        for i, row in enumerate(rows):
            result = predicate(row)
            self.assertIsInstance(result, bool, msg=f"{label} on {row}")
            self.assertIs(predicate(frame.iloc[i]), result, msg=f"{label} on DataFrame row {i}: {row}")
            single.append(result)
        arrays = {
            name: np.array([row[name] for row in rows], dtype=object if name == "tier" else None)
            for name in frame.columns
        }
        decoyed = frame.add_suffix("_q").assign(tier=None, prior_makes=np.nan, prior_make_streak=np.nan)
        for how, result in (
            ("the DataFrame", predicate(frame)),
            ("column arrays", predicate(arrays)),
            ("suffixed columns", predicate(decoyed, suffix="_q")),
        ):
            self.assertIsInstance(result, np.ndarray, msg=f"{label} on {how}")
            self.assertEqual(result.dtype, np.bool_, msg=f"{label} on {how}")
            self.assertEqual(result.tolist(), single, msg=f"{label} on {how}")
        return single

    def test_every_component_references_a_registry_measure_valid_groups_and_a_direction(self):
        """Each of the 28 components names a MEASURE_REGISTRY measure, two different
        GROUP_PREDICATES groups built on the four tiers, and one of the five
        directions; Scenario B's n_def_within_6ft_start and Scenario E's
        current_residual components are among them."""
        from scenarios.spec import COMPONENTS, DIRECTIONS, GROUP_PREDICATES, MEASURE_REGISTRY, PANELS

        tiers = {"reference", "ordinary", "moderate", "far"}
        self.assertEqual(DIRECTIONS, ("increase", "decrease", "no_change", "not_lower", "not_higher"))
        self.assertEqual(set(PANELS), {"shot", "touch", "opportunity", "player_possession", "person_second"})
        self.assertEqual(set(GROUP_PREDICATES), tiers | {"early", "late", "streak_low_z", "reference_no_streak"})
        for label, predicate in GROUP_PREDICATES.items():
            with self.subTest(group=label):
                self.assertEqual(predicate.label, label)
                self.assertTrue(predicate.tiers)
                self.assertLessEqual(set(predicate.tiers), tiers)
        for name, measure in MEASURE_REGISTRY.items():
            with self.subTest(measure=name):
                self.assertEqual(measure.name, name)
                self.assertIn(measure.panel, PANELS)

        self.assertEqual(len(COMPONENTS), 28)
        for c in COMPONENTS:
            with self.subTest(component=c.id):
                self.assertIn(c.measure, MEASURE_REGISTRY)
                self.assertIn(c.comparison, GROUP_PREDICATES)
                self.assertIn(c.baseline, GROUP_PREDICATES)
                self.assertNotEqual(c.comparison, c.baseline)
                self.assertIn(c.direction, DIRECTIONS)

        def found(scenario, measure):
            return [(c.primary, c.role, c.comparison, c.baseline, c.direction)
                    for c in COMPONENTS if c.scenario == scenario and c.measure == measure]

        # Scenario B: defenders within 6 ft at touch start, primary, no change.
        self.assertEqual(found("B", "n_def_within_6ft_start"), [(True, "defense", "far", "reference", "no_change")])
        n_def = MEASURE_REGISTRY["n_def_within_6ft_start"]
        self.assertEqual((n_def.panel, n_def.family), ("touch", "poisson"))
        # Scenario E: the current residual, secondary, not higher.
        self.assertEqual(
            found("E", "current_residual"), [(False, "offense", "streak_low_z", "reference_no_streak", "not_higher")]
        )
        residual = MEASURE_REGISTRY["current_residual"]
        self.assertEqual((residual.panel, residual.family), ("shot", "gaussian"))

    def test_components_match_the_design_table(self):
        """Scenario ids and names in order, and each scenario's components with
        their role, primary flag, groups and direction, equal the design table;
        each scenario's group condition names the groups its components use."""
        from scenarios.spec import COMPONENTS, SCENARIOS

        self.assertEqual([(s.id, s.name) for s in SCENARIOS], list(self.EXPECTED_SCENARIOS))
        self.assertEqual(COMPONENTS, tuple(c for s in SCENARIOS for c in s.components))
        for s in SCENARIOS:
            with self.subTest(scenario=s.id):
                actual = [(s.id, c.role, c.primary, c.measure, c.comparison, c.baseline, c.direction)
                          for c in s.components]
                expected = [row for row in self.EXPECTED_COMPONENTS if row[0] == s.id]
                self.assertEqual(sorted(actual), sorted(expected))
                self.assertTrue(all(c.scenario == s.id for c in s.components))
                for label in {group for c in s.components for group in (c.comparison, c.baseline)}:
                    self.assertIn(label, s.tier_condition)
        ids = [c.id for c in COMPONENTS]
        self.assertEqual(len(set(ids)), len(self.EXPECTED_COMPONENTS))
        for c in COMPONENTS:
            self.assertEqual(c.id, f"{c.scenario}.{c.measure}.{c.comparison}_vs_{c.baseline}")

    def test_primary_counts_and_planted_count_mismatches(self):
        """Primary counts are A 4, B 4, C 4, D 2, E 3, F 4 (21) and secondary D 6,
        E 1. check_primary_counts and validate_specification raise on modified
        copies of SCENARIOS, built as new objects, so the module's stay intact."""
        import dataclasses

        from scenarios.spec import (
            MECHANISMS,
            N_PRIMARY_COMPONENTS,
            PRIMARY_COUNTS,
            SCENARIOS,
            SpecificationError,
            check_primary_counts,
            validate_specification,
        )

        expected = {"A": 4, "B": 4, "C": 4, "D": 2, "E": 3, "F": 4}
        self.assertEqual({s.id: len(s.primary_components) for s in SCENARIOS}, expected)
        self.assertEqual(
            {s.id: len(s.secondary_components) for s in SCENARIOS}, {"A": 0, "B": 0, "C": 0, "D": 6, "E": 1, "F": 0}
        )
        self.assertEqual(dict(PRIMARY_COUNTS), expected)
        self.assertEqual(N_PRIMARY_COMPONENTS, 21)
        self.assertEqual(sum(len(s.primary_components) for s in SCENARIOS), 21)
        check_primary_counts(SCENARIOS)
        validate_specification(SCENARIOS, MECHANISMS)

        replace = dataclasses.replace
        by_id = {s.id: s for s in SCENARIOS}
        a, d = by_id["A"].components, by_id["D"].components
        d_primary = next(c for c in d if c.primary)
        d_secondary = next(c for c in d if not c.primary)

        def planted(**components):
            """SCENARIOS with the named scenarios rebuilt as new Scenario objects."""
            return tuple(
                replace(s, components=tuple(components[s.id])) if s.id in components else s for s in SCENARIOS
            )

        cases = {
            "D drops a primary component (D 1)": planted(D=[c for c in d if c is not d_primary]),
            "D promotes a secondary component (D 3)": planted(
                D=[replace(c, primary=True) if c is d_secondary else c for c in d]
            ),
            "A demotes a primary component (A 3, 20 in total)": planted(A=[replace(a[0], primary=False), *a[1:]]),
            "a primary component moves from A to D (A 3, D 3, still 21)": planted(
                A=a[1:], D=[*d, replace(a[0], scenario="D")]
            ),
            "Scenario F is missing": SCENARIOS[:-1],
        }
        for label, scenarios in cases.items():
            with self.subTest(label):
                with self.assertRaises(SpecificationError):
                    check_primary_counts(scenarios)
                with self.assertRaises(SpecificationError):
                    validate_specification(scenarios, MECHANISMS)
        # The module's own objects are unchanged.
        self.assertEqual({s.id: len(s.primary_components) for s in SCENARIOS}, expected)
        check_primary_counts(SCENARIOS)

    def test_unknown_names_raise_specification_error_at_construction(self):
        """Each BAD_NAMES object raises SpecificationError (a ValueError) that names
        the unknown name; with that one name corrected the same arguments construct."""
        import scenarios.spec as spec

        self.assertTrue(issubclass(spec.SpecificationError, ValueError))
        for label, cls, args, bad, good in self.BAD_NAMES:
            with self.subTest(label):
                constructor = getattr(spec, cls)
                with self.assertRaises(spec.SpecificationError) as caught:
                    constructor(*args)
                self.assertIn(repr(bad), str(caught.exception))
                constructor(*self._replace_name(args, bad, good))

    def test_unknown_names_raise_before_any_data_is_loaded(self):
        """In a fresh interpreter with an audit hook: importing scenarios.spec, which
        builds and validates the whole specification, opens and lists no data,
        and constructing each BAD_NAMES object raises SpecificationError without
        opening or listing anything."""
        import json
        import subprocess
        import sys
        import textwrap

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        process = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(self.NO_DATA_SCRIPT), root],
            input=json.dumps(self.BAD_NAMES), cwd=root, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=300,
        )
        self.assertEqual(process.returncode, 0, msg=process.stderr)
        report = json.loads(process.stdout.strip().splitlines()[-1])
        libraries = [d for d in report["library_dirs"] if not self._under(root, d)]
        events = [
            (phase, event, None if path is None else os.path.join(report["cwd"], path))
            for phase, event, path in report["events"]
        ]
        imported = [(event, path) for phase, event, path in events if phase == "import"]

        # The hook was live during the import: it saw scenarios/spec being read.
        self.assertTrue(any(
            event == "open" and path is not None and self._under(path, os.path.join(root, "src", "scenarios"))
            and os.path.basename(path).startswith("spec.")
            for event, path in imported
        ), msg="the audit hook did not see scenarios.spec being imported")
        # The check would catch a read of, or a search for, the data files.
        for event, path in (
            ("open", os.path.join(root, "Data", "data", "matches.json")),
            ("open", os.path.join(root, HOTNESS_PATH)),
            ("os.scandir", os.path.join(root, "Data", "data", "matches")),
        ):
            self.assertTrue(self._reads_data(event, path, root, libraries), msg=f"{event} {path}")

        data = [(event, path) for event, path in imported if self._reads_data(event, path, root, libraries)]
        self.assertEqual(data, [], msg="importing scenarios.spec read or searched for data")
        constructing = [(event, path) for phase, event, path in events if phase == "construct"]
        self.assertEqual(constructing, [], msg="constructing an object with an unknown name accessed files")

        self.assertEqual([result[0] for result in report["results"]], [case[0] for case in self.BAD_NAMES])
        for (label, _, _, bad, _), (_, raised, is_specification_error, message) in zip(
            self.BAD_NAMES, report["results"]
        ):
            with self.subTest(label):
                self.assertTrue(is_specification_error, msg=f"raised {raised}, not SpecificationError")
                self.assertIn(repr(bad), message)

    def test_scenario_c_groups_split_moderate_and_far_rows_by_prior_makes(self):
        """Grid of tier (four tiers and undefined) x prior makes 0-8, each with a
        prior make streak of 0 and of the makes: early = moderate or far with 2
        or 3 prior makes, late = moderate or far with 4 or more; moderate or far
        rows with 0 or 1 prior makes are in neither (nor in the reference
        baseline); the streak plays no part; an undefined tier is in no group."""
        from scenarios.spec import GROUP_PREDICATES

        rows = [
            {"tier": tier, "prior_makes": makes, "prior_make_streak": streak}
            for tier in self.GRID_TIERS for makes in range(9) for streak in sorted({0, makes})
        ]
        early = self._memberships("early", rows)
        late = self._memberships("late", rows)
        reference = self._memberships("reference", rows)
        for row, in_early, in_late, in_reference in zip(rows, early, late, reference):
            tier, makes = row["tier"], row["prior_makes"]
            hot = tier in ("moderate", "far")
            with self.subTest(**row):
                self.assertEqual(in_early, hot and makes in (2, 3))
                self.assertEqual(in_late, hot and makes >= 4)
                self.assertEqual(in_reference, tier == "reference")
                if hot and makes < 2:
                    self.assertFalse(in_early or in_late or in_reference)
        undefined = [row for row in rows if row["tier"] is None]
        for label in GROUP_PREDICATES:
            with self.subTest(group=label):
                self.assertFalse(any(self._memberships(label, undefined)))

    def test_scenario_e_groups_are_disjoint_and_match_their_definitions(self):
        """Grid of tier (four tiers and undefined) x prior make streak 0-6:
        streak_low_z = reference or ordinary with a streak of 2 or more,
        reference_no_streak = reference with a streak below 2, and no row is in
        both."""
        from scenarios.spec import GROUP_PREDICATES

        rows = [
            # prior_makes = streak + 2, never below the streak: a predicate that
            # read prior_makes instead of the streak would misplace streaks 0 and 1.
            {"tier": tier, "prior_make_streak": streak, "prior_makes": streak + 2}
            for tier in self.GRID_TIERS for streak in range(7)
        ]
        comparison = self._memberships("streak_low_z", rows)
        baseline = self._memberships("reference_no_streak", rows)
        for row, in_comparison, in_baseline in zip(rows, comparison, baseline):
            tier, streak = row["tier"], row["prior_make_streak"]
            with self.subTest(tier=tier, prior_make_streak=streak):
                self.assertEqual(in_comparison, tier in ("reference", "ordinary") and streak >= 2)
                self.assertEqual(in_baseline, tier == "reference" and streak < 2)
                self.assertFalse(in_comparison and in_baseline)
        self.assertEqual((sum(comparison), sum(baseline)), (10, 2))  # 2 tiers x streaks 2-6; reference x 0-1
        self.assertFalse(GROUP_PREDICATES["streak_low_z"].overlaps(GROUP_PREDICATES["reference_no_streak"]))

    def test_every_component_compares_two_disjoint_nonempty_groups(self):
        """On a grid of tier (four tiers and undefined) x prior makes 0-8 x prior
        make streak 0 up to the makes, each component's comparison and baseline
        groups share no row and both have members."""
        from scenarios.spec import COMPONENTS, GROUP_PREDICATES

        grid = pd.DataFrame([
            {"tier": tier, "prior_makes": makes, "prior_make_streak": streak}
            for tier in self.GRID_TIERS for makes in range(9) for streak in range(makes + 1)
        ])
        for c in COMPONENTS:
            with self.subTest(component=c.id):
                comparison = GROUP_PREDICATES[c.comparison](grid)
                baseline = GROUP_PREDICATES[c.baseline](grid)
                self.assertTrue(comparison.any() and baseline.any())
                both = grid[comparison & baseline]
                self.assertTrue(both.empty, msg=f"rows in both groups:\n{both}")

    def test_margins_follow_requirement_9_16_and_the_rate_has_its_offset(self):
        """Every registry measure has the design's panel and family and its family's
        margin: 0.10 outcome SD for gaussian, log(1.25) for binomial and poisson
        (a ratio between 0.80 and 1.25). Only passes_per_open_second has an
        offset, open_seconds, a column of the opportunity panel."""
        import math

        from scenarios.spec import DEFAULT_MARGINS, MEASURE_REGISTRY, PANEL_COLUMNS

        self.assertEqual({name: (m.panel, m.family) for name, m in MEASURE_REGISTRY.items()}, self.EXPECTED_MEASURES)
        margins = {"gaussian": 0.10, "binomial": math.log(1.25), "poisson": math.log(1.25)}
        self.assertEqual(set(DEFAULT_MARGINS), set(margins))
        for family, margin in margins.items():
            self.assertAlmostEqual(DEFAULT_MARGINS[family], margin, delta=1e-12, msg=family)
        for name, m in MEASURE_REGISTRY.items():
            with self.subTest(measure=name):
                self.assertAlmostEqual(m.margin, margins[m.family], delta=1e-12)
                if m.family != "gaussian":
                    self.assertAlmostEqual(math.exp(-m.margin), 0.80, places=12)
                    self.assertAlmostEqual(math.exp(m.margin), 1.25, places=12)
        offsets = {name: m.offset for name, m in MEASURE_REGISTRY.items() if m.offset is not None}
        self.assertEqual(offsets, {"passes_per_open_second": "open_seconds"})
        self.assertIn("open_seconds", PANEL_COLUMNS["opportunity"])

    def test_mechanism_signatures_match_the_design_table(self):
        """The three access-mechanism signatures, and the diagnostic's trigger: any
        touch or touches per 100 possessions, for the moderate or far tier."""
        from scenarios.spec import MECHANISM_TRIGGER_MEASURES, MECHANISM_TRIGGER_TIERS, MECHANISMS

        actual = [
            (s.mechanism, s.access, s.off_ball_pressure, s.passes_per_open_second, s.access_after_lineup)
            for s in MECHANISMS
        ]
        self.assertCountEqual(actual, self.EXPECTED_MECHANISMS)
        self.assertEqual(MECHANISM_TRIGGER_MEASURES, ("any_touch", "touches_per_100_poss"))
        self.assertEqual(MECHANISM_TRIGGER_TIERS, ("moderate", "far"))

    def test_specification_objects_are_frozen(self):
        """Scenarios, components, measures, groups and mechanism signatures reject
        attribute assignment and hold only scalars and tuples; the registries are
        read-only mappings."""
        import dataclasses

        from scenarios.spec import (
            COMPONENTS,
            DEFAULT_MARGINS,
            GROUP_PREDICATES,
            MEASURE_REGISTRY,
            MECHANISMS,
            PRIMARY_COUNTS,
            SCENARIOS,
        )

        for collection in (SCENARIOS, COMPONENTS, MECHANISMS):
            self.assertIsInstance(collection, tuple)
        objects = (*SCENARIOS, *COMPONENTS, *MEASURE_REGISTRY.values(), *GROUP_PREDICATES.values(), *MECHANISMS)
        for obj in objects:
            for field in dataclasses.fields(obj):
                value = getattr(obj, field.name)
                with self.subTest(object=repr(obj)[:80], field=field.name):
                    with self.assertRaises(dataclasses.FrozenInstanceError):
                        setattr(obj, field.name, value)  # the same value, so a success changes nothing
                    self.assertTrue(self._immutable(value), msg=f"{type(value).__name__}: {value!r}")
        for mapping in (MEASURE_REGISTRY, GROUP_PREDICATES, PRIMARY_COUNTS, DEFAULT_MARGINS):
            key = next(iter(mapping))
            with self.assertRaises(TypeError):
                mapping[key] = mapping[key]


def _u5_shot_locations(rng, n):
    """``n`` shot locations (ft) spread over the offensive half court, the negative-x side."""
    return np.column_stack([rng.uniform(-47.0, -2.0, n), rng.uniform(-24.0, 24.0, n)])


def _u5_frame(frame_idx, home=(), away=()):
    """A tracking frame laid out as ``permutation.tracking._load_event_frames`` returns it.

    ``home`` and ``away`` hold ``(playerId, x, y)`` triples in feet.
    """
    def players(entries):
        return [{"playerId": player_id, "xyz": [x, y, 0.0]} for player_id, x, y in entries]

    return {"frameIdx": frame_idx, "homePlayers": players(home), "awayPlayers": players(away)}


def _u5_touch(touch_id, chance_id, player_id, start_frame, location=(-30.0, 1.0), outcomes=("PASS",),
              led_to_shot=False):
    """A ``touches`` record with the fields ``touch_base_panel`` and ``attach_touch_measures`` read."""
    return {
        "id": touch_id, "chanceId": chance_id, "possessionId": f"pos-{chance_id}", "period": 1,
        "startFrame": start_frame, "startGameClock": 500.0, "playerId": player_id,
        "touchTime": 2.0, "numDribbles": 1, "ledToShot": led_to_shot,
        "location": None if location is None else list(location),
        "outcomes": None if outcomes is None else list(outcomes),
    }


def _u5_chance(chance_id, def_player_ids, quality_index=4):
    """A ``chances`` record with its listed defenders (``defPlayerIds``)."""
    return {
        "id": chance_id, "startType": "halfcourt", "defPlayerIds": list(def_player_ids),
        "qualityIndex": quality_index,
    }


def _u5_pick(touch_id, handler_id, bhr_def_type, scr_def_type):
    """A ``picks`` record: its touch, its ball handler and the coverage on handler and screener."""
    return {
        "touchId": touch_id, "ballhandlerId": handler_id,
        "bhrDefType": bhr_def_type, "scrDefType": scr_def_type,
    }


def _u5_game(touches, chances, closeouts=(), picks=(), drives=(), isolations=()):
    """One game's dynamic events: the tables the touch panel reads, with no shots."""
    return {
        "touches": list(touches),
        "chances": list(chances),
        "chance_players": [
            {"chanceId": t["chanceId"], "playerId": t["playerId"], "minutesPlayedBefore": 10.0}
            for t in touches
        ],
        "shots": [],
        "closeouts": list(closeouts),
        "picks": list(picks),
        "drives": list(drives),
        "isolations": list(isolations),
    }


def _u5_measures(events, frames_by_game, hoop_xy):
    """``attach_touch_measures`` on ``touch_base_panel(events)``, indexed by ``touchId``."""
    from scenarios.touch import attach_touch_measures, touch_base_panel

    panel = touch_base_panel(events)
    return attach_touch_measures(panel, events, frames_by_game, hoop_xy).set_index("touchId")


def _u5_same(actual, expected):
    """Cell match for the expected tables: NaN matches only NaN, None only None."""
    if expected is None:
        return actual is None
    if isinstance(expected, float) and np.isnan(expected):
        return isinstance(actual, (float, np.floating)) and bool(np.isnan(actual))
    return bool(actual == expected)


def _u5_hotness_events():
    """Dynamic events of the hotness stage games, found as ``scenarios.touch.load_touch_inputs`` finds them."""
    from ingest.config import MATCHES_DIR
    from ingest.loading import load_dynamic_events
    from permutation.tracking import TRACKING_SUFFIX, _find_dynamic_events_path

    games = sorted(int(g) for g in pd.read_csv(HOTNESS_PATH, usecols=["gameId"])["gameId"].unique())
    tracking = discover_tracking_files()
    events = {}
    for game in games:
        anchor = tracking.get(game) or os.path.join(MATCHES_DIR, str(game), f"{game}{TRACKING_SUFFIX}")
        events[game] = load_dynamic_events(_find_dynamic_events_path(game, anchor, MATCHES_DIR))
    return events


class TestTouchGeometryUnit(unittest.TestCase):
    """worked examples for ``scenarios.geometry`` and ``scenarios.touch``.

    The hoop fit recovers a planted hoop and raises when shot locations and
    distances disagree or the median residual reaches 0.5 ft; hand-placed
    players in synthetic tracking frames give known defender counts and
    distances; synthetic closeout, pick, drive and isolation records drive the
    touch flags; ``aggressive_pick_flag`` and ``passed_out_flag`` follow
    literal truth tables; and the action joins keep one row per touch.
    Expected values are worked out by hand in the comments, not recomputed
    with the module's formulas.

    _Requirements: 6.1, 6.2, 6.3, 6.6, 6.7, 6.8_
    """

    PLANTED_HOOP = (-41.2, 0.7)
    # The touch fixtures use a hoop at whole feet, so hand-computed distances are exact.
    HOOP = (-41.0, 1.0)

    # aggressive_pick_flag(pick, 10) for a pick whose ball handler is player 10.
    # Rows are bhrDefType and columns scrDefType, in PICK_SCR_COLUMNS order, over
    # the values listed in opendata-basketball/docs/data_dictionary/picks.md; None is a missing
    # value (also spelled NaN or empty text) and the string "none" is a real value.
    PICK_SCR_COLUMNS = ("none", "ice", "soft", "switch", "blitz", "show", None)
    AGGRESSIVE_PICK_TABLE = {
        "none": (False, False, False, False, True, True, None),
        "ice": (False, False, False, False, True, True, None),
        "switch": (False, False, False, False, True, True, None),
        "over": (False, False, False, False, True, True, None),
        "under": (False, False, False, False, True, True, None),
        "blitz": (True, True, True, True, True, True, True),
        None: (None, None, None, None, True, True, None),
    }
    # (ballhandlerId, then the flag for an aggressive, a passive and an unknown coverage)
    # with the coverages PICK_COVERAGES, for player 10.
    PICK_COVERAGES = (("blitz", "none"), ("ice", "soft"), ("ice", None))
    PICK_HANDLER_ROWS = (
        (10, True, False, None),
        (10.0, True, False, None),       # a float id is the same player
        (11, False, False, False),       # another player's pick never counts
        (None, None, False, None),       # an unknown handler is unknown unless the coverage is passive
        (np.nan, None, False, None),
    )

    # (outcomes, ledToShot) -> passed_out_flag; NaN is a missing value.
    PASSED_OUT_TABLE = (
        (["PASS"], False, 1.0),             # pass only
        (["PASS_SCR"], False, 1.0),         # pass to the screener
        (["PASS", "AST2"], False, 1.0),     # an assist is a pass out
        (["PASS", "TO"], False, 1.0),       # a pass that ends in a turnover
        (["PASS", "FOU_N"], False, 1.0),    # a non-shooting foul is not a shot
        (("PASS",), False, 1.0),            # any iterable of codes
        (["FGM"], False, 0.0),              # shot only
        (["FGX3"], False, 0.0),
        (["BLK", "FGX"], False, 0.0),
        (["PASS", "FGM"], False, 0.0),      # pass and shot
        (["PASS", "FGX3"], False, 0.0),
        (["PASS", "BLK"], False, 0.0),
        (["FOU_S"], False, 0.0),            # a shooting foul alone
        (["PASS", "FOU_S"], False, 0.0),    # a shooting foul counts as a shot
        (["TO"], False, 0.0),               # neither a pass nor a shot
        ([], False, 0.0),                   # no outcome codes
        (["PASS"], True, 0.0),              # ledToShot alone marks a shot
        (["PASS"], None, 1.0),              # a missing ledToShot leaves the codes to decide
        (["PASS"], np.nan, 1.0),
        (None, None, np.nan),               # outcomes missing
        (np.nan, None, np.nan),
        ("PASS", None, np.nan),             # bare text is not a list of codes
    )

    def _assert_rows(self, out, columns, expected):
        """``out`` (indexed by touchId) has exactly the expected touches, cell by cell."""
        self.assertCountEqual(out.index.tolist(), list(expected))
        for touch_id, row in expected.items():
            self.assertEqual(len(row), len(columns), msg=touch_id)
            for column, value in zip(columns, row):
                with self.subTest(touch=touch_id, column=column):
                    actual = out.loc[touch_id, column]
                    self.assertTrue(_u5_same(actual, value), msg=f"{actual!r}, expected {value!r}")

    # --- hoop fit --------------------------------------

    def test_fit_hoop_recovers_a_planted_hoop(self):
        """Distances measured from a planted hoop give that hoop back: to rounding error when
        they are exact, and within 0.01 ft under 0.02 ft of measurement noise."""
        from scenarios.geometry import dist_to_hoop, fit_hoop

        rng = np.random.default_rng(20260)
        planted = np.array(self.PLANTED_HOOP)
        locations = _u5_shot_locations(rng, 200)
        exact = np.hypot(locations[:, 0] - planted[0], locations[:, 1] - planted[1])

        hoop, median = fit_hoop(locations, exact)
        self.assertEqual(hoop.shape, (2,))
        self.assertIsInstance(median, float)
        np.testing.assert_allclose(hoop, planted, rtol=0, atol=1e-9)
        self.assertLess(median, 1e-9)
        np.testing.assert_allclose(dist_to_hoop(locations, hoop), exact, rtol=0, atol=1e-9)

        noisy = exact + rng.normal(0.0, 0.02, len(exact))
        hoop, median = fit_hoop(locations, noisy)
        np.testing.assert_allclose(hoop, planted, rtol=0, atol=0.01)
        # The median absolute value of N(0, 0.02 ft) noise is about 0.0135 ft.
        self.assertLess(median, 0.05)

    def test_inconsistent_distances_raise_hoop_fit_error(self):
        """Distances that do not belong to the shot locations raise HoopFitError (a
        ValueError): the same distances shuffled across shots, and distances measured to the
        far hoop, which the negative-x search cannot reach."""
        from scenarios.geometry import HoopFitError, fit_hoop

        self.assertTrue(issubclass(HoopFitError, ValueError))
        rng = np.random.default_rng(5)
        locations = _u5_shot_locations(rng, 200)
        planted = np.array(self.PLANTED_HOOP)
        far_hoop = planted * np.array([-1.0, 1.0])  # (41.2, 0.7)
        cases = {
            "shuffled": rng.permutation(np.hypot(*(locations - planted).T)),
            "far hoop": np.hypot(*(locations - far_hoop).T),
        }
        for name, distances in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(HoopFitError):
                    fit_hoop(locations, distances)

    def test_a_median_residual_at_the_threshold_raises(self):
        """The fit fails once the median absolute residual reaches 0.5 ft, exactly 0.5 included.

        Three locations 5, 10 and 13 ft from the hoop (-41, 1) appear twice each,
        once with a distance c ft too long and once c ft too short. A pair's errors
        cancel at the planted hoop, so the fit stays there, and the pair's absolute
        residuals are c - t and c + t for its small leftover t. The middle two of the
        six values come from one pair, so the median is c. With c = 0.5 every
        distance is an exact binary fraction and the subtractions are exact, so the
        median is exactly 0.5 ft wherever within 0.5 ft of the planted hoop the fit stops.
        """
        from scenarios.geometry import MAX_MEDIAN_ABS_RESIDUAL_FT, HoopFitError, fit_hoop

        self.assertEqual(MAX_MEDIAN_ABS_RESIDUAL_FT, 0.5)
        # 3-4-5, 6-8-10 and 5-12-13 triangles from (-41, 1).
        locations = np.repeat([[-38.0, 5.0], [-47.0, 9.0], [-36.0, -11.0]], 2, axis=0)
        true = np.repeat([5.0, 10.0, 13.0], 2)
        sign = np.tile([1.0, -1.0], 3)

        hoop, median = fit_hoop(locations, true + 0.45 * sign)
        np.testing.assert_allclose(hoop, self.HOOP, rtol=0, atol=1e-9)
        self.assertAlmostEqual(median, 0.45, places=9)

        hoop, median = fit_hoop(locations, true + 0.5 * sign, max_median_residual=np.inf)
        np.testing.assert_allclose(hoop, self.HOOP, rtol=0, atol=1e-9)
        self.assertEqual(median, 0.5)
        for c in (0.5, 0.55):
            with self.subTest(c=c):
                with self.assertRaises(HoopFitError):
                    fit_hoop(locations, true + c * sign)

    def test_positive_x_and_missing_shots_are_left_out_of_the_fit(self):
        """Shots at x >= 0 and shots with a missing location or distance are dropped by
        hoop_fit_mask, so adding them with wrong distances leaves the fit unchanged."""
        from scenarios.geometry import fit_hoop, hoop_fit_mask

        rng = np.random.default_rng(7)
        planted = np.array(self.PLANTED_HOOP)
        locations = _u5_shot_locations(rng, 40)
        distances = np.hypot(*(locations - planted).T) + rng.normal(0.0, 0.02, 40)
        extra_locations = np.array([
            [5.0, 2.0],       # positive x (a backcourt heave)
            [0.0, 3.0],       # on the half-court line: x is not negative
            [np.nan, 1.0],    # missing x
            [-20.0, np.nan],  # missing y
            [-10.0, 4.0],     # missing distance
            [30.0, -5.0],     # positive x
        ])
        extra_distances = np.array([3.0, 99.0, 10.0, 10.0, np.nan, 0.5])
        all_locations = np.vstack([locations[:15], extra_locations[:3], locations[15:], extra_locations[3:]])
        all_distances = np.concatenate([distances[:15], extra_distances[:3], distances[15:], extra_distances[3:]])

        expected_mask = np.r_[np.ones(15, bool), np.zeros(3, bool), np.ones(25, bool), np.zeros(3, bool)]
        np.testing.assert_array_equal(hoop_fit_mask(all_locations, all_distances), expected_mask)
        hoop, median = fit_hoop(all_locations, all_distances)
        clean_hoop, clean_median = fit_hoop(locations, distances)
        np.testing.assert_array_equal(hoop, clean_hoop)
        self.assertEqual(median, clean_median)
        np.testing.assert_allclose(hoop, planted, rtol=0, atol=0.02)

    def test_malformed_hoop_inputs_raise_value_error(self):
        """Malformed input raises a plain ValueError, not HoopFitError."""
        from scenarios.geometry import MIN_SHOTS_FOR_HOOP_FIT, HoopFitError, fit_hoop

        self.assertEqual(MIN_SHOTS_FOR_HOOP_FIT, 3)
        planted = np.array(self.PLANTED_HOOP)
        locations = np.array([[-30.0, 5.0], [-35.0, -8.0], [-20.0, 10.0], [-44.0, 3.0], [-25.0, -15.0]])
        distances = np.hypot(*(locations - planted).T)
        fit_hoop(locations, distances)  # the well-formed input fits
        line = np.array([[-40.0, -10.0], [-30.0, -5.0], [-20.0, 0.0], [-10.0, 5.0]])  # y = x / 2 + 10
        cases = {
            "locations not (n, 2)": (locations.ravel(), distances),
            "three coordinates": (np.column_stack([locations, np.zeros(5)]), distances),
            "fewer distances than locations": (locations, distances[:4]),
            "distances as a column": (locations, distances[:, None]),
            "a negative distance": (locations, np.where(np.arange(5) == 2, -1.0, distances)),
            "no shots": (np.empty((0, 2)), np.empty(0)),
            "two usable shots": (
                np.vstack([locations[:2], [[5.0, 1.0], [12.0, -3.0], [np.nan, 0.0]]]),
                np.concatenate([distances[:2], [46.0, 53.0, 41.0]]),
            ),
            "collinear locations": (line, np.hypot(*(line - planted).T)),
        }
        for name, (shot_location, shot_distance) in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError) as caught:
                    fit_hoop(shot_location, shot_distance)
                self.assertNotIsInstance(caught.exception, HoopFitError)

    def test_dist_to_hoop_shapes_and_values(self):
        """One point gives a float, an (n, 2) array an (n,) array, NaN gives NaN, and other
        shapes raise ValueError."""
        from scenarios.geometry import dist_to_hoop

        one = dist_to_hoop([-38.0, 5.0], self.HOOP)  # 3 ft across and 4 ft up from (-41, 1)
        self.assertIsInstance(one, float)
        self.assertEqual(np.ndim(one), 0)
        self.assertEqual(one, 5.0)
        points = np.array([[-38.0, 5.0], [-41.0, 1.0], [10.0, 1.0], [-41.0, -11.0], [np.nan, 1.0]])
        many = dist_to_hoop(points, self.HOOP)
        self.assertEqual(many.shape, (5,))
        np.testing.assert_array_equal(many, [5.0, 0.0, 51.0, 12.0, np.nan])
        self.assertTrue(np.isnan(dist_to_hoop([np.nan, 0.0], self.HOOP)))
        self.assertEqual(dist_to_hoop(np.empty((0, 2)), self.HOOP).shape, (0,))
        bad = (
            (np.zeros(3), self.HOOP),
            (np.zeros((4, 3)), self.HOOP),
            (np.zeros((2, 2, 2)), self.HOOP),
            ([-38.0, 5.0], (-41.0, 1.0, 0.0)),
        )
        for xy, hoop in bad:
            with self.subTest(xy_shape=np.shape(xy), hoop_shape=np.shape(hoop)):
                with self.assertRaises(ValueError):
                    dist_to_hoop(xy, hoop)

    # --- defender geometry at the touch start ----------------

    def test_defender_counts_and_distances_from_synthetic_frames(self):
        """Hand-placed players give known touch_defender_distance, n_def_within_6ft_start and
        second_def_dist_start. A defender exactly 6 ft away counts, teammates and players the
        chance does not list never count, and each unmeasurable touch records its reason."""
        nan = np.nan
        game1 = _u5_game(
            [
                _u5_touch("t-near", "c1", 10, 100, location=(-38.0, 5.0)),
                _u5_touch("t-none-near", "c1", 11, 200, location=(-41.0, 1.0)),
                _u5_touch("t-one", "c1", 12, 300, location=(10.0, 1.0)),
                _u5_touch("t-absent", "c1", 13, 400, location=None),
                _u5_touch("t-no-frame", "c1", 10, 500),
                _u5_touch("t-no-chance", "c-unknown", 10, 600),
                _u5_touch("t-none-listed", "c-empty", 10, 700),
                _u5_touch("t-none-in-frame", "c1", 10, 800),
            ],
            [_u5_chance("c1", (20, 21, 22, 23, 24)), _u5_chance("c-empty", ())],
        )
        game2 = _u5_game([_u5_touch("t-away", "c2", 30, 100)], [_u5_chance("c2", (40, 41, 42))])
        game3 = _u5_game([_u5_touch("t-game-without-frames", "c3", 50, 100)], [_u5_chance("c3", (60,))])
        frames = {
            1: {
                # Player 10 at (-10.5, 3.25). Defender 20 is 3 ft across and 4 ft up (5 ft);
                # 21 is 6 ft across (exactly 6 ft, counted); 22 is 6.125 ft below (not
                # counted); 23 is far away; 24 is not in the frame. Teammate 11 (0.5 ft) and
                # opponent 25 (1 ft), whom the chance does not list, are ignored.
                100: _u5_frame(
                    100,
                    home=[(10, -10.5, 3.25), (11, -10.0, 3.25)],
                    away=[(20, -7.5, 7.25), (21, -4.5, 3.25), (22, -10.5, -2.875),
                          (23, 20.0, 20.0), (25, -10.5, 4.25)],
                ),
                # Player 11 at the origin; the defenders are 7, 8 and 10 ft away.
                200: _u5_frame(200, home=[(11, 0.0, 0.0)], away=[(20, 7.0, 0.0), (21, 0.0, -8.0), (22, 6.0, 8.0)]),
                # One listed defender, 3 ft away, so there is no second-nearest defender.
                300: _u5_frame(300, home=[(12, -20.0, -5.0)], away=[(20, -20.0, -2.0)]),
                # Player 13 is not in the frame.
                400: _u5_frame(400, home=[(10, 0.0, 0.0)], away=[(20, 1.0, 0.0)]),
                # Frame 500 was not loaded.
                600: _u5_frame(600, home=[(10, 0.0, 0.0)], away=[(20, 1.0, 0.0)]),
                700: _u5_frame(700, home=[(10, 0.0, 0.0)], away=[(20, 1.0, 0.0)]),
                # Only players the chance does not list.
                800: _u5_frame(800, home=[(10, 0.0, 0.0), (11, 1.0, 0.0)], away=[(98, 2.0, 0.0), (99, 3.0, 0.0)]),
            },
            # The offense is under awayPlayers here: defender 40 is 4 ft away and 41 is 5 ft (3-4-5).
            2: {100: _u5_frame(100, home=[(40, 12.0, 0.0), (41, 16.0, -1.0)], away=[(30, 12.0, -4.0)])},
        }
        out = _u5_measures({1: game1, 2: game2, 3: game3}, frames, self.HOOP)

        self.assertEqual(out["tracking_frame_available"].dtype, bool)
        columns = (
            "touch_defender_distance", "n_def_within_6ft_start", "second_def_dist_start",
            "tracking_missing_reason", "tracking_frame_available", "catch_dist_to_hoop",
        )
        # catch_dist_to_hoop from the hoop (-41, 1): (-38, 5) is 5 ft away, (-41, 1) 0 ft
        # and the default (-30, 1) 11 ft; the backcourt catch (10, 1) is missing because
        # the measure covers frontcourt touches (x < 0) only.
        expected = {
            "t-near": (5.0, 2.0, 6.0, None, True, 5.0),
            "t-none-near": (7.0, 0.0, 8.0, None, True, 0.0),
            "t-one": (3.0, 1.0, nan, None, True, nan),
            "t-absent": (nan, nan, nan, "player_absent", True, nan),
            "t-no-frame": (nan, nan, nan, "no_frame", False, 11.0),
            "t-no-chance": (nan, nan, nan, "no_chance", True, 11.0),
            "t-none-listed": (nan, nan, nan, "no_defenders_listed", True, 11.0),
            "t-none-in-frame": (nan, nan, nan, "no_defender_in_frame", True, 11.0),
            "t-away": (4.0, 2.0, 5.0, None, True, 11.0),
            "t-game-without-frames": (nan, nan, nan, "no_frame", False, 11.0),
        }
        self._assert_rows(out, columns, expected)

    # --- action flags -----------------------------

    def test_action_records_drive_the_touch_flags(self):
        """Closeout, pick, drive and isolation records set the flags of their own touch only;
        records on another touch, without a touch, in another game or with another ball
        handler do not count."""
        nan = np.nan
        game1 = _u5_game(
            [
                _u5_touch("a-full", "c1", 10, 100, outcomes=["PASS"]),
                _u5_touch("a-other-handler", "c1", 10, 200, outcomes=[]),
                _u5_touch("a-none", "c1", 10, 300, outcomes=None),
                _u5_touch("a-show", "c1", 10, 400, outcomes=["FGM"], led_to_shot=True),
                _u5_touch("a-unknown", "c1", 10, 500, outcomes=["PASS", "FOU_S"]),
                _u5_touch("a-unknown-and-blitz", "c1", 10, 600, outcomes=["PASS_SCR"]),
                _u5_touch("a-no-handler", "c1", 10, 700, outcomes=["TO"]),
            ],
            [_u5_chance("c1", (20, 21))],
            closeouts=[
                {"touchId": "a-full", "touchDistance": 4.5},
                {"touchId": "a-full", "touchDistance": 7.25},
                {"touchId": "a-full", "touchDistance": None},
                {"touchId": "a-show", "touchDistance": None},
                {"touchId": "a-ghost", "touchDistance": 2.0},  # not a touch of the game
                {"touchId": None, "touchDistance": 3.0},       # no touch
            ],
            picks=[
                _u5_pick("a-full", 10, "ice", "none"),
                _u5_pick("a-full", 10, "blitz", "none"),
                _u5_pick("a-other-handler", 11, "blitz", "show"),
                _u5_pick("a-show", 10, "switch", "show"),
                _u5_pick("a-unknown", 10, None, "soft"),
                _u5_pick("a-unknown", 10, "ice", "soft"),
                _u5_pick("a-unknown-and-blitz", 10, None, "soft"),
                _u5_pick("a-unknown-and-blitz", 10, "over", "blitz"),
                _u5_pick("a-no-handler", None, "blitz", "none"),
                _u5_pick(None, 10, "blitz", "blitz"),           # no touch
            ],
            drives=[
                {"touchId": "a-full", "endType": "pullup"},
                {"touchId": "a-full", "endType": "kickout"},
                {"touchId": "a-other-handler", "endType": "pullup"},
                {"touchId": "a-show", "endType": None},
                {"touchId": "a-ghost", "endType": "kickout"},
            ],
            isolations=[{"touchId": "a-full"}, {"touchId": "b-1"}],  # b-1 is a touch of game 2
        )
        # Game 2's records name game 1's touch a-none; the join stays within the game.
        game2 = _u5_game(
            [_u5_touch("b-1", "c9", 30, 100, outcomes=["PASS", "TO"])],
            [_u5_chance("c9", (40,))],
            closeouts=[{"touchId": "a-none", "touchDistance": 1.0}],
            picks=[_u5_pick("a-none", 10, "blitz", "show")],
            drives=[{"touchId": "a-none", "endType": "kickout"}],
            isolations=[{"touchId": "a-none"}],
        )
        out = _u5_measures({1: game1, 2: game2}, {}, self.HOOP)

        columns = (
            "faced_closeout", "closeout_touch_dist", "has_pick", "aggressive_pick_coverage",
            "has_drive", "kickout_drive", "has_isolation", "passed_out",
        )
        expected = {
            # Three closeouts, the farthest 7.25 ft; an ice and a blitz pick; a pull-up and a
            # kick-out drive; an isolation; a pass.
            "a-full": (1.0, 7.25, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            # The blitz is on another ball handler's pick, so this player has no pick.
            "a-other-handler": (0.0, nan, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            # Only other games' records name it; its outcomes are missing.
            "a-none": (0.0, nan, 0.0, 0.0, 0.0, 0.0, 0.0, nan),
            # A show on the screener is aggressive; the closeout has no distance and the
            # drive no end type; a made shot is not a pass out.
            "a-show": (1.0, nan, 1.0, 1.0, 1.0, nan, 0.0, 0.0),
            # An unknown coverage beside a passive one leaves the flag unknown.
            "a-unknown": (0.0, nan, 1.0, nan, 0.0, 0.0, 0.0, 0.0),
            # Beside an aggressive one it does not.
            "a-unknown-and-blitz": (0.0, nan, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            # Without a ball handler, whether the pick is this player's is unknown.
            "a-no-handler": (0.0, nan, nan, nan, 0.0, 0.0, 0.0, 0.0),
            "b-1": (0.0, nan, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        }
        self._assert_rows(out, columns, expected)

    def test_aggressive_pick_coverage_truth_table(self):
        """aggressive_pick_flag over bhrDefType x scrDefType, then over the ball handler."""
        from scenarios.touch import aggressive_pick_flag

        missing_spellings = (None, np.nan, "")
        for bhr, row in self.AGGRESSIVE_PICK_TABLE.items():
            self.assertEqual(len(row), len(self.PICK_SCR_COLUMNS))
            for scr, expected in zip(self.PICK_SCR_COLUMNS, row):
                for bhr_value in missing_spellings if bhr is None else (bhr,):
                    for scr_value in missing_spellings if scr is None else (scr,):
                        with self.subTest(bhrDefType=bhr_value, scrDefType=scr_value):
                            pick = _u5_pick("t", 10, bhr_value, scr_value)
                            self.assertIs(aggressive_pick_flag(pick, 10), expected)
        for handler, *flags in self.PICK_HANDLER_ROWS:
            for (bhr, scr), expected in zip(self.PICK_COVERAGES, flags):
                with self.subTest(ballhandlerId=handler, bhrDefType=bhr, scrDefType=scr):
                    self.assertIs(aggressive_pick_flag(_u5_pick("t", handler, bhr, scr), 10), expected)
        # Absent fields are missing values.
        self.assertIsNone(aggressive_pick_flag({}, 10))
        self.assertIs(aggressive_pick_flag({"ballhandlerId": 10, "bhrDefType": "blitz"}, 10), True)

    def test_passed_out_truth_table(self):
        """passed_out_flag over outcome sets: pass only, shot only, pass and shot, a shooting
        foul, no codes and missing codes, with and without ledToShot."""
        from scenarios.touch import passed_out_flag

        for outcomes, led_to_shot, expected in self.PASSED_OUT_TABLE:
            with self.subTest(outcomes=outcomes, ledToShot=led_to_shot):
                actual = passed_out_flag(outcomes, led_to_shot)
                self.assertIsInstance(actual, float)
                self.assertTrue(_u5_same(actual, expected), msg=f"{actual!r}, expected {expected!r}")

    # --- one row per touch -----------------------------------

    def test_joins_keep_one_row_per_touch_and_the_index(self):
        """Several picks, closeouts, drives and isolations on one touch collapse into that
        touch's row: the panel keeps its rows, their order and its index, and a repeated
        touch is rejected instead of being measured twice."""
        from scenarios.touch import attach_touch_measures, touch_base_panel

        game1 = _u5_game(
            [_u5_touch("r-1", "c1", 10, 100), _u5_touch("r-2", "c1", 11, 200), _u5_touch("r-3", "c1", 10, 300)],
            [_u5_chance("c1", (20, 21))],
            closeouts=[{"touchId": "r-1", "touchDistance": 3.0}, {"touchId": "r-1", "touchDistance": 5.5}],
            picks=[
                _u5_pick("r-1", 10, "ice", "none"),
                _u5_pick("r-1", 10, "none", "none"),
                _u5_pick("r-1", 10, "blitz", "none"),
                _u5_pick("r-2", 11, "none", "soft"),
                _u5_pick("r-2", 11, "under", "switch"),
            ],
            drives=[{"touchId": "r-1", "endType": "pullup"}, {"touchId": "r-1", "endType": "kickout"}],
            isolations=[{"touchId": "r-1"}, {"touchId": "r-1"}],
        )
        game2 = _u5_game(
            [_u5_touch("r-4", "c2", 30, 100), _u5_touch("r-5", "c2", 31, 150)],
            [_u5_chance("c2", (40,))],
            closeouts=[{"touchId": "r-5", "touchDistance": 2.0}, {"touchId": "r-5", "touchDistance": 4.0}],
        )
        events = {2: game2, 1: game1}
        base = touch_base_panel(events)
        # One row per touch: games ascending, touches in event order.
        self.assertEqual(base["touchId"].tolist(), ["r-1", "r-2", "r-3", "r-4", "r-5"])

        panel = base.iloc[[3, 0, 4, 2, 1]].copy()
        panel.index = pd.Index([70, 10, 50, 30, 20])
        out = attach_touch_measures(panel, events, {}, self.HOOP)
        self.assertEqual(len(out), len(panel))
        self.assertTrue(out.index.equals(panel.index))
        self.assertEqual(out["touchId"].tolist(), ["r-4", "r-1", "r-5", "r-3", "r-2"])
        flags = [
            "faced_closeout", "closeout_touch_dist", "has_pick", "aggressive_pick_coverage",
            "has_drive", "kickout_drive", "has_isolation",
        ]
        self.assertEqual(out.loc[10, flags].tolist(), [1.0, 5.5, 1.0, 1.0, 1.0, 1.0, 1.0])  # r-1
        self.assertEqual(out.loc[50, ["faced_closeout", "closeout_touch_dist"]].tolist(), [1.0, 4.0])  # r-5
        self.assertEqual(out.loc[20, ["has_pick", "aggressive_pick_coverage"]].tolist(), [1.0, 0.0])  # r-2
        for label in (30, 70):  # r-3 and r-4 have no records
            with self.subTest(label=label):
                self.assertEqual(
                    out.loc[label, ["faced_closeout", "has_pick", "has_drive", "has_isolation"]].tolist(),
                    [0.0, 0.0, 0.0, 0.0],
                )

        with self.assertRaises(ValueError):
            attach_touch_measures(pd.concat([panel, panel.iloc[[1]]]), events, {}, self.HOOP)

    @requires_hotness
    @requires_tracking
    def test_hotness_touch_panel_has_one_row_per_event_touch(self):
        """build_touch_panel() keeps exactly the 6,662 touches of the 10 games, each once."""
        from scenarios.touch import build_touch_panel

        events = _u5_hotness_events()
        event_touches = [(game, t["id"]) for game, game_events in events.items() for t in game_events["touches"]]
        self.assertEqual(len(event_touches), 6662)
        panel = build_touch_panel()
        self.assertEqual(len(panel), len(event_touches))
        self.assertTrue(panel["touchId"].is_unique)
        self.assertEqual(
            set(zip(panel["gameId"].astype(int).tolist(), panel["touchId"].tolist())), set(event_touches)
        )

    @requires_hotness
    def test_hotness_shots_fit_the_hoop(self):
        """The 10 games' shots put the hoop at (-40.75, 0) ft, far inside the 0.5 ft tolerance."""
        from scenarios.touch import fit_event_hoop

        hoop, median = fit_event_hoop(_u5_hotness_events())
        np.testing.assert_allclose(hoop, [-40.75, 0.0], rtol=0, atol=1e-6)
        self.assertLess(median, 1e-6)


def _p8_rule(player, holder, defender):
    """The rule restated with complex numbers, for comparison with ``is_denial``.

    With p, b and d the player, the ball holder and the defender as complex
    numbers, (d - p) / (b - p) has real part t, the projection parameter onto
    the segment from p to b, and imaginary part (signed lateral offset) /
    |b - p|. Returns the conditions that fail ("far": more than 6 ft from the
    player, "behind": t < 0, "past": t > 1, "wide": lateral offset of 3 ft or
    more; denial when none fails) and the configuration's distance in feet
    from the nearest decision boundary.
    """
    import math

    p, b, d = (complex(float(x), float(y)) for x, y in (player, holder, defender))
    length = abs(b - p)
    ratio = (d - p) / (b - p)
    distance = abs(d - p)
    along = ratio.real * length
    lateral = abs(ratio.imag) * length
    failing = tuple(
        name for name, failed in (
            ("far", distance > 6.0), ("behind", ratio.real < 0.0),
            ("past", ratio.real > 1.0), ("wide", lateral >= 3.0),
        ) if failed
    )
    margin = min(abs(distance - 6.0), abs(along), abs(along - length), abs(lateral - 3.0))
    return failing, (margin if math.isfinite(margin) else 0.0)


def _p8_configuration(rng):
    """A random (player, ball holder, defender) in feet, as three float arrays.

    The ball holder is 0.25 to 6 ft or 6 to 30 ft from the player; the
    defender is within 9 ft of the player, usually towards the ball holder, so
    every condition of the rule both passes and fails.
    """
    player = rng.uniform([-47.0, -25.0], [47.0, 25.0])
    length = rng.uniform(0.25, 6.0) if rng.random() < 0.5 else rng.uniform(6.0, 30.0)
    theta = rng.uniform(-np.pi, np.pi)
    unit = np.array([np.cos(theta), np.sin(theta)])
    normal = np.array([-unit[1], unit[0]])
    radius = rng.uniform(0.0, 9.0)
    phi = rng.normal(0.0, 0.7) if rng.random() < 0.6 else rng.uniform(-np.pi, np.pi)
    holder = player + length * unit
    defender = player + radius * (np.cos(phi) * unit + np.sin(phi) * normal)
    return player, holder, defender


def _p8_safe_configuration(rng, margin=1e-6):
    """A ``_p8_configuration`` at least ``margin`` ft from every boundary of the rule.

    Returns the configuration, its failing conditions and the number of draws
    discarded for being closer.
    """
    redrawn = 0
    while True:
        points = _p8_configuration(rng)
        failing, distance = _p8_rule(*points)
        if distance > margin:
            return points, failing, redrawn
        redrawn += 1


def _p8_batch(rng, size):
    """``size`` random configurations as three (size, 2) arrays.

    About one row in ten has the ball holder on the player and one in ten a
    NaN coordinate in the player, the ball holder or the defender.
    """
    players, holders, defenders = (np.zeros((size, 2)) for _ in range(3))
    for i in range(size):
        players[i], holders[i], defenders[i] = _p8_configuration(rng)
        u = rng.random()
        if u < 0.1:
            holders[i] = players[i]
        elif u < 0.2:
            (players, holders, defenders)[int(rng.integers(3))][i, int(rng.integers(2))] = np.nan
    return players, holders, defenders


def _p8_exact_move(point, turns, mirror, shift):
    """``point`` reflected in the x axis when ``mirror``, turned ``turns`` quarter turns and
    shifted by ``shift``: every step is exact on dyadic coordinates."""
    x, y = float(point[0]), float(point[1])
    if mirror:
        y = -y
    for _ in range(turns):
        x, y = -y, x
    return np.array([x + shift[0], y + shift[1]])


def _p8_denies(player, holder, defender):
    """The rule in exact integer arithmetic on positions in eighths of a foot.

    6 ft is 48 eighths and 3 ft is 24: within 6 ft is |D - P|^2 <= 48^2, t in
    [0, 1] is 0 <= (D - P).(B - P) <= |B - P|^2, and a lateral offset below 3
    ft is ((B - P) x (D - P))^2 < 24^2 |B - P|^2. No segment, no denial.
    """
    sx, sy = holder[0] - player[0], holder[1] - player[1]
    rx, ry = defender[0] - player[0], defender[1] - player[1]
    segment = sx * sx + sy * sy
    dot, cross = rx * sx + ry * sy, sx * ry - sy * rx
    return (
        segment > 0 and rx * rx + ry * ry <= 48 * 48 and 0 <= dot <= segment
        and cross * cross < 24 * 24 * segment
    )


def _p8_guard_offset(rng, mode, toward=None):
    """Offset, in eighths of a foot, of a defender from the offensive player they guard.

    ``tight``: under 3 ft; ``at_3ft``: exactly 3 ft; ``close``: between 3 and
    6 ft; ``at_6ft``: exactly 6 ft; ``far``: beyond 6 ft and at most 10 ft;
    ``deny``: 0.5 to 5.5 ft from the player towards the ball holder at offset
    ``toward``, within 2.5 ft of that line.
    """
    import math

    if mode in ("at_3ft", "at_6ft"):
        r = 24 if mode == "at_3ft" else 48
        return ((r, 0), (-r, 0), (0, r), (0, -r))[int(rng.integers(4))]
    if mode == "deny":
        length = math.hypot(*toward)
        ux, uy = toward[0] / length, toward[1] / length
        along, side = rng.uniform(4.0, 44.0), rng.uniform(-20.0, 20.0)
        return int(round(along * ux - side * uy)), int(round(along * uy + side * ux))
    low, high, accept = {
        "tight": (0.0, 24.0, lambda sq: sq < 576),
        "close": (24.0, 48.0, lambda sq: 576 < sq < 2304),
        "far": (48.0, 80.0, lambda sq: 2304 < sq <= 6400),
    }[mode]
    while True:
        r, a = rng.uniform(low, high), rng.uniform(-math.pi, math.pi)
        offset = int(round(r * math.cos(a))), int(round(r * math.sin(a)))
        if accept(offset[0] ** 2 + offset[1] ** 2):
            return offset


def _p8_second(rng, chance, holder):
    """Ground-truth positions, in eighths of a foot, of one sampled second; None when the
    second's frame is not loaded.

    The five offensive players stand on distinct spots of a 24 ft grid, moved
    by up to 2 ft, so they are at least 20 ft apart; ``defense[i]`` guards
    ``offense[i]`` from at most 10 ft, so a player's nearest listed defender is
    their own whenever that defender is in the frame. Some players are missing
    from the frame, and a player the chance does not list sometimes stands 1
    ft from an offensive player.
    """
    if rng.random() < 0.08:
        return None
    offense, defense = chance["offense"], chance["defense"]
    modes = ("deny", "tight", "at_3ft", "close", "at_6ft", "far")
    weights = (0.2, 0.15, 0.08, 0.15, 0.12, 0.3)
    positions = {}
    for player, spot in zip(offense, rng.choice(8, size=5, replace=False).tolist()):
        x, y = (-36, -12, 12, 36)[spot // 2], (-12, 12)[spot % 2]
        positions[player] = (8 * x + int(rng.integers(-16, 17)), 8 * y + int(rng.integers(-16, 17)))
    for guard, player in zip(defense, offense):
        mode = modes[int(rng.choice(len(modes), p=weights))]
        toward = None
        if mode == "deny":
            if holder is None or holder[0] != "off" or holder[1] == player:
                mode = "close"  # no teammate holds the ball, so there is nobody to deny
            else:
                toward = tuple(h - p for h, p in zip(positions[holder[1]], positions[player]))
        dx, dy = _p8_guard_offset(rng, mode, toward)
        positions[guard] = (positions[player][0] + dx, positions[player][1] + dy)
    if rng.random() < 0.3:
        target = offense[int(rng.integers(5))]
        positions[chance["decoy"]] = (positions[target][0] + 8, positions[target][1])
    absent = [p for p in offense if rng.random() < 0.05]
    absent += list(defense) if rng.random() < 0.04 else [d for d in defense if rng.random() < 0.08]
    for player in absent:
        del positions[player]
    return positions


def _p8_chance(rng, game, number, start):
    """One synthetic chance: its fields and the ground truth of each sampled second.

    The chance lasts 1 to 10 sampled seconds; its frontcourtFrame is missing
    (the ball-holder rule) or falls on, next to or between sample frames.
    Each second's ball holder is an offensive player, an opponent or nobody,
    often the same as the second before.
    """
    rosters = {100: (11, 12, 13, 14, 15, 16, 17), 200: (21, 22, 23, 24, 25, 26, 27)}
    off_team = int(rng.choice([100, 200]))
    def_team = 300 - off_team
    offense = [int(p) for p in rng.choice(rosters[off_team], size=5, replace=False)]
    others = [int(p) for p in rng.permutation(rosters[def_team])]
    n_seconds = int(rng.integers(1, 11))
    frontcourt = None
    if rng.random() < 0.7:
        delta = int(rng.integers(-12, 13)) if rng.random() < 0.4 else int(rng.choice([-1, 0, 1]))
        frontcourt = start + 25 * int(rng.integers(-1, n_seconds + 1)) + delta
    chance = {
        "game": game, "id": f"chance-{game}-{number}", "start": start,
        "end": start + 25 * (n_seconds - 1) + int(rng.integers(0, 25)),
        "period": int(rng.integers(1, 5)), "off_team": off_team, "def_team": def_team,
        "offense": offense, "defense": others[:5], "decoy": others[5], "frontcourt_frame": frontcourt,
    }
    holders, holder = [], None
    for j in range(n_seconds):
        if j == 0 or rng.random() < 0.55:
            u = rng.random()
            holder = (
                ("off", offense[int(rng.integers(5))]) if u < 0.62
                else None if u < 0.85
                else ("opp", chance["defense"][int(rng.integers(5))])
            )
        holders.append(holder)
    chance["seconds"] = [{"holder": h, "positions": _p8_second(rng, chance, h)} for h in holders]
    return chance


def _p8_passes(rng, chance, other_chances):
    """Up to 8 pass records released around the chance's sampled seconds.

    Completed passes to an offensive player or (rarely) a defender, self-passes
    and intercepted passes whose toReceiverId names the intended player or a
    defender; release frames inside a bin, on a bin's first frame, on the frame
    before it or before the chance start. About one pass in ten is filed under
    another chance of the game.
    """
    passes = []
    start, n_seconds = chance["start"], len(chance["seconds"])
    for number in range(int(rng.integers(0, 9))):
        u = rng.random()
        if u < 0.6:
            frame = start + int(rng.integers(0, 25 * n_seconds))
        elif u < 0.75:
            frame = start + 25 * int(rng.integers(0, n_seconds))
        elif u < 0.9:
            frame = start + 25 * int(rng.integers(0, n_seconds)) - 1
        else:
            frame = start - int(rng.integers(1, 31))
        if rng.random() < 0.9:
            receiver = chance["offense"][int(rng.integers(5))]
        else:
            receiver = chance["defense"][int(rng.integers(5))]
        passers = [p for p in chance["offense"] if p != receiver]
        record = {
            "id": f"{chance['id']}-pass-{number}", "chanceId": chance["id"], "startFrame": frame,
            "passerId": passers[int(rng.integers(len(passers)))],
        }
        v = rng.random()
        if v < 0.7:
            record.update(complete=True, receiverId=receiver, toReceiverId=None)
        elif v < 0.82:
            record.update(complete=True, passerId=receiver, receiverId=receiver, toReceiverId=None)
        else:
            intended = receiver if rng.random() < 0.5 else chance["defense"][0]
            record.update(complete=False, receiverId=None, toReceiverId=intended)
        if other_chances and rng.random() < 0.1:
            record["chanceId"] = other_chances[int(rng.integers(len(other_chances)))]
        passes.append(record)
    return passes


def _p8_touches(rng, chance):
    """Touch records whose intervals cover exactly the sampled seconds of each holder.

    A run of seconds with one holder becomes one touch. Between seconds j and
    j + 1 a split frame in (start + 25 j, start + 25 (j + 1)] ends the touch of
    second j and starts that of second j + 1, so no touch covers another
    holder's sample frame and one team's touches never overlap. The first
    touch may start before the chance (an inbound) and the last may run past
    its end. An opponent's touch carries the defensive team's offTeamId.
    """
    start, seconds = chance["start"], chance["seconds"]
    n = len(seconds)
    split = [start + 25 * j + int(rng.integers(1, 26)) for j in range(n - 1)]
    touches, j = [], 0
    while j < n:
        holder = seconds[j]["holder"]
        if holder is None:
            j += 1
            continue
        last = j
        while last + 1 < n and seconds[last + 1]["holder"] == holder:
            last += 1
        kind, player = holder
        touches.append({
            "id": f"{chance['id']}-touch-{len(touches)}", "chanceId": chance["id"], "playerId": player,
            "period": chance["period"],
            "offTeamId": chance["off_team"] if kind == "off" else chance["def_team"],
            "startFrame": start - int(rng.integers(0, 41)) if j == 0 else split[j - 1],
            "endFrame": split[last] if last < n - 1 else start + 25 * last + int(rng.integers(1, 41)),
        })
        j = last + 1
    return touches


def _p8_frame(rng, chance, frame_idx, positions):
    """A tracking frame as ``permutation.tracking._load_event_frames`` returns it, in feet.

    Team 100 plays at home. A player missing from ``positions`` is left out of
    the frame or listed with NaN coordinates.
    """
    home, away = [], []
    teams = {p: chance["off_team"] for p in chance["offense"]}
    teams.update({p: chance["def_team"] for p in (*chance["defense"], chance["decoy"])})
    for player, team in teams.items():
        if player in positions:
            xyz = [positions[player][0] / 8.0, positions[player][1] / 8.0, 0.0]
        elif rng.random() < 0.5:
            xyz = [float("nan"), float("nan"), 0.0]
        else:
            continue
        (home if team == 100 else away).append({"playerId": player, "xyz": xyz})
    return {"frameIdx": frame_idx, "homePlayers": home, "awayPlayers": away}


def _p8_game_events(rng, chances):
    """One synthetic game's dynamic events and its tracking frames ``{frameIdx: frame}``.

    Only the sample frames of seconds with positions are loaded. A missing
    frontcourtFrame is None or NaN, and a present one an int or a float.
    """
    events = {"chances": [], "chance_players": [], "touches": [], "passes": [], "matchups": []}
    frames = {}
    for chance in chances:
        start, frontcourt = chance["start"], chance["frontcourt_frame"]
        if frontcourt is None:
            frontcourt = None if rng.random() < 0.5 else float("nan")
        elif rng.random() < 0.5:
            frontcourt = float(frontcourt)
        events["chances"].append({
            "id": chance["id"], "possessionId": f"possession-{chance['id']}", "period": chance["period"],
            "startFrame": start, "endFrame": chance["end"], "frontcourtFrame": frontcourt,
            "offTeamId": chance["off_team"], "defTeamId": chance["def_team"],
            "offPlayerIds": list(chance["offense"]), "defPlayerIds": list(chance["defense"]),
            "qualityIndex": 4,
        })
        for offense, players in ((True, chance["offense"]), (False, chance["defense"])):
            events["chance_players"].extend(
                {"chanceId": chance["id"], "playerId": p, "offense": offense} for p in players
            )
        events["matchups"].extend(
            {"chanceId": chance["id"], "offPlayerId": p, "defPlayerId": d,
             "startFrame": start, "endFrame": chance["end"]}
            for p, d in zip(chance["offense"], chance["defense"])
        )
        events["touches"].extend(_p8_touches(rng, chance))
        events["passes"].extend(chance["passes"])
        for j, second in enumerate(chance["seconds"]):
            if second["positions"] is not None:
                frames[start + 25 * j] = _p8_frame(rng, chance, start + 25 * j, second["positions"])
    return events, frames


def _p8_expected(chance, player, sign, passes):
    """The off-ball measures of one row, counted from the generator's record of its chance.

    ``sign`` is the orientation of the chance's offense in its period (None
    when unknown) and ``passes`` the game's pass records. Also returns the
    row's notable seconds and passes: those that fail exactly one condition of
    an open second or of a counted pass, and the tight-coverage and decoy
    cases.
    """
    import math
    from collections import Counter

    start, frontcourt_frame = chance["start"], chance["frontcourt_frame"]
    teammate = tracked = frontcourt = unknown = denials = tight = 0
    distances, open_bins, notes = [], set(), Counter()
    for j, second in enumerate(chance["seconds"]):
        holder, positions = second["holder"], second["positions"] or {}
        frame = start + 25 * j
        mine = positions.get(player)
        listed = [positions[d] for d in chance["defense"] if d in positions]
        nearest_sq = None
        if mine is not None and listed:
            nearest_sq = min((x - mine[0]) ** 2 + (y - mine[1]) ** 2 for x, y in listed)
        if holder is None or holder[0] != "off" or holder[1] == player:
            if nearest_sq is not None and nearest_sq > 2304 and frontcourt_frame is not None and frame >= frontcourt_frame:
                notes["player holds" if holder == ("off", player) else "nobody holds" if holder is None else "opponent holds"] += 1
            continue
        teammate += 1
        holder_xy = positions.get(holder[1])
        if nearest_sq is None or holder_xy is None:
            continue
        tracked += 1
        distances.append(math.sqrt(nearest_sq) / 8.0)
        tight += nearest_sq <= 576
        notes["nearest exactly 3 ft"] += nearest_sq == 576
        denials += any(_p8_denies(mine, holder_xy, d) for d in listed)
        decoy = positions.get(chance["decoy"])
        notes["unlisted player nearer"] += decoy is not None and (
            (decoy[0] - mine[0]) ** 2 + (decoy[1] - mine[1]) ** 2 < nearest_sq
        )
        if frontcourt_frame is not None:
            side = frame >= frontcourt_frame
        else:
            side = None if sign is None else sign * holder_xy[0] < 0
        if side is None:
            unknown += 1
        elif not side:
            notes["backcourt"] += nearest_sq > 2304
        else:
            frontcourt += 1
            if nearest_sq > 2304:
                open_bins.add(j)
            notes["nearest exactly 6 ft"] += nearest_sq == 2304
    nan = float("nan")
    expected = {
        "teammate_ball_seconds": teammate,
        "tracked_seconds": tracked,
        "denial_share": denials / tracked if tracked else nan,
        "tight_coverage_share": tight / tracked if tracked else nan,
        "mean_defender_distance": math.fsum(distances) / tracked if tracked else nan,
        "frontcourt_tracked_seconds": nan if unknown else float(frontcourt),
        "open_seconds": nan, "passes_while_open": nan,
    }
    if teammate == 0 or (tracked and not unknown):
        counted = 0
        for record in passes:
            if record["chanceId"] != chance["id"]:
                continue
            frame = record["startFrame"]
            in_open = frame >= start and (frame - start) // 25 in open_bins
            valid = record["complete"] is True and record["receiverId"] == player
            if valid and record["passerId"] != player:
                counted += in_open
                notes["counted pass" if in_open else "pass outside open seconds" if frame >= start
                      else "pass before the chance"] += 1
            elif valid:
                notes["self-pass in an open second"] += in_open
            elif record["toReceiverId"] == player:
                notes["intercepted pass to the player in an open second"] += in_open
        expected.update(open_seconds=float(len(open_bins)), passes_while_open=float(counted))
    expected["passes_per_open_second"] = expected["passes_while_open"]
    expected["passes_per_open_second_excluded"] = expected["open_seconds"] == 0.0
    notes["open second"] += len(open_bins)
    return expected, notes


def _p8_describe(chance, player, sign):
    """The chance's sampled seconds as seen from one row, for failure messages."""
    import math

    lines = [
        f"{chance['id']} (game {chance['game']}), player {player}: start {chance['start']}, "
        f"end {chance['end']}, frontcourtFrame {chance['frontcourt_frame']}, period {chance['period']}, "
        f"offense {chance['offense']}, defenders {chance['defense']}, orientation sign {sign}"
    ]
    for j, second in enumerate(chance["seconds"]):
        positions = second["positions"]
        if positions is None:
            lines.append(f"  second {j}: holder {second['holder']}, frame not loaded")
            continue
        mine = positions.get(player)
        gaps = [
            math.dist(mine, positions[d]) / 8.0 for d in chance["defense"] if d in positions
        ] if mine else []
        lines.append(
            f"  second {j}: holder {second['holder']}, player at "
            f"{None if mine is None else (mine[0] / 8.0, mine[1] / 8.0)}, "
            f"holder at {positions.get(second['holder'][1]) if second['holder'] else None}, "
            f"listed defenders at {sorted(round(g, 4) for g in gaps)} ft"
        )
    return "\n".join(lines)


def _p8_panel_run(rng):
    """Two synthetic games through ``attach_offball_measures``, with every row's expected values.

    Returns ``(rows, notes)``: per row its key, ``attach_offball_measures``'s
    output row, the expected values, a description of its chance, and the
    notable seconds and passes summed over all rows.
    """
    from collections import Counter

    from scenarios.offball import attach_offball_measures

    events, frames, truth, orientation = {}, {}, {}, []
    for game in (1, 2):
        chances, start = [], 1000 + int(rng.integers(0, 100))
        for number in range(int(rng.integers(2, 6))):
            chances.append(_p8_chance(rng, game, number, start))
            start = chances[-1]["end"] + int(rng.integers(10, 100))
        ids = [chance["id"] for chance in chances]
        for chance in chances:
            chance["passes"] = _p8_passes(rng, chance, [i for i in ids if i != chance["id"]])
        events[game], frames[game] = _p8_game_events(rng, chances)
        # The two offenses face opposite ways and swap at half time; some signs are unknown.
        first_half = int(rng.choice([-1, 1]))
        signs = {}
        for period in (1, 2, 3, 4):
            for team in (100, 200):
                if rng.random() < 0.9:
                    signs[(period, team)] = first_half * (1 if team == 100 else -1) * (1 if period <= 2 else -1)
                    orientation.append({
                        "gameId": game, "period": period, "offTeamId": team,
                        "sign": signs[(period, team)], "n_touches": 40, "n_agree": 40,
                    })
        truth[game] = (chances, signs)
    opportunity = pd.DataFrame([
        {"gameId": game, "chanceId": chance["id"], "playerId": player,
         "canonical_player_id": player, "reference_frame": chance["start"]}
        for game, (chances, _) in truth.items() for chance in chances for player in chance["offense"]
    ])
    opportunity = opportunity.sample(frac=1.0, random_state=int(rng.integers(2**31)))
    opportunity.index = pd.Index(rng.permutation(len(opportunity)) * 10 + 7)
    out = attach_offball_measures(
        opportunity, events, frames,
        usage={player: 0.1 for player in range(11, 28)},
        orientation=pd.DataFrame(
            orientation, columns=["gameId", "period", "offTeamId", "sign", "n_touches", "n_agree"]
        ),
    )
    if not out.index.equals(opportunity.index):
        raise AssertionError("attach_offball_measures changed the rows or their order")
    by_key = {
        (int(g), str(c), int(p)): row
        for (g, c, p), row in zip(
            out[["gameId", "chanceId", "playerId"]].itertuples(index=False, name=None),
            out.to_dict("records"),
        )
    }
    rows, notes = [], Counter()
    for game, (chances, signs) in truth.items():
        game_passes = events[game]["passes"]
        for chance in chances:
            sign = signs.get((chance["period"], chance["off_team"]))
            for player in chance["offense"]:
                expected, row_notes = _p8_expected(chance, player, sign, game_passes)
                notes.update(row_notes)
                key = (game, chance["id"], player)
                rows.append((key, by_key[key], expected, lambda c=chance, p=player, s=sign: _p8_describe(c, p, s)))
    return rows, notes


def _p8_same(actual, expected, tolerance=0.0):
    """``actual`` equals ``expected``: NaN only NaN, numbers within ``tolerance``."""
    import math

    if isinstance(expected, bool):
        return bool(actual) is expected
    if isinstance(expected, float) and math.isnan(expected):
        return isinstance(actual, (float, np.floating)) and math.isnan(actual)
    return actual is not None and not (isinstance(actual, float) and math.isnan(actual)) and abs(actual - expected) <= tolerance


class TestDenialGeometryProperty(unittest.TestCase):
    """Property 8 (denial geometry): a defender counts as denial exactly when
    it is within 6 ft of the player, its projection onto the player -> ball
    holder segment lies in [0, 1] and its lateral offset from that segment is
    below 3 ft, so a defender beside the player, off the segment, does not
    count; an open second needs a teammate holding the ball in the frontcourt
    and the player's nearest listed defender beyond 6 ft.

    The geometry tests draw random configurations in feet. The panel tests
    run ``attach_offball_measures`` on random synthetic games whose ball
    holder, frontcourt side and defender positions are set second by second,
    and count the expected values from the generator's own record of each
    chance.

    """

    # --- denial geometry -------------------------------------

    def test_is_denial_matches_the_rule_on_random_configurations(self):
        """2,000 random configurations: is_denial is True exactly when the defender is within
        6 ft of the player, t lies in [0, 1] and the lateral offset is below 3 ft, as the
        complex-number restatement decides. Configurations within 1e-6 ft of a boundary are
        redrawn; each condition is seen failing on its own."""
        from collections import Counter

        from scenarios.offball import is_denial

        rng = np.random.default_rng(4681)
        seen = Counter()
        redrawn = 0
        for iteration in range(2000):
            (player, holder, defender), failing, discarded = _p8_safe_configuration(rng)
            redrawn += discarded
            actual = is_denial(player, holder, defender)
            self.assertIsInstance(actual, bool)
            self.assertEqual(
                actual, not failing,
                msg=(f"iteration {iteration}: player {player.tolist()}, ball holder {holder.tolist()}, "
                     f"defender {defender.tolist()}, failing conditions {failing}"),
            )
            seen["+".join(failing) or "denial"] += 1
        for category in ("denial", "far", "behind", "past", "wide"):
            self.assertGreaterEqual(seen[category], 20, msg=f"{category}: {dict(seen)}")
        self.assertLess(redrawn, 20)

    def test_defenders_on_the_segment_count_and_defenders_beside_it_do_not(self):
        """300 random player -> ball holder segments. A defender within 6 ft of the player on
        the segment, or less than 3 ft to its side, counts. One equally within 6 ft that
        stands behind the player (t < 0), past the ball holder (t > 1), beside the player or
        anywhere else 3 ft or more to the side does not. Placements keep 1e-3 ft from every
        boundary."""
        import math
        from collections import Counter

        from scenarios.offball import is_denial

        rng = np.random.default_rng(4682)
        eps = 1e-3
        placed = Counter()
        for iteration in range(300):
            player = rng.uniform([-47.0, -25.0], [47.0, 25.0])
            length = rng.uniform(0.25, 6.0) if rng.random() < 0.5 else rng.uniform(6.0, 30.0)
            theta = rng.uniform(-np.pi, np.pi)
            unit = np.array([np.cos(theta), np.sin(theta)])
            normal = np.array([-unit[1], unit[0]])
            holder = player + length * unit
            reach = min(length, 6.0)  # how far along the segment a defender can be

            def reach_at(side):
                """Farthest distance along the line within 6 - eps ft of the player at this side offset."""
                return math.sqrt((6.0 - eps) ** 2 - side ** 2)

            # (case, expected, distance along the segment, signed lateral offset), in ft.
            cases = [("on the segment", True, rng.uniform(eps, reach - eps), 0.0)]
            side = rng.uniform(-(3.0 - eps), 3.0 - eps)
            cases.append(("under 3 ft to the side", True, rng.uniform(eps, min(reach, reach_at(side)) - eps), side))
            side = rng.uniform(-(6.0 - 2 * eps), 6.0 - 2 * eps)
            cases.append(("behind the player", False, -rng.uniform(eps, reach_at(side)), side))
            cases.append(("beside the player", False, 0.0, rng.choice([-1.0, 1.0]) * rng.uniform(3.0 + eps, 6.0 - eps)))
            side = rng.choice([-1.0, 1.0]) * rng.uniform(3.0 + eps, 6.0 - 2 * eps)
            cases.append(("3 ft or more to the side", False, rng.uniform(eps, min(reach, reach_at(side)) - eps), side))
            if length < 6.0 - 3 * eps:  # a defender past the ball holder can be within 6 ft
                along = rng.uniform(length + eps, 6.0 - 2 * eps)
                side = rng.uniform(-1.0, 1.0) * min(3.0 - eps, reach_at(along))
                cases.append(("past the ball holder", False, along, side))
            for name, expected, along, side in cases:
                defender = player + along * unit + side * normal
                msg = (f"iteration {iteration}, {name}: player {player.tolist()}, ball holder "
                       f"{holder.tolist()}, defender {defender.tolist()} ({along!r} ft along, {side!r} ft to the side)")
                self.assertLessEqual(float(np.hypot(*(defender - player))), 6.0 - eps / 2, msg=msg)
                self.assertIs(is_denial(player, holder, defender), expected, msg=msg)
                placed[name] += 1
        self.assertGreaterEqual(placed["past the ball holder"], 100, msg=dict(placed))

    def test_boundary_cases_on_exact_coordinates(self):
        """Exactly 6 ft away counts and a hair beyond does not; a lateral offset of exactly 3
        ft does not count and a hair under does; t exactly 0 and exactly 1 count and a hair
        outside does not. Every coordinate is a dyadic fraction, so the module's arithmetic
        is exact. Each case is checked under 120 random exact moves (a reflection, quarter
        turns and a shift by eighths of a foot), by is_denial and denial_mask."""
        from scenarios.offball import DENIAL_LATERAL_FT, DENIAL_NEAR_FT, denial_mask, is_denial

        self.assertEqual((DENIAL_NEAR_FT, DENIAL_LATERAL_FT), (6.0, 3.0))
        tiny = 2.0 ** -20
        # (case, ball holder, defender, expected), the player at the origin.
        cases = (
            ("6 ft away on the segment", (10.0, 0.0), (6.0, 0.0), True),
            ("6 ft away on the ball holder (t = 1)", (6.0, 0.0), (6.0, 0.0), True),
            ("a hair over 6 ft on the segment", (10.0, 0.0), (6.0 + tiny, 0.0), False),
            ("6.125 ft away on the segment", (10.0, 0.0), (6.125, 0.0), False),
            ("a hair under 6 ft on the segment", (10.0, 0.0), (6.0 - tiny, 0.0), True),
            ("lateral offset exactly 3 ft", (8.0, 0.0), (2.0, 3.0), False),
            ("lateral offset exactly 3 ft on the other side", (8.0, 0.0), (2.0, -3.0), False),
            ("lateral offset a hair under 3 ft", (8.0, 0.0), (2.0, 3.0 - tiny), True),
            ("t = 0, 2 ft to the side of the player", (8.0, 0.0), (0.0, 2.0), True),
            ("t = 0, on the player", (8.0, 0.0), (0.0, 0.0), True),
            ("t a hair below 0", (8.0, 0.0), (-tiny, 2.0), False),
            ("t = 1, 1 ft to the side of the ball holder", (4.0, 0.0), (4.0, 1.0), True),
            ("t a hair above 1", (4.0, 0.0), (4.0 + tiny, 1.0), False),
            ("t = 0 and exactly 3 ft beside the player", (8.0, 0.0), (0.0, 3.0), False),
        )
        expected = np.array([case[3] for case in cases])
        rng = np.random.default_rng(4683)
        for iteration in range(120):
            turns, mirror = int(rng.integers(4)), bool(rng.integers(2))
            shift = rng.integers(-320, 321, size=2) / 8.0
            player = _p8_exact_move((0.0, 0.0), turns, mirror, shift)
            holders = np.array([_p8_exact_move(case[1], turns, mirror, shift) for case in cases])
            defenders = np.array([_p8_exact_move(case[2], turns, mirror, shift) for case in cases])
            move = f"iteration {iteration}: mirror {mirror}, {turns} quarter turns, shift {shift.tolist()}"
            for (name, _, _, want), holder, defender in zip(cases, holders, defenders):
                self.assertIs(is_denial(player, holder, defender), want, msg=f"{name}; {move}")
            mask = denial_mask(player, holders, defenders)
            np.testing.assert_array_equal(mask, expected, err_msg=move)

    def test_rotating_and_translating_the_configuration_keeps_the_decision(self):
        """500 random configurations, each turned by a random angle about a random centre
        and shifted, and each turned half way round as tracking coordinates are turned into
        event ones: the decision never changes. Configurations within 1e-6 ft of a boundary
        are redrawn, so rounding cannot flip them."""
        from collections import Counter

        from scenarios.offball import is_denial

        rng = np.random.default_rng(4684)
        decisions = Counter()
        for iteration in range(500):
            points, failing, _ = _p8_safe_configuration(rng)
            before = is_denial(*points)
            self.assertEqual(before, not failing)
            angle = rng.uniform(0.0, 2.0 * np.pi)
            centre, shift = rng.uniform(-50.0, 50.0, 2), rng.uniform(-50.0, 50.0, 2)
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            moved = [centre + rotation @ (point - centre) + shift for point in points]
            msg = (f"iteration {iteration}: {[p.tolist() for p in points]} turned by {angle!r} about "
                   f"{centre.tolist()} and shifted by {shift.tolist()}")
            self.assertIs(is_denial(*moved), before, msg=msg)
            self.assertIs(is_denial(*[-point for point in points]), before, msg=f"{msg}; half turn")
            decisions[before] += 1
        self.assertGreaterEqual(decisions[True], 100, msg=dict(decisions))
        self.assertGreaterEqual(decisions[False], 100, msg=dict(decisions))

    def test_a_ball_holder_on_the_player_gives_no_denial(self):
        """With the player and the ball holder on one spot there is no segment, so no defender
        denies: 200 random spots, each with defenders on the spot, within 6 ft and farther
        away, through is_denial and denial_mask."""
        from scenarios.offball import denial_mask, is_denial

        rng = np.random.default_rng(4685)
        for iteration in range(200):
            player = rng.uniform([-47.0, -25.0], [47.0, 25.0])
            holder = player.copy()
            radius = np.r_[0.0, rng.uniform(0.0, 6.0, 5), 6.0, rng.uniform(6.0, 20.0, 3)]
            angle = rng.uniform(-np.pi, np.pi, radius.size)
            defenders = player + radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
            for defender in defenders:
                self.assertIs(
                    is_denial(player, holder, defender), False,
                    msg=f"iteration {iteration}: player and ball holder {player.tolist()}, defender {defender.tolist()}",
                )
            mask = denial_mask(player, holder, defenders)
            self.assertEqual(mask.shape, (radius.size,))
            self.assertFalse(mask.any(), msg=f"iteration {iteration}")

    def test_denial_mask_equals_is_denial_element_by_element(self):
        """150 random batches: one player and ball holder against k defenders, n rows of all
        three, and an (n, 1) column of players and ball holders against a (1, k) row of
        defenders. denial_mask has the broadcast shape, a bool dtype and the value of
        is_denial on every element, rows with the ball holder on the player or a NaN
        coordinate included."""
        from scenarios.offball import denial_mask, is_denial

        rng = np.random.default_rng(4686)
        nan_rows = coincident_rows = 0
        for iteration in range(150):
            n, k = int(rng.integers(1, 8)), int(rng.integers(0, 9))
            players, holders, defenders = _p8_batch(rng, n)
            extra = _p8_batch(rng, k)[2]
            nan_rows += int(np.isnan(np.c_[players, holders, defenders]).any(axis=1).sum())
            coincident_rows += int((players == holders).all(axis=1).sum())
            layouts = {
                "one player against k defenders": (players[0], holders[0], extra, (k,)),
                "n rows": (players, holders, defenders, (n,)),
                "n x k grid": (players[:, None, :], holders[:, None, :], extra[None, :, :], (n, k)),
            }
            for layout, (p, b, d, shape) in layouts.items():
                mask = denial_mask(p, b, d)
                self.assertEqual(mask.shape, shape, msg=f"iteration {iteration}, {layout}")
                self.assertEqual(mask.dtype, bool, msg=f"iteration {iteration}, {layout}")
                p, b, d = np.broadcast_arrays(np.asarray(p), np.asarray(b), np.asarray(d))
                for index in np.ndindex(*shape):
                    self.assertIs(
                        bool(mask[index]), is_denial(p[index], b[index], d[index]),
                        msg=f"iteration {iteration}, {layout}, element {index}: {p[index]}, {b[index]}, {d[index]}",
                    )
        self.assertGreater(nan_rows, 0)
        self.assertGreater(coincident_rows, 0)

    # --- open seconds, passes and pressure -------------

    N_PANEL_RUNS = 120
    _panel_runs_cache = None

    @classmethod
    def _panel_runs(cls):
        """The synthetic runs the panel tests share, built on first use (``_p8_panel_run``)."""
        if cls._panel_runs_cache is None:
            rng = np.random.default_rng(4687)
            cls._panel_runs_cache = [_p8_panel_run(rng) for _ in range(cls.N_PANEL_RUNS)]
        return cls._panel_runs_cache

    def _check_columns(self, tolerances):
        """Every row of every run has its expected values in the columns of ``tolerances``
        (column -> absolute tolerance). Returns the runs' summed notes and the expected rows."""
        from collections import Counter

        notes, expected_rows = Counter(), []
        for run, (rows, run_notes) in enumerate(self._panel_runs()):
            notes.update(run_notes)
            for key, actual, expected, describe in rows:
                for column, tolerance in tolerances.items():
                    if not _p8_same(actual[column], expected[column], tolerance):
                        self.fail(
                            f"run {run}, row {key}: {column} is {actual[column]!r}, expected "
                            f"{expected[column]!r}\n{describe()}"
                        )
                expected_rows.append(expected)
        return notes, expected_rows

    def test_open_seconds_need_a_teammate_on_the_ball_in_the_frontcourt_and_space(self):
        """120 random pairs of synthetic games through attach_offball_measures: open_seconds
        is the number of sampled seconds in which a teammate holds the ball, the second is in
        the frontcourt (at or after frontcourtFrame, else the ball holder in the offensive
        half) and the player's nearest listed defender is beyond 6 ft; the sample counts
        behind it and the exclusion flag agree too. Seconds held by the player, by nobody or
        by an opponent, backcourt seconds and seconds whose nearest defender is exactly 6 ft
        away all occur, each otherwise open, and never count."""
        notes, expected = self._check_columns(dict.fromkeys((
            "teammate_ball_seconds", "tracked_seconds", "frontcourt_tracked_seconds",
            "open_seconds", "passes_per_open_second_excluded",
        ), 0.0))
        for note in ("player holds", "nobody holds", "opponent holds", "backcourt", "nearest exactly 6 ft"):
            self.assertGreaterEqual(notes[note], 20, msg=f"{note}: {dict(notes)}")
        self.assertGreaterEqual(notes["open second"], 500, msg=dict(notes))
        open_seconds = np.array([row["open_seconds"] for row in expected])
        self.assertGreater(int(np.isnan(open_seconds).sum()), 0)  # untracked or unknown side
        self.assertGreater(int((open_seconds == 0).sum()), 100)
        self.assertGreater(int((open_seconds > 0).sum()), 100)

    def test_passes_while_open_count_completed_passes_released_in_open_seconds(self):
        """passes_while_open, and the passes_per_open_second outcome, count the completed
        passes to the player from another passer released in one of the player's open
        seconds. Self-passes and intercepted passes whose toReceiverId is the player, both
        released in open seconds, passes released in other seconds or before the chance, and
        passes filed under another chance all occur and are not counted."""
        notes, expected = self._check_columns(dict.fromkeys(("passes_while_open", "passes_per_open_second"), 0.0))
        for note in ("counted pass", "self-pass in an open second", "intercepted pass to the player in an open second",
                     "pass outside open seconds", "pass before the chance"):
            self.assertGreaterEqual(notes[note], 10, msg=f"{note}: {dict(notes)}")
        counts = np.array([row["passes_while_open"] for row in expected])
        self.assertGreater(int((counts >= 1).sum()), 50)

    def test_pressure_measures_cover_the_tracked_teammate_ball_seconds(self):
        """denial_share, tight_coverage_share and mean_defender_distance equal an independent
        count over the row's tracked teammate-ball seconds: denial decided in exact integer
        arithmetic against every listed defender, the nearest listed defender exactly 3 ft
        away counted as tight, and a player the chance does not list ignored even when
        nearer. All three are NaN on rows without such a second."""
        notes, expected = self._check_columns(
            {"denial_share": 0.0, "tight_coverage_share": 0.0, "mean_defender_distance": 1e-9}
        )
        self.assertGreaterEqual(notes["nearest exactly 3 ft"], 20, msg=dict(notes))
        self.assertGreaterEqual(notes["unlisted player nearer"], 20, msg=dict(notes))
        denial = np.array([row["denial_share"] for row in expected])
        tracked = np.array([row["tracked_seconds"] for row in expected])
        np.testing.assert_array_equal(np.isnan(denial), tracked == 0)
        self.assertGreater(int(np.isnan(denial).sum()), 0)
        self.assertGreater(int(((denial > 0) & (denial < 1)).sum()), 50)
        self.assertGreater(int((denial == 1).sum()), 0)
        # Rows without any teammate-ball second occur: every share is NaN and open_seconds a true 0.
        no_teammate = [row for row in expected if row["teammate_ball_seconds"] == 0]
        self.assertGreaterEqual(len(no_teammate), 20)
        for row in no_teammate:
            for column in ("denial_share", "tight_coverage_share", "mean_defender_distance"):
                self.assertTrue(np.isnan(row[column]), msg=f"{column}: {row}")
            self.assertEqual(row["open_seconds"], 0.0, msg=str(row))


# --- Fixtures: one synthetic game of three chances ---------------------------------
# Offense (team 100) 11-15 and defense (team 200) 21-25 stand still, in feet. Defender 22 is
# between player 12 and ball holder 11; defender 24 stands 4 ft beside player 14, square to
# the segment towards either ball holder, so it is near but not between. Players 13 and 15
# have no defender within 6 ft (nearest 10 ft and about 7.07 ft).
_U4_POSITIONS = {
    11: (-30.0, 0.0), 12: (-20.0, 0.0), 13: (-20.0, 15.0), 14: (-10.0, -15.0), 15: (-5.0, 10.0),
    21: (-31.0, 1.0), 22: (-21.0, 0.0), 23: (-10.0, 15.0), 24: (-7.6, -11.8), 25: (-5.0, 20.0),
}
_U4_OFFENSE = (11, 12, 13, 14, 15)
_U4_DEFENSE = (21, 22, 23, 24, 25)
# (chanceId, startFrame, endFrame, qualityIndex, ball holder, tracking frames loaded).
# A: usable, 5 sampled seconds. B: not usable (qualityIndex 2), 3 seconds. C: usable, no frames.
_U4_CHANCES = (
    ("A", 1000, 1100, 4, 11, True),
    ("B", 2000, 2050, 2, 12, True),
    ("C", 3000, 3050, 4, 13, False),
)
# (chanceId, offPlayerId, defPlayerId, startFrame, endFrame).
_U4_MATCHUPS = (
    ("A", 11, 21, 1000, 1100),                            # one defender throughout
    ("A", 12, 22, 1000, 1050), ("A", 12, 23, 1050, 1100),  # a switch mid-chance
    ("A", 13, 23, 1000, 1070), ("A", 13, 23, 1040, 1100),  # overlapping, same defender
    ("A", 14, 24, 1000, 1100), ("A", 14, 25, 1030, 1060),  # overlapping, two defenders
    ("A", 15, 25, 1000, 1100),                            # one defender in A ...
    ("B", 15, 21, 2000, 2030), ("B", 15, 22, 2030, 2050),  # ... two in B, outside A's window
)                                                         # C has no interval at all
# Dyadic usages, so every sum is exact.
_U4_USAGE = {11: 0.5, 12: 0.25, 13: 0.125, 14: 0.0625, 15: 0.03125}


def _u4_events():
    """``{1: dynamic events}`` of the synthetic game: the tables the opportunity and off-ball code read."""
    chances, chance_players, touches = [], [], []
    for chance_id, start, end, quality, holder, _ in _U4_CHANCES:
        chances.append({
            "id": chance_id, "possessionId": f"poss-{chance_id}", "period": 1,
            "startFrame": start, "endFrame": end, "frontcourtFrame": start, "startGameClock": 500.0,
            "offTeamId": 100, "defTeamId": 200, "qualityIndex": quality,
            "offPlayerIds": list(_U4_OFFENSE), "defPlayerIds": list(_U4_DEFENSE),
        })
        for offense, players in ((True, _U4_OFFENSE), (False, _U4_DEFENSE)):
            chance_players.extend({"chanceId": chance_id, "playerId": p, "offense": offense} for p in players)
        # The holder keeps the ball for the whole chance.
        touches.append({
            "id": f"touch-{chance_id}", "chanceId": chance_id, "playerId": holder, "period": 1,
            "offTeamId": 100, "startFrame": start, "endFrame": end + 50,
        })
    passes = [
        {"id": "pass-1", "chanceId": "A", "startFrame": 1030, "passerId": 11, "receiverId": 13, "complete": True},
        {"id": "pass-2", "chanceId": "A", "startFrame": 1060, "passerId": 11, "receiverId": 12, "complete": True},
    ]
    matchups = [
        {"id": f"m-{n}", "gameId": 1, "chanceId": c, "offPlayerId": o, "defPlayerId": d,
         "startFrame": s, "endFrame": e}
        for n, (c, o, d, s, e) in enumerate(_U4_MATCHUPS)
    ]
    return {1: {"chances": chances, "chance_players": chance_players, "touches": touches,
                "passes": passes, "matchups": matchups}}


def _u4_frames():
    """``{1: {frameIdx: frame}}``: the sample frames of chances A and B, none of chance C."""
    frames = {}
    for _, start, end, _, _, loaded in _U4_CHANCES:
        if not loaded:
            continue
        for frame_idx in range(start, end + 1, 25):
            frames[frame_idx] = {
                "frameIdx": frame_idx,
                "homePlayers": [{"playerId": p, "xyz": [*_U4_POSITIONS[p], 0.0]} for p in _U4_OFFENSE],
                "awayPlayers": [{"playerId": p, "xyz": [*_U4_POSITIONS[p], 0.0]} for p in _U4_DEFENSE],
            }
    return {1: frames}


def _u4_attach(usage=None, canonical=None, panel=None):
    """``attach_offball_measures`` on the synthetic game, by default on its bare opportunity panel."""
    from scenarios.offball import ORIENTATION_COLUMNS, attach_offball_measures
    from scenarios.opportunity import build_opportunity_panel

    events = _u4_events()
    if panel is None:
        panel = build_opportunity_panel(events, canonical)
    return attach_offball_measures(
        panel, events, _u4_frames(), canonical,
        usage=_U4_USAGE if usage is None else usage,
        orientation=pd.DataFrame(columns=list(ORIENTATION_COLUMNS)),
    )


def _u4_by_key(out):
    """``{(chanceId, playerId): row dict}``."""
    return {(str(r["chanceId"]), int(r["playerId"])): r for r in out.to_dict("records")}


def _u4_shots(seed=4631):
    """Synthetic hotness stage shots: players 11-14 take 10 shots each, 4 before chance A, 2 more
    before B and 2 more before C, so a permutation changes which shots are prior. Player 15
    never shoots."""
    rng = np.random.default_rng(seed)
    frames = (150, 400, 700, 900, 1500, 1800, 2500, 2800, 3500, 3800)
    rows = []
    for player in (11, 12, 13, 14):
        p = rng.uniform(0.25, 0.75, len(frames))
        y = (rng.random(len(frames)) < 0.5).astype(float)
        for i, frame in enumerate(frames):
            rows.append({
                "gameId": 1, "canonical_player_id": player, "startFrame": frame + player,
                "shotId": f"shot-{player}-{i}", "possessionId": f"shot-poss-{player}-{i}",
                "Y_raw": y[i], "p_primary": p[i], "residual_primary": y[i] - p[i],
                "zone_ability_fg_pct": 0.45, "player_prior_fg_pct": 0.45,
            })
    return ShotTable(pd.DataFrame(rows))


def _u4_full_panel(shots):
    """The synthetic opportunity panel with the shot history, both anomaly definitions and the
    off-ball columns: the layout ``write_opportunity_panel`` takes."""
    from scenarios.offball import attach_anomaly_definitions
    from scenarios.opportunity import attach_opportunity_anomaly, build_opportunity_panel

    panel = attach_opportunity_anomaly(build_opportunity_panel(_u4_events()), shots, "p_primary")
    return _u4_attach(panel=attach_anomaly_definitions(panel, shots, "q"))


def _u4_tiers(values):
    """Tier labels with every missing tier as None."""
    return [t if isinstance(t, str) else None for t in list(values)]


class TestOffballUnit(unittest.TestCase):
    """worked examples for ``scenarios.offball``.

    Defenders between versus beside the player; teammate usage that leaves
    out the player and drops teammates without a season row; matchup
    reassignment on synthetic intervals; and the rows with ``open_seconds ==
    0`` that the passes-per-open-second model leaves out, counted in the
    coverage summary and the same in every permutation draw.

    """

    # Hand-counted open_seconds per (chance, player): the ball holder has no teammate-ball
    # second (a true 0), 12 and 14 always have a defender within 6 ft, 13 and 15 never do,
    # and chance C has no tracking frames, so its non-holders are missing.
    OPEN_SECONDS = {
        ("A", 11): 0.0, ("A", 12): 0.0, ("A", 13): 5.0, ("A", 14): 0.0, ("A", 15): 5.0,
        ("B", 11): 0.0, ("B", 12): 0.0, ("B", 13): 3.0, ("B", 14): 0.0, ("B", 15): 3.0,
        ("C", 11): np.nan, ("C", 12): np.nan, ("C", 13): 0.0, ("C", 14): np.nan, ("C", 15): np.nan,
    }
    # Rows with open_seconds == 0 and with it missing, per population.
    EXCLUDED = {"usable": 4, "non_usable": 3, "all": 7}
    MISSING = {"usable": 4, "non_usable": 0, "all": 4}

    # --- denial: between versus beside ----------------------------------

    def test_defender_between_counts_and_defenders_beside_behind_or_beyond_do_not(self):
        """Player at the origin, ball holder 10 ft away on the x axis (4 ft for the beyond
        case). Only a defender within 6 ft, on the segment and less than 3 ft to its side
        denies."""
        from scenarios.offball import denial_mask, is_denial

        cases = (
            ("between, on the line", (10.0, 0.0), (3.0, 0.0), True),
            ("between, 1 ft off the line", (10.0, 0.0), (4.0, -1.0), True),
            ("between, 2.9 ft off the line", (10.0, 0.0), (2.0, 2.9), True),
            ("beside the player, 4 ft", (10.0, 0.0), (0.0, 4.0), False),
            ("beside the player, 5 ft on the other side", (10.0, 0.0), (0.0, -5.0), False),
            ("behind the player", (10.0, 0.0), (-2.0, 0.0), False),
            ("behind the player and to the side", (10.0, 0.0), (-1.0, 1.0), False),
            ("beyond the ball holder", (4.0, 0.0), (5.0, 0.0), False),
            ("exactly 3 ft off the line", (10.0, 0.0), (2.0, 3.0), False),
            ("3.5 ft off the line", (10.0, 0.0), (2.0, -3.5), False),
            ("on the line but 7 ft from the player", (10.0, 0.0), (7.0, 0.0), False),
        )
        for name, holder, defender, expected in cases:
            self.assertIs(is_denial((0.0, 0.0), holder, defender), expected, msg=name)
        holders = np.array([c[1] for c in cases])
        defenders = np.array([c[2] for c in cases])
        np.testing.assert_array_equal(
            denial_mask(np.zeros(2), holders, defenders), [c[3] for c in cases]
        )

    def test_panel_denial_share_between_versus_beside(self):
        """In chance A, defender 22 stands between player 12 and ball holder 11 every second
        (denial share 1); defender 24 stands 4 ft square beside player 14 (denial share 0,
        though not open either)."""
        rows = _u4_by_key(_u4_attach())
        self.assertEqual(rows[("A", 12)]["denial_share"], 1.0)
        self.assertAlmostEqual(rows[("A", 12)]["mean_defender_distance"], 1.0)
        self.assertEqual(rows[("A", 12)]["tight_coverage_share"], 1.0)
        for chance in ("A", "B"):
            row = rows[(chance, 14)]
            self.assertEqual(row["denial_share"], 0.0, msg=chance)
            self.assertAlmostEqual(row["mean_defender_distance"], 4.0, msg=chance)
            self.assertEqual(row["open_seconds"], 0.0, msg=chance)

    # --- teammate usage --------------------------------------------

    def test_teammate_usage_sums_the_other_four_and_never_the_player(self):
        """Every row of every chance has 4 teammates, all contributing, and its usage is the
        roster total minus the player's own usage, never the total."""
        out = _u4_attach()
        total = sum(_U4_USAGE.values())
        self.assertEqual(len(out), 15)
        for row in out.to_dict("records"):
            player = int(row["playerId"])
            msg = f"{row['chanceId']}:{player}"
            self.assertEqual(row["n_teammates"], 4, msg=msg)
            self.assertEqual(row["n_usage_teammates"], 4, msg=msg)
            self.assertEqual(row["teammate_usage"], total - _U4_USAGE[player], msg=msg)
            self.assertNotEqual(row["teammate_usage"], total, msg=msg)

    def test_teammate_without_a_season_row_is_dropped_not_counted_as_zero(self):
        """Without player 14's usage (absent, or NaN as for no possessions played), the other
        rows have 3 usage teammates of 4; when only player 11 has a row, player 11's own rows
        have no usage teammate and a missing teammate_usage, not 0."""
        total = sum(_U4_USAGE.values())
        absent = {p: u for p, u in _U4_USAGE.items() if p != 14}
        for name, usage in (("absent", absent), ("NaN", {**absent, 14: np.nan})):
            for row in _u4_attach(usage=usage).to_dict("records"):
                player = int(row["playerId"])
                msg = f"{name} {row['chanceId']}:{player}"
                self.assertEqual(row["n_teammates"], 4, msg=msg)
                if player == 14:
                    self.assertEqual(row["n_usage_teammates"], 4, msg=msg)
                    self.assertEqual(row["teammate_usage"], total - 0.0625, msg=msg)
                else:
                    self.assertEqual(row["n_usage_teammates"], 3, msg=msg)
                    self.assertEqual(row["teammate_usage"], total - 0.0625 - _U4_USAGE[player], msg=msg)
        for row in _u4_attach(usage={11: 0.5}).to_dict("records"):
            msg = f"only 11 {row['chanceId']}:{row['playerId']}"
            self.assertEqual(row["n_teammates"], 4, msg=msg)
            if int(row["playerId"]) == 11:
                self.assertEqual(row["n_usage_teammates"], 0, msg=msg)
                self.assertTrue(np.isnan(row["teammate_usage"]), msg=msg)
            else:
                self.assertEqual(row["n_usage_teammates"], 1, msg=msg)
                self.assertEqual(row["teammate_usage"], 0.5, msg=msg)

    def test_season_usage_uses_total_rows_and_combines_aliases(self):
        """A tiny aggregate: a traded player's "total" row is used (not the sum of the team
        rows, which differs here), two raw ids of one person are summed before dividing, no
        possessions played gives NaN and a player without a row is absent. The panel then
        drops both the NaN and the absent teammate."""
        from ingest.canonicalize import CanonicalizationResult
        from scenarios.offball import season_usage

        aggregates = pd.DataFrame(
            [
                (11, "Player 11", "Team A", 50, 500),
                (12, "Player 12", "Team A", 20, 200),
                (12, "Player 12", "Team B", 30, 300),
                (12, "Player 12", "total", 90, 300),
                (13, "Player 13", "Team A", 10, 100),
                (113, "Player 13b", "Team C", 30, 100),
                (14, "Player 14", "Team A", 5, 0),
            ],
            columns=["player_id", "player_name", "team_name", "attempts", "possessions_played"],
        )
        canonical = CanonicalizationResult(
            mapping={113: 13}, name_by_canonical={13: "Player 13"},
            alias_table=pd.DataFrame(), low_similarity_pairs=pd.DataFrame(),
        )
        usage = season_usage(aggregates, canonical)
        self.assertEqual(sorted(usage.index.tolist()), [11, 12, 13, 14])
        self.assertAlmostEqual(usage[11], 0.1)
        self.assertAlmostEqual(usage[12], 0.3)  # 90 / 300; the team rows would give 0.1
        self.assertAlmostEqual(usage[13], 0.2)  # (10 + 30) / (100 + 100)
        self.assertTrue(np.isnan(usage[14]))
        raw = season_usage(aggregates)
        self.assertAlmostEqual(raw[13], 0.1)
        self.assertAlmostEqual(raw[113], 0.3)

        expected = {11: (0.5, 2), 12: (0.3, 2), 13: (0.4, 2), 14: (0.6, 3), 15: (0.6, 3)}
        for row in _u4_attach(usage=usage, canonical=canonical).to_dict("records"):
            player = int(row["playerId"])
            msg = f"{row['chanceId']}:{player}"
            self.assertAlmostEqual(row["teammate_usage"], expected[player][0], msg=msg)
            self.assertEqual(row["n_usage_teammates"], expected[player][1], msg=msg)
            self.assertEqual(row["n_teammates"], 4, msg=msg)

    # --- matchup reassignment --------------------------------------------

    def test_matchup_reassignment_on_synthetic_intervals(self):
        """One defender throughout (0), a switch mid-chance (1), overlapping intervals of one
        defender (0), overlapping intervals of two defenders (1), intervals filed under
        another chance (not counted), and no interval (0 defenders, flag missing)."""
        rows = _u4_by_key(_u4_attach())
        nan = np.nan
        expected = {
            ("A", 11): (1, 0.0), ("A", 12): (2, 1.0), ("A", 13): (1, 0.0), ("A", 14): (2, 1.0),
            ("A", 15): (1, 0.0), ("B", 15): (2, 1.0),
            **{("B", p): (0, nan) for p in (11, 12, 13, 14)},
            **{("C", p): (0, nan) for p in _U4_OFFENSE},
        }
        self.assertEqual(set(rows), set(expected))
        for key, (n_defenders, reassigned) in expected.items():
            row = rows[key]
            self.assertEqual(row["n_assigned_defenders"], n_defenders, msg=str(key))
            if np.isnan(reassigned):
                self.assertTrue(np.isnan(row["matchup_reassigned"]), msg=str(key))
            else:
                self.assertEqual(row["matchup_reassigned"], reassigned, msg=str(key))

    # --- zero open seconds -----------------------------------------------

    def test_zero_open_seconds_flag_matches_open_seconds_exactly(self):
        """open_seconds matches the hand count; the exclusion flag is True exactly where it is
        0 (the ball holder and the always-covered players) and False where it is missing."""
        from scenarios.offball import OFFSET_EXCLUDED_COLUMN

        out = _u4_attach()
        rows = _u4_by_key(out)
        for key, expected in self.OPEN_SECONDS.items():
            actual = rows[key]["open_seconds"]
            if np.isnan(expected):
                self.assertTrue(np.isnan(actual), msg=str(key))
                self.assertTrue(np.isnan(rows[key]["passes_per_open_second"]), msg=str(key))
            else:
                self.assertEqual(actual, expected, msg=str(key))
            self.assertIs(bool(rows[key][OFFSET_EXCLUDED_COLUMN]), expected == 0.0, msg=str(key))
        self.assertTrue(pd.api.types.is_bool_dtype(out[OFFSET_EXCLUDED_COLUMN].dtype))
        open_seconds = out["open_seconds"].to_numpy(dtype=float)
        np.testing.assert_array_equal(out[OFFSET_EXCLUDED_COLUMN].to_numpy(), open_seconds == 0.0)
        self.assertEqual(int(np.isnan(open_seconds).sum()), 4)
        # The flag concerns the exposure only: row A:12 received a pass but had no open second.
        self.assertEqual(rows[("A", 12)]["passes_received"], 1)
        self.assertEqual(rows[("A", 12)]["passes_while_open"], 0.0)
        self.assertEqual(rows[("A", 13)]["passes_while_open"], 1.0)

    def test_coverage_records_the_excluded_count_per_population(self):
        """opportunity_coverage's passes_per_open_second rows carry n_offset_excluded 4
        (usable), 3 (non-usable) and 7 (all), equal to the flagged rows of each population,
        and n_offset_missing 4, 0 and 4; open_seconds' n_zeros agrees."""
        from scenarios.offball import OFFSET_EXCLUDED_COLUMN, opportunity_coverage

        out = _u4_attach()
        coverage = opportunity_coverage(out)
        rows = coverage[coverage["measure"] == "passes_per_open_second"].set_index("population")
        zeros = coverage[coverage["measure"] == "open_seconds"].set_index("population")
        flag = out[OFFSET_EXCLUDED_COLUMN].to_numpy(dtype=bool)
        usable = out["usable"].to_numpy(dtype=bool)
        members = {"usable": usable, "non_usable": ~usable, "all": np.ones(len(out), dtype=bool)}
        for population, member in members.items():
            self.assertEqual(int(rows.loc[population, "n_offset_excluded"]), self.EXCLUDED[population])
            self.assertEqual(int((flag & member).sum()), self.EXCLUDED[population])
            self.assertEqual(int(rows.loc[population, "n_offset_missing"]), self.MISSING[population])
            self.assertEqual(int(zeros.loc[population, "n_zeros"]), self.EXCLUDED[population])
        # Measures without an offset leave the two counts missing.
        other = coverage[coverage["measure"] == "denial_share"]
        self.assertTrue(other["n_offset_excluded"].isna().all())

    def test_excluded_rows_are_identical_across_permutation_draws(self):
        """30 within-player-game draws, tiers rebuilt from each permuted order with
        flat_anomaly / anomaly_at: the tiers change (also on excluded rows) while the rows
        left out for open_seconds == 0, open_seconds itself and the coverage counts stay
        exactly those of the observed order."""
        from scenarios.anomaly import ANOMALY_COLUMNS, anomaly_at, flat_anomaly
        from scenarios.offball import OFFSET_EXCLUDED_COLUMN, opportunity_coverage

        shots = _u4_shots()
        panel = _u4_full_panel(shots)
        keys = np.array([f"{c}:{p}" for c, p in zip(panel["chanceId"], panel["playerId"])])
        group = panel["group"].to_numpy(dtype=np.int64)
        k = panel["k"].to_numpy(dtype=np.int64)
        observed_flat = flat_anomaly(shots, "p_primary")
        flat_index = np.where(group >= 0, observed_flat["_offsets"][np.maximum(group, 0)] + k, -1)
        observed = anomaly_at(observed_flat, flat_index)
        self.assertEqual(_u4_tiers(observed["tier"]), _u4_tiers(panel["tier"]))
        self.assertGreater(sum(t is not None for t in _u4_tiers(panel["tier"])), 5)

        excluded = set(keys[panel[OFFSET_EXCLUDED_COLUMN].to_numpy(dtype=bool)])
        self.assertEqual(len(excluded), self.EXCLUDED["all"])
        open_seconds = panel["open_seconds"].to_numpy(dtype=float)
        count_columns = ["measure", "population", "n_offset_excluded", "n_offset_missing"]
        observed_counts = opportunity_coverage(panel)[count_columns]
        flagged = panel[OFFSET_EXCLUDED_COLUMN].to_numpy(dtype=bool)

        rng = np.random.default_rng(4633)
        tier_changes = excluded_tier_changes = 0
        for draw in range(30):
            perm = shots.draw(rng)
            values = anomaly_at(flat_anomaly(shots, "p_primary", perm), flat_index)
            drawn = panel.copy()
            for name in ANOMALY_COLUMNS:
                drawn[name] = pd.Series(values[name], index=drawn.index, dtype=object if name == "tier" else None)
            tiers = _u4_tiers(drawn["tier"])
            changed = np.array([a != b for a, b in zip(tiers, _u4_tiers(observed["tier"]))])
            tier_changes += bool(changed.any())
            excluded_tier_changes += bool((changed & flagged).any())

            left_out = set(keys[drawn[OFFSET_EXCLUDED_COLUMN].to_numpy(dtype=bool)])
            self.assertEqual(left_out, excluded, msg=f"draw {draw}")
            np.testing.assert_array_equal(drawn["open_seconds"].to_numpy(dtype=float), open_seconds)
            pd.testing.assert_frame_equal(opportunity_coverage(drawn)[count_columns], observed_counts)
        self.assertGreaterEqual(tier_changes, 10)
        self.assertGreaterEqual(excluded_tier_changes, 5)

    def test_writing_coverage_to_a_temporary_directory_records_the_count(self):
        """write_opportunity_panel into a temporary directory: opportunity_coverage.csv
        records n_offset_excluded 4 / 3 / 7 and opportunity_panel.csv flags the same 7 rows."""
        from scenarios.offball import OFFSET_EXCLUDED_COLUMN, write_opportunity_panel

        panel = _u4_full_panel(_u4_shots())
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_opportunity_panel(tmp, panel=panel)
            for path in paths.values():
                self.assertEqual(os.path.dirname(os.path.abspath(path)), os.path.abspath(tmp))
            coverage = pd.read_csv(paths["opportunity_coverage"])
            table = pd.read_csv(paths["opportunity_panel"])
        rows = coverage[
            (coverage["panel"] == "opportunity") & (coverage["measure"] == "passes_per_open_second")
        ].set_index("population")
        for population, count in self.EXCLUDED.items():
            self.assertEqual(int(rows.loc[population, "n_offset_excluded"]), count)
            self.assertEqual(int(rows.loc[population, "n_offset_missing"]), self.MISSING[population])
        self.assertEqual(len(table), 15)
        flagged = table[OFFSET_EXCLUDED_COLUMN].astype(str).str.lower() == "true"
        self.assertEqual(int(flagged.sum()), 7)
        np.testing.assert_array_equal(flagged.to_numpy(), table["open_seconds"].to_numpy() == 0.0)

    @requires_hotness
    def test_real_coverage_counts_of_the_ten_games(self):
        """output/scenarios/opportunity_coverage.csv, when present: 2,853 rows left out of the
        passes-per-open-second model (2,511 usable, 342 non-usable). Read only."""
        from scenarios.offball import OPPORTUNITY_COVERAGE_CSV

        if not os.path.exists(OPPORTUNITY_COVERAGE_CSV):
            self.skipTest("output/scenarios/opportunity_coverage.csv not written")
        coverage = pd.read_csv(OPPORTUNITY_COVERAGE_CSV)
        rows = coverage[
            (coverage["panel"] == "opportunity") & (coverage["measure"] == "passes_per_open_second")
        ].set_index("population")
        zeros = coverage[
            (coverage["panel"] == "opportunity") & (coverage["measure"] == "open_seconds")
        ].set_index("population")
        for population, count in (("all", 2853), ("usable", 2511), ("non_usable", 342)):
            self.assertEqual(int(rows.loc[population, "n_offset_excluded"]), count, msg=population)
            self.assertEqual(int(zeros.loc[population, "n_zeros"]), count, msg=population)


def _p6_last_bin(first, end, clock, touched, fps=25):
    """Independent reference for the last bin of one player-chance, in plain ints.

    The bin of a frame f is (f - clock) // fps. Untouched: the bin of the
    chance end, or bin 0 when the chance does not end after the clock start.
    Touched: the bin of the first touch, bin 0 when the touch is before the
    clock start, the end bin when it is after the chance end."""
    end_bin = (end - clock) // fps if end > clock else 0
    if not touched:
        return end_bin
    if first < clock:
        return 0
    if first > end:
        return end_bin
    return min((first - clock) // fps, end_bin)


def _p6_random_opportunity(rng):
    """A random synthetic opportunity panel plus per-chance case labels.

    Chances mix ordinary, long (past the 24 s cap), end == start, end before
    start and bin-edge spans; frontcourtFrame is null on about a quarter.
    First touches fall before the start, inside, at the edges, or after the end."""
    tiers = np.array(["reference", "ordinary", "moderate", "far"], dtype=object)
    records = []
    cases = {"end_eq_start": 0, "end_before_start": 0, "long": 0, "null_frontcourt": 0,
             "touch_before_start": 0, "touch_after_end": 0, "touchless": 0}
    for game_id in range(1, int(rng.integers(1, 4)) + 1):
        for chance_no in range(int(rng.integers(1, 7))):
            start = int(rng.integers(1_000, 200_000))
            kind = rng.choice(["normal", "long", "equal", "before", "edge"])
            if kind == "normal":
                end = start + int(rng.integers(1, 25 * 20))
            elif kind == "long":
                end = start + int(rng.integers(25 * 25, 25 * 150))
                cases["long"] += 1
            elif kind == "equal":
                end = start
                cases["end_eq_start"] += 1
            elif kind == "before":
                end = start - int(rng.integers(1, 2_500))
                cases["end_before_start"] += 1
            else:
                end = start + 25 * int(rng.integers(1, 30)) - int(rng.integers(0, 2))
            if rng.random() < 0.25:
                frontcourt = np.nan
                cases["null_frontcourt"] += 1
            else:
                lo, hi = min(start, end) - 100, max(start, end) + 100
                frontcourt = float(rng.integers(lo, hi + 1))
            chance_id = 1_000 * game_id + chance_no
            for player_no in range(int(rng.integers(1, 6))):
                touched = rng.random() < 0.5
                first = np.nan
                if touched:
                    where = rng.choice(["before", "inside", "at_start", "at_end", "after"])
                    lo, hi = min(start, end), max(start, end)
                    if where == "before":
                        first = start - int(rng.integers(1, 500))
                    elif where == "inside":
                        first = int(rng.integers(lo, hi + 1))
                    elif where == "at_start":
                        first = start
                    elif where == "at_end":
                        first = end
                    else:
                        first = end + int(rng.integers(1, 500))
                    cases["touch_before_start"] += int(first < start)
                    cases["touch_after_end"] += int(first > end)
                    first = float(first)
                else:
                    cases["touchless"] += 1
                z = float(rng.normal(0, 1.5)) if rng.random() < 0.8 else np.nan
                records.append({
                    "gameId": game_id, "chanceId": chance_id,
                    "possessionId": f"p{game_id}-{chance_no // 2}",
                    "period": int(rng.integers(1, 5)),
                    "playerId": 100 + player_no, "canonical_player_id": 500 + player_no,
                    "minutesPlayedBefore": float(rng.uniform(0, 40)),
                    "chance_startType": str(rng.choice(["inbound", "rebound", "steal"])),
                    "transition": bool(rng.random() < 0.3),
                    "qualityIndex": int(rng.integers(0, 6)),
                    "usable": bool(rng.random() < 0.8),
                    "frontcourtFrame": frontcourt,
                    "reference_frame": start, "chance_endFrame": end,
                    "quarter_third": int(rng.integers(1, 4)),
                    "touch_count": int(rng.integers(1, 4)) if touched else 0,
                    "any_touch": int(touched), "first_touch_frame": first,
                    "passes_received": int(rng.integers(0, 3)),
                    "follow_up_same_possession": int(rng.random() < 0.2),
                    "group": game_id * 10 + player_no, "k": int(rng.integers(0, 8)),
                    "z": z, "tier": tiers[int(rng.integers(0, 4))] if np.isfinite(z) else np.nan,
                    "n_prior": int(rng.integers(0, 8)),
                    "prior_makes": int(rng.integers(0, 6)),
                    "prior_make_streak": int(rng.integers(0, 4)),
                    "z_q": z, "tier_q": "far" if np.isfinite(z) else np.nan,
                })
    return pd.DataFrame.from_records(records), cases


class TestHazardCensoringProperty(unittest.TestCase):
    """Property 6 (hazard censoring): each player-chance has bins 0..L with no
    gaps, L the bin of the first touch (clipped into the chance) or, without a
    touch, the bin of the chance end; the event is 1 only in the first-touch
    bin; touchless player-chances are kept with only zero-event bins; time_bin
    is bin_index capped; every bin repeats its parent's columns. The frontcourt
    clock drops, and counts, rows without a frontcourtFrame.

    """

    TRIALS = 150
    SEED = 20_466

    def _check_panel(self, opportunity, panel, clock_col, cap):
        """Assert the property for one panel built from the rows of ``opportunity`` it keeps."""
        from scenarios.opportunity import (
            PERSON_SECOND_BIN_COLUMNS,
            PERSON_SECOND_OPTIONAL_COLUMNS,
            PERSON_SECOND_PARENT_COLUMNS,
        )

        expected_last = []
        for row in opportunity.itertuples(index=False):
            touched = int(row.any_touch) == 1
            first = int(row.first_touch_frame) if touched else None
            expected_last.append(_p6_last_bin(
                first, int(row.chance_endFrame), int(getattr(row, clock_col)), touched
            ))
        expected_last = np.asarray(expected_last, dtype=np.int64)
        n_bins = expected_last + 1

        optional = [c for c in PERSON_SECOND_OPTIONAL_COLUMNS if c in opportunity.columns]
        carried = [*PERSON_SECOND_PARENT_COLUMNS, *optional]
        self.assertEqual(list(panel.columns), [*carried, *PERSON_SECOND_BIN_COLUMNS])
        self.assertEqual(len(panel), int(n_bins.sum()))

        # Parent columns repeated unchanged, in opportunity order, one block per player-chance.
        parent = np.repeat(np.arange(len(opportunity)), n_bins)
        expected_parent = opportunity.loc[:, carried].take(parent).reset_index(drop=True)
        pd.testing.assert_frame_equal(panel.loc[:, carried], expected_parent)

        # Bins 0..L with no gaps, and nothing after the first-touch bin.
        bins = np.concatenate([np.zeros(0, dtype=np.int64), *(np.arange(n) for n in n_bins)])
        np.testing.assert_array_equal(panel["bin_index"].to_numpy(), bins)

        # time_bin follows the cap; the clock start is the chosen clock column.
        np.testing.assert_array_equal(panel["time_bin"].to_numpy(), np.minimum(bins, cap))
        clock = opportunity[clock_col].to_numpy(dtype=float)[parent]
        np.testing.assert_array_equal(panel["clock_start_frame"].to_numpy(dtype=float), clock)

        # Exactly one event, in the last bin, when touched; none otherwise.
        touched = opportunity["any_touch"].to_numpy() == 1
        event = panel["first_touch_hazard"].to_numpy()
        self.assertTrue(np.isin(event, (0, 1)).all())
        per_chance = np.bincount(parent, weights=event, minlength=len(opportunity)).astype(int)
        np.testing.assert_array_equal(per_chance, touched.astype(int))
        last_rows = np.cumsum(n_bins) - 1
        np.testing.assert_array_equal(event[last_rows], touched.astype(int))
        self.assertEqual(int(event.sum()), int(touched.sum()))
        return per_chance

    def test_chance_start_clock_bins_and_events(self):
        from scenarios.opportunity import (
            TIME_BIN_CAP,
            build_person_second_panel,
            person_second_summary,
            time_bin_counts,
        )

        rng = np.random.default_rng(self.SEED)
        totals = {}
        for trial in range(self.TRIALS):
            opportunity, cases = _p6_random_opportunity(rng)
            for key, value in cases.items():
                totals[key] = totals.get(key, 0) + value
            cap = TIME_BIN_CAP if trial % 3 else int(rng.integers(0, 31))
            with self.subTest(trial=trial, cap=cap):
                panel = build_person_second_panel(opportunity, time_bin_cap=cap)
                self._check_panel(opportunity, panel, "reference_frame", cap)

                # No player-chance dropped, touchless ones included.
                keys = ["gameId", "chanceId", "playerId"]
                kept = panel.drop_duplicates(keys)[keys].reset_index(drop=True)
                pd.testing.assert_frame_equal(kept, opportunity[keys].reset_index(drop=True))
                touchless = panel[panel["any_touch"] == 0]
                self.assertEqual(int(touchless["first_touch_hazard"].sum()), 0)
                self.assertEqual(touchless.drop_duplicates(keys).shape[0],
                                 int((opportunity["any_touch"] == 0).sum()))

                summary = person_second_summary(opportunity, panel, time_bin_cap=cap)
                n_touched = int((opportunity["any_touch"] == 1).sum())
                self.assertEqual(summary["dropped_player_chances"], 0)
                self.assertEqual(summary["dropped_chances"], 0)
                self.assertEqual(summary["player_chances"], len(opportunity))
                self.assertEqual(summary["events"], n_touched)
                self.assertEqual(summary["touched_player_chances"], n_touched)
                self.assertEqual(summary["censored_player_chances"], len(opportunity) - n_touched)
                self.assertEqual(summary["rows"], len(panel))

                counts = time_bin_counts(panel)
                self.assertEqual(int(counts["rows"].sum()), len(panel))
                self.assertEqual(int(counts["events"].sum()), n_touched)
                self.assertLessEqual(int(counts["time_bin"].max()), cap)

        # The generator reached every edge case the property is about.
        for key in ("end_eq_start", "end_before_start", "long", "touch_before_start",
                    "touch_after_end", "touchless"):
            self.assertGreater(totals[key], 0, msg=key)

    def test_frontcourt_clock_drops_and_counts_null_rows(self):
        from scenarios.opportunity import build_person_second_panel, person_second_summary

        rng = np.random.default_rng(self.SEED + 1)
        dropped_total = 0
        for trial in range(self.TRIALS):
            opportunity, _ = _p6_random_opportunity(rng)
            with self.subTest(trial=trial):
                panel = build_person_second_panel(opportunity, clock="frontcourt")
                has_frontcourt = opportunity["frontcourtFrame"].notna()
                kept = opportunity.loc[has_frontcourt].reset_index(drop=True)
                self._check_panel(kept, panel, "frontcourtFrame", 24)
                self.assertFalse(panel["frontcourtFrame"].isna().any())

                summary = person_second_summary(opportunity, panel)
                n_null = int((~has_frontcourt).sum())
                null_chances = opportunity.loc[~has_frontcourt].drop_duplicates(
                    ["gameId", "chanceId"]).shape[0]
                self.assertEqual(summary["dropped_player_chances"], n_null)
                self.assertEqual(summary["dropped_chances"], null_chances)
                self.assertEqual(summary["player_chances"], len(kept))
                self.assertEqual(summary["events"], int((kept["any_touch"] == 1).sum()))
                dropped_total += n_null
        self.assertGreater(dropped_total, 0)


# A field left out of a pass record (as opposed to present with a missing value).
_P7_ABSENT = object()
# Raw ids of the two teams' players in the Property 7 games.
_P7_TEAMS = {100: tuple(range(1, 11)), 200: tuple(range(11, 21))}
# A raw id on no roster.
_P7_STRANGER = 99


def _p7_complete(rng, true_share=0.55):
    """A ``passes.complete`` value in one of its readable forms, and whether it reads as true.

    Missing forms (absent, None, NaN, pd.NA, blank text) read as not complete."""
    true_forms = (True, np.bool_(True), 1, 1.0, np.int64(1), "true", " True ", "1", "1.0")
    false_forms = (False, np.bool_(False), 0, 0.0, np.float64(0.0), "false", "FALSE", "0")
    missing_forms = (_P7_ABSENT, None, np.nan, pd.NA, "", "  ")
    if rng.random() < true_share:
        return true_forms[int(rng.integers(len(true_forms)))], True
    if rng.random() < 0.7:
        return false_forms[int(rng.integers(len(false_forms)))], False
    return missing_forms[int(rng.integers(len(missing_forms)))], False


def _p7_id(rng, player):
    """A raw player id written in one of the forms a record may hold it in."""
    forms = (int(player), np.int64(player), float(player), np.float64(player), str(player))
    return forms[int(rng.integers(len(forms)))]


def _p7_missing(rng):
    """A missing id: the field absent, or present as None, NaN, pd.NA or blank text."""
    forms = (_P7_ABSENT, None, np.nan, pd.NA, "", "   ")
    return forms[int(rng.integers(len(forms)))]


def _p7_put(record, field, value):
    """Set ``record[field]`` unless ``value`` is ``_P7_ABSENT``."""
    if value is not _P7_ABSENT:
        record[field] = value


def _p7_pass(rng, number, chance_id, offense, defense):
    """One random pass record in ``chance_id`` and the credited receiver, or None.

    Mixes completed and incomplete passes, receiverId set or missing, self-passes
    (passer == receiver, often written in different forms), intercepted passes
    whose toReceiverId names a defender or an offensive player of the chance,
    and receivers on and off the chance's offensive roster. The credited
    receiver is the restated rule: complete, receiverId set, passer != receiver;
    toReceiverId plays no part."""
    everyone = [*_P7_TEAMS[100], *_P7_TEAMS[200], _P7_STRANGER]
    complete_value, is_complete = _p7_complete(rng)
    if rng.random() < 0.8:
        u = rng.random()
        if offense and u < 0.65:
            pool = offense
        elif defense and u < 0.85:
            pool = defense
        else:
            pool = everyone
        receiver = int(rng.choice(pool))
        receiver_value = _p7_id(rng, receiver)
    else:
        receiver, receiver_value = None, _p7_missing(rng)
    u = rng.random()
    if receiver is not None and u < 0.25:
        passer = receiver
    elif u < 0.35:
        passer = None
    else:
        passer = int(rng.choice(offense or everyone))
    passer_value = _p7_id(rng, passer) if passer is not None else _p7_missing(rng)
    credited = receiver if is_complete and receiver is not None and passer != receiver else None

    record = {"id": f"pass-{number}", "startFrame": 1000 + number}
    _p7_put(record, "complete", complete_value)
    _p7_put(record, "receiverId", receiver_value)
    _p7_put(record, "passerId", passer_value)
    u = rng.random()
    if u < 0.55:
        # An intercepting defender, or an offensive player of the chance (a panel player).
        pool = offense if offense and rng.random() < 0.6 else (defense or everyone)
        record["toReceiverId"] = _p7_id(rng, int(rng.choice(pool)))
    elif u < 0.75:
        _p7_put(record, "toReceiverId", _p7_missing(rng))
    # A pass that is not credited may lack its chance; a credited one never does.
    if credited is None and rng.random() < 0.1:
        _p7_put(record, "chanceId", (None, _P7_ABSENT)[int(rng.integers(2))])
    else:
        record["chanceId"] = chance_id
    return record, credited


def _p7_game(rng, game_id):
    """One synthetic game's dynamic events and its ground truth.

    Chances ``c0``..``cN`` (the ids repeat across games on purpose) each have
    an offensive roster of 1 to 5 players and 0 to 5 defenders; the last chance
    has no ``chance_players`` records. Passes fall in any chance, including the
    roster-less one, or in a chance id the game does not have. Returns
    ``(events, rosters, credits)``: ``rosters`` maps each chance to its
    (offense, defense) ids and ``credits`` lists ``(record, chanceId or None,
    credited receiver or None)`` per pass."""
    n_chances = int(rng.integers(1, 5))
    chances, chance_players, rosters = [], [], {}
    for c in range(n_chances + 1):
        chance_id = f"c{c}"
        start = 1000 + 500 * c
        chances.append({
            "id": chance_id, "possessionId": f"poss-{c // 2}", "period": 1,
            "startFrame": start, "endFrame": start + 300, "startGameClock": 500.0 - 20 * c,
            "qualityIndex": int(rng.integers(0, 6)),
        })
        if c == n_chances:
            rosters[chance_id] = ([], [])
            continue
        off_team = int(rng.choice([100, 200]))
        offense = rng.choice(_P7_TEAMS[off_team], size=int(rng.integers(1, 6)), replace=False).tolist()
        defense = rng.choice(_P7_TEAMS[300 - off_team], size=int(rng.integers(0, 6)), replace=False).tolist()
        rosters[chance_id] = (offense, defense)
        records = [{"chanceId": chance_id, "playerId": p, "offense": True} for p in offense]
        records += [{"chanceId": chance_id, "playerId": p, "offense": False} for p in defense]
        chance_players.extend(records[i] for i in rng.permutation(len(records)))

    targets = [*rosters, "ghost-chance"]
    credits = []
    for number in range(int(rng.integers(0, 30))):
        chance_id = targets[int(rng.integers(len(targets)))]
        offense, defense = rosters.get(chance_id, ([], []))
        record, credited = _p7_pass(rng, number, chance_id, offense, defense)
        credits.append((record, record.get("chanceId"), credited))
    events = {"chances": chances, "chance_players": chance_players, "touches": [],
              "passes": [record for record, _, _ in credits]}
    return events, rosters, credits


def _p7_games(rng):
    """1 to 3 synthetic games with distinct random ids: ``{gameId: (events, rosters, credits)}``."""
    ids = rng.choice(np.arange(1, 10), size=int(rng.integers(1, 4)), replace=False)
    return {int(g): _p7_game(rng, int(g)) for g in ids}


def _p7_received(panel):
    """``{(gameId, chanceId, playerId): passes_received}`` of a built opportunity panel."""
    return {
        (int(g), c, int(p)): int(n)
        for g, c, p, n in panel[["gameId", "chanceId", "playerId", "passes_received"]].itertuples(index=False)
    }


def _p7_describe(credits, chance_id):
    """The passes of one chance with their credited receivers, for failure messages."""
    return [(record, credited) for record, chance, credited in credits if chance == chance_id]


class TestSelfPassExclusionProperty(unittest.TestCase):
    """Property 7 (self-pass exclusion): ``passes_received`` counts only
    completed passes whose ``receiverId`` is the player and whose passer is
    not the receiver, in the row's own chance; ``toReceiverId`` (the
    intercepting defender) never contributes.

    """

    TRIALS = 150
    RECORDS = 3000
    SEED = 20_467

    def test_completed_pass_receiver_matches_the_restated_rule(self):
        """On random records with every readable form of ``complete`` and the ids,
        missing fields included, the credited receiver is the restated rule's,
        as a plain int, whatever ``toReceiverId`` holds."""
        from scenarios.opportunity import completed_pass_receiver

        rng = np.random.default_rng(self.SEED)
        seen = {"credited": 0, "self_pass": 0, "incomplete_with_receiver": 0, "no_receiver": 0}
        for n in range(self.RECORDS):
            offense = rng.choice(_P7_TEAMS[100], size=int(rng.integers(0, 6)), replace=False).tolist()
            defense = rng.choice(_P7_TEAMS[200], size=int(rng.integers(0, 6)), replace=False).tolist()
            record, credited = _p7_pass(rng, n, "c0", offense, defense)
            with self.subTest(record=record):
                actual = completed_pass_receiver(record)
                self.assertEqual(actual, credited)
                if credited is not None:
                    self.assertIs(type(actual), int)
                # toReceiverId never matters: absent, missing, or any player, the receiver among them.
                for value in (_P7_ABSENT, None, credited, _P7_STRANGER, *offense, *defense):
                    variant = {k: v for k, v in record.items() if k != "toReceiverId"}
                    _p7_put(variant, "toReceiverId", value)
                    self.assertEqual(completed_pass_receiver(variant), credited)
            receiver = record.get("receiverId", None)
            has_receiver = receiver is not None and str(receiver).strip() not in ("", "nan", "<NA>")
            if credited is not None:
                seen["credited"] += 1
            elif not has_receiver:
                seen["no_receiver"] += 1
            elif record.get("passerId") is not None and str(record.get("passerId")).strip() not in (
                "", "nan", "<NA>"
            ) and float(record["passerId"]) == float(receiver):
                seen["self_pass"] += 1
            else:
                seen["incomplete_with_receiver"] += 1
        for key, count in seen.items():
            self.assertGreater(count, 50, msg=key)

    def test_a_completed_self_pass_is_never_credited(self):
        """A completed pass whose passer equals its receiver, in any pair of id forms, gives None."""
        from scenarios.opportunity import completed_pass_receiver

        rng = np.random.default_rng(self.SEED + 1)
        for _ in range(500):
            player = int(rng.integers(1, 1_000_000))
            record = {"complete": _p7_complete(rng, true_share=1.0)[0],
                      "passerId": _p7_id(rng, player), "receiverId": _p7_id(rng, player),
                      "toReceiverId": _p7_id(rng, int(rng.integers(1, 1_000_000)))}
            with self.subTest(record=record):
                self.assertIsNone(completed_pass_receiver(record))
                # The same pass to anyone else is credited to that receiver.
                record["receiverId"] = _p7_id(rng, player + 1)
                self.assertEqual(completed_pass_receiver(record), player + 1)

    def test_unreadable_complete_flag_raises(self):
        from scenarios.opportunity import completed_pass_receiver

        for value in ("yes", "complete", 2, -1, 0.5, "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                completed_pass_receiver({"complete": value, "passerId": 1, "receiverId": 2})

    def test_passes_received_counts_only_credited_passes_in_the_chance(self):
        """Over random games, every row's passes_received equals an independent count
        of the credited passes to that player in that chance and game; the counts are
        unchanged when toReceiverId is rewritten to name panel players, when every
        self-pass is removed, and when completed self-passes are added for every row."""
        from collections import Counter

        from scenarios.opportunity import build_opportunity_panel

        rng = np.random.default_rng(self.SEED + 2)
        seen = Counter()
        for trial in range(self.TRIALS):
            games = _p7_games(rng)
            events = {g: game[0] for g, game in games.items()}
            with self.subTest(trial=trial):
                panel = build_opportunity_panel(events)
                received = _p7_received(panel)

                # The rows are the offensive roster records, and nothing else.
                expected_keys = {
                    (g, c, int(p)) for g, (_, rosters, _) in games.items()
                    for c, (offense, _) in rosters.items() for p in offense
                }
                self.assertEqual(set(received), expected_keys)
                self.assertEqual(len(received), len(panel))

                expected = Counter()
                for g, (_, rosters, credits) in games.items():
                    for record, chance, credited in credits:
                        if credited is not None:
                            expected[(g, chance, credited)] += 1
                        seen["passes"] += 1
                        if credited is not None and (g, chance, credited) in expected_keys:
                            seen["credited_on_panel"] += 1
                        elif credited is not None:
                            seen["credited_off_panel"] += 1
                        to_receiver = record.get("toReceiverId")
                        offense = rosters.get(chance, ([], []))[0]
                        if (credited is None and not isinstance(to_receiver, str)
                                and to_receiver is not None and not pd.isna(to_receiver)
                                and int(to_receiver) in offense):
                            seen["uncredited_to_receiver_on_panel"] += 1
                for key, count in received.items():
                    g, c, p = key
                    self.assertEqual(
                        count, expected.get(key, 0),
                        msg=f"game {g} chance {c} player {p}: {_p7_describe(games[g][2], c)}",
                    )
                self.assertEqual(sum(received.values()),
                                 sum(n for key, n in expected.items() if key in expected_keys))

                # toReceiverId never contributes: point it at panel players, or drop it.
                rewritten = {}
                for g, (game, rosters, credits) in games.items():
                    passes = []
                    for record, chance, _ in credits:
                        variant = {k: v for k, v in record.items() if k != "toReceiverId"}
                        offense = rosters.get(chance, ([], []))[0]
                        if offense and rng.random() < 0.8:
                            variant["toReceiverId"] = _p7_id(rng, int(rng.choice(offense)))
                        passes.append(variant)
                    rewritten[g] = {**game, "passes": passes}
                self.assertEqual(_p7_received(build_opportunity_panel(rewritten)), received)

                # Self-passes never count: removing them changes nothing ...
                stripped = {}
                for g, (game, _, credits) in games.items():
                    kept = []
                    for record, _, credited in credits:
                        receiver, passer = record.get("receiverId"), record.get("passerId")
                        is_self = all(
                            v is not None and not (isinstance(v, str) and not v.strip())
                            and not pd.isna(v) for v in (receiver, passer)
                        ) and float(receiver) == float(passer)
                        seen["self_passes"] += int(is_self)
                        if not is_self:
                            kept.append(record)
                    stripped[g] = {**game, "passes": kept}
                self.assertEqual(_p7_received(build_opportunity_panel(stripped)), received)

                # ... and nor does adding completed self-passes for every row's player.
                padded = {}
                for g, (game, rosters, _) in games.items():
                    extra = []
                    for c, (offense, _) in rosters.items():
                        for p in offense:
                            for _ in range(int(rng.integers(1, 3))):
                                extra.append({
                                    "id": f"self-{c}-{p}-{len(extra)}", "chanceId": c,
                                    "complete": _p7_complete(rng, true_share=1.0)[0],
                                    "passerId": _p7_id(rng, p), "receiverId": _p7_id(rng, p),
                                    "toReceiverId": _p7_id(rng, p),
                                })
                    passes = list(game["passes"]) + extra
                    padded[g] = {**game, "passes": [passes[i] for i in rng.permutation(len(passes))]}
                self.assertEqual(_p7_received(build_opportunity_panel(padded)), received)
                seen["games"] += len(games)

        # At least 100 games, and the generator reached the cases the property is about.
        self.assertGreaterEqual(seen["games"], 100)
        for key in ("credited_on_panel", "credited_off_panel", "uncredited_to_receiver_on_panel",
                    "self_passes"):
            self.assertGreater(seen[key], 50, msg=key)


# Property 4 generators: two teams of 12 players; 999 belongs to neither team.
_P4_TEAMS = (tuple(range(1, 13)), tuple(range(101, 113)))
_P4_STRANGER = 999
_P4_TRUE_FLAGS = (True, 1, "true", np.True_)
_P4_FALSE_FLAGS = (False, 0, "false", np.False_)
_P4_LIST_MODES = ("exact", "exact", "drop", "add", "duplicate", "mixed", "empty", "absent", "null")


def _p4_id(rng, player):
    """A raw player id as an ``offPlayerIds`` entry: int, numpy int or integral float."""
    form = int(rng.integers(3))
    return int(player) if form == 0 else np.int64(player) if form == 1 else float(player)


def _p4_off_player_ids(rng, roster, defenders, off_pool):
    """A perturbed ``offPlayerIds`` for one chance and the disagreements planted in it.

    Returns ``(listed, planted)``: ``listed`` is the list, or ``"absent"`` /
    ``None`` for a missing field; ``planted`` is a list of ``(issue, playerId or
    None)``. The planted issues are recorded from the perturbation chosen, not
    read back from ``listed``.
    """
    mode = _P4_LIST_MODES[int(rng.integers(len(_P4_LIST_MODES)))]
    planted = []
    if not roster:
        planted.append(("chance_without_roster", None))
    if mode in ("absent", "null"):
        planted.append(("missing_offPlayerIds", None))
        planted += [("missing_from_offPlayerIds", p) for p in roster]
        return ("absent" if mode == "absent" else None), planted
    if mode == "empty":
        planted.append(("empty_offPlayerIds", None))
        planted += [("missing_from_offPlayerIds", p) for p in roster]
        return [], planted

    mixed = mode == "mixed"
    drop = mode == "drop" or (mixed and rng.random() < 0.6)
    add = mode == "add" or (mixed and rng.random() < 0.6)
    duplicate = mode == "duplicate" or (mixed and rng.random() < 0.6)

    dropped = []
    if drop and roster:
        size = int(rng.integers(1, len(roster) + 1))
        dropped = [int(p) for p in rng.choice(roster, size=size, replace=False)]
    kept = [p for p in roster if p not in dropped]
    added = []
    if add:
        # Outsiders: a bench teammate, a defender of this very chance, or a stranger.
        candidates = sorted({p for p in off_pool if p not in roster} | set(defenders) | {_P4_STRANGER})
        size = int(rng.integers(1, 3))
        added = [int(p) for p in rng.choice(candidates, size=size, replace=False)]
    repeated = []
    if duplicate and kept + added:
        pool = kept + added
        size = int(rng.integers(1, min(2, len(pool)) + 1))
        repeated = [int(p) for p in rng.choice(pool, size=size, replace=False)]

    listed = kept + added + [p for p in repeated for _ in range(int(rng.integers(1, 3)))]
    listed = [listed[i] for i in rng.permutation(len(listed))]
    planted += [("missing_from_offPlayerIds", p) for p in dropped]
    planted += [("missing_from_chance_players", p) for p in added]
    planted += [("duplicate_in_offPlayerIds", p) for p in repeated]
    if not listed:
        # Every roster player dropped, or no roster and nothing added: the list is empty.
        planted.append(("empty_offPlayerIds", None))
    return [_p4_id(rng, p) for p in listed], planted


def _p4_game(rng, game_id):
    """One synthetic game's dynamic events and the ground truth planted in it.

    Chance ids ``c0``, ``c1``, ... repeat across games, so every lookup has to
    be keyed by game. Returns ``(events, truth)`` with ``truth`` holding
    ``offense`` (the ``(chanceId, playerId)`` of each ``offense = true`` record,
    in record order), ``defense`` (the keys of ``offense = false`` records),
    ``touches`` (touches per (chanceId, playerId)), ``frames`` (their start
    frames), ``issues`` (planted ``(issue, chanceId, playerId or None)``) and
    ``chances`` (the chance ids).
    """
    from collections import Counter, defaultdict

    chances, records, touches = [], [], []
    issues = Counter()
    frames = defaultdict(list)
    start = int(rng.integers(0, 5000))
    for number in range(int(rng.integers(1, 9))):
        chance_id = f"c{number}"
        end = start + int(rng.integers(0, 400))
        attacking = int(rng.integers(2))
        off_pool, def_pool = _P4_TEAMS[attacking], _P4_TEAMS[1 - attacking]
        size = int(rng.choice([0, 1, 3, 5, 5, 5, 5, 6]))
        roster = [int(p) for p in rng.choice(off_pool, size=size, replace=False)]
        defenders = [int(p) for p in rng.choice(def_pool, size=5, replace=False)]
        listed, planted = _p4_off_player_ids(rng, roster, defenders, off_pool)
        chance = {
            "id": chance_id, "possessionId": f"poss-{game_id}-{number // 2}",
            "period": int(rng.integers(1, 6)), "startFrame": start, "endFrame": end,
            "startGameClock": float(rng.uniform(0.0, 600.0)), "qualityIndex": int(rng.integers(0, 6)),
            "offPlayerIds": listed, "defPlayerIds": list(defenders),
        }
        if isinstance(listed, str):
            del chance["offPlayerIds"]
        chances.append(chance)
        issues.update((issue, chance_id, player) for issue, player in planted)

        for player in roster:
            flag = _P4_TRUE_FLAGS[int(rng.integers(len(_P4_TRUE_FLAGS)))]
            records.append((True, {"chanceId": chance_id, "playerId": player, "offense": flag,
                                   "minutesPlayedBefore": float(rng.uniform(0.0, 40.0))}))
            # About 45% of offensive players never touch the ball.
            count = 0 if rng.random() < 0.45 else int(rng.integers(1, 5))
            for _ in range(count):
                frame = int(rng.integers(start - 30, end + 1))
                touches.append({"chanceId": chance_id, "playerId": player, "startFrame": frame})
                frames[(chance_id, player)].append(frame)
        for player in defenders:
            flag = _P4_FALSE_FLAGS[int(rng.integers(len(_P4_FALSE_FLAGS)))]
            records.append((False, {"chanceId": chance_id, "playerId": player, "offense": flag}))
        # Touches that match no row: by a defender, and by a teammate off the roster.
        for player in (defenders[0], next(p for p in off_pool if p not in roster)):
            if rng.random() < 0.5:
                touches.append({"chanceId": chance_id, "playerId": player, "startFrame": start})
        start = end + int(rng.integers(1, 100))

    records = [records[i] for i in rng.permutation(len(records))]
    touches = [touches[i] for i in rng.permutation(len(touches))]
    truth = {
        "offense": [(r["chanceId"], r["playerId"]) for is_offense, r in records if is_offense],
        "defense": {(r["chanceId"], r["playerId"]) for is_offense, r in records if not is_offense},
        "touches": Counter((t["chanceId"], t["playerId"]) for t in touches),
        "frames": dict(frames),
        "issues": issues,
        "chances": [c["id"] for c in chances],
    }
    events = {"chances": chances, "chance_players": [r for _, r in records], "touches": touches,
              "passes": []}
    return events, truth


def _p4_fingerprint(frame):
    """Bytes of a frame's labels, dtypes and values, independent of pandas' block layout."""
    import pickle

    parts = [pickle.dumps(list(frame.columns)), pickle.dumps(frame.index), pickle.dumps(frame.attrs)]
    for column in frame.columns:
        values = frame[column].to_numpy()
        parts.append(str(frame[column].dtype).encode())
        parts.append(pickle.dumps(values.tolist()) if values.dtype == object else values.tobytes())
    return b"\x00".join(parts)


class TestOpportunityPopulationProperty(unittest.TestCase):
    """Property 4 (opportunity population exactness): the opportunity panel has
    exactly one row per ``offense = true`` ``chance_players`` record, zero-touch
    rows included; every disagreement with ``chances.offPlayerIds`` is reported
    with its label and nothing else is; the reconciliation leaves the panel as
    it was.

    """

    ITERATIONS = 40
    GAMES_PER_ITERATION = 3

    def test_population_touch_counts_and_reconciliation(self):
        import copy
        from collections import Counter

        from scenarios.opportunity import (
            RECONCILIATION_ISSUES,
            build_opportunity_panel,
            reconcile_offplayers,
            reconciliation_summary,
        )

        rng = np.random.default_rng(20250604)
        games_seen = zero_touch_rows = touched_rows = defense_records = 0
        planted_labels = Counter()
        for iteration in range(self.ITERATIONS):
            game_ids = [int(g) for g in rng.choice(np.arange(100000, 200000), self.GAMES_PER_ITERATION,
                                                   replace=False)]
            events, truths = {}, {}
            for game_id in game_ids:  # insertion order is not sorted
                events[game_id], truths[game_id] = _p4_game(rng, game_id)
            games_seen += len(game_ids)
            snapshot = copy.deepcopy(events)

            panel = build_opportunity_panel(events)
            context = f"iteration {iteration}, games {game_ids}"

            # Rows are exactly the offense = true records, games ascending, record order kept.
            expected_keys = [(g, c, p) for g in sorted(game_ids) for c, p in truths[g]["offense"]]
            actual_keys = list(zip(panel["gameId"].tolist(), panel["chanceId"].tolist(),
                                   panel["playerId"].tolist()))
            self.assertEqual(actual_keys, expected_keys, msg=context)
            defense = {(g, c, p) for g in game_ids for c, p in truths[g]["defense"]}
            defense_records += len(defense)
            self.assertFalse(defense & set(actual_keys), msg=f"{context}: defense records in the panel")

            # touch_count against an independent count; zero-touch rows are kept.
            for row in panel.itertuples(index=False):
                truth = truths[row.gameId]
                key = (row.chanceId, row.playerId)
                count = truth["touches"].get(key, 0)
                where = f"{context}, row {(row.gameId, row.chanceId, row.playerId)}"
                self.assertEqual(row.touch_count, count, msg=where)
                self.assertEqual(row.any_touch, int(count > 0), msg=where)
                if count == 0:
                    zero_touch_rows += 1
                    self.assertTrue(np.isnan(row.first_touch_frame), msg=where)
                else:
                    touched_rows += 1
                    self.assertEqual(row.first_touch_frame, min(truth["frames"][key]), msg=where)

            # Reconciliation: planted disagreements exactly, with the right flags.
            before_bytes, before_copy = _p4_fingerprint(panel), panel.copy(deep=True)
            report = reconcile_offplayers(panel, events)
            summary = reconciliation_summary(panel, events)
            self.assertEqual(_p4_fingerprint(panel), before_bytes, msg=f"{context}: panel changed")
            pd.testing.assert_frame_equal(panel, before_copy, check_exact=True)
            self.assertEqual(events, snapshot, msg=f"{context}: events changed")

            planted = Counter()
            for g in game_ids:
                planted.update({(issue, g, c, p): n for (issue, c, p), n in truths[g]["issues"].items()})
            planted_labels.update(issue for issue, *_ in planted.elements())
            self.assertTrue(set(report["issue"]) <= set(RECONCILIATION_ISSUES), msg=context)
            reported = Counter(
                (r.issue, int(r.gameId), r.chanceId, None if pd.isna(r.playerId) else int(r.playerId))
                for r in report.itertuples(index=False)
            )
            self.assertEqual(reported - planted, Counter(), msg=f"{context}: reported but not planted")
            self.assertEqual(planted - reported, Counter(), msg=f"{context}: planted but not reported")

            rosters = {(g, c): {p for c2, p in truths[g]["offense"] if c2 == c}
                       for g in game_ids for c in truths[g]["chances"]}
            for r in report.itertuples(index=False):
                where = f"{context}, {r.issue} {(r.gameId, r.chanceId, r.playerId)}"
                self.assertEqual(r.n_chance_players, len(rosters[(r.gameId, r.chanceId)]), msg=where)
                if pd.isna(r.playerId):
                    self.assertTrue(pd.isna(r.in_chance_players) and pd.isna(r.in_off_player_ids), msg=where)
                    continue
                in_roster = int(r.playerId) in rosters[(r.gameId, r.chanceId)]
                flags = {"missing_from_offPlayerIds": (True, False),
                         "missing_from_chance_players": (False, True),
                         "duplicate_in_offPlayerIds": (in_roster, True)}[r.issue]
                self.assertEqual((bool(r.in_chance_players), bool(r.in_off_player_ids)), flags, msg=where)

            n_chances = sum(len(truths[g]["chances"]) for g in game_ids)
            with_issues = {(g, c) for _, g, c, _ in planted}
            self.assertEqual(summary["chances_checked"], n_chances, msg=context)
            self.assertEqual(summary["chances_with_issues"], len(with_issues), msg=context)
            by_label = Counter(issue for issue, *_ in planted.elements())
            for issue in RECONCILIATION_ISSUES:
                self.assertEqual(summary[issue], by_label.get(issue, 0), msg=f"{context}: {issue}")
            self.assertEqual(_p4_fingerprint(panel), before_bytes, msg=f"{context}: panel changed")

        # The generator reached every case the property is about.
        self.assertGreaterEqual(games_seen, 100)
        self.assertGreater(zero_touch_rows, 100)
        self.assertGreater(touched_rows, 100)
        self.assertGreater(defense_records, 100)
        for issue in RECONCILIATION_ISSUES:
            self.assertGreaterEqual(planted_labels[issue], 10, msg=f"{issue} planted too rarely")

    def test_agreeing_rosters_report_nothing(self):
        """With every ``offPlayerIds`` listing its roster exactly once, the report is empty."""
        from scenarios.opportunity import build_opportunity_panel, reconcile_offplayers

        rng = np.random.default_rng(4604)
        checked = 0
        for iteration in range(100):
            events, truth = _p4_game(rng, 7)
            rosters = {}
            for chance_id, player in truth["offense"]:
                rosters.setdefault(chance_id, []).append(player)
            # Keep the chances with a roster; list each roster exactly once in a random order.
            events["chances"] = [c for c in events["chances"] if c["id"] in rosters]
            if not events["chances"]:
                continue
            for chance in events["chances"]:
                players = rosters[chance["id"]]
                chance["offPlayerIds"] = [_p4_id(rng, players[i]) for i in rng.permutation(len(players))]
            panel = build_opportunity_panel({7: events})
            report = reconcile_offplayers(panel, {7: events})
            self.assertEqual(len(report), 0, msg=f"iteration {iteration}:\n{report}")
            checked += 1
        self.assertGreater(checked, 50)


_P5_START_TYPES = ("DEFOB", "FTM", "DREB", "STEAL", "OREB", "SIDEOB")
_P5_OFFENSE_POOL = tuple(range(1, 11))
_P5_DEFENSE = (51, 52, 53, 54, 55)


def _p5_game(rng, game_id):
    """One synthetic game's dynamic events and the generator's record of its possessions.

    Possessions follow one another in time and have 1 to 5 chances (now and then none);
    the first chance usually starts on the possession start, otherwise later. Before every
    chance a lineup of 5 from a pool of 10 changes 0 to 2 players, so players come and go
    between chances and between possessions. Now and then a chance has a 4-man roster or
    no offensive roster at all. Each on-court player has 0 to 4 touches; defenders and
    bench players touch the ball too, and those touches match no row. Every table is
    shuffled, so record order says nothing about time.

    Returns ``(events, truth)``: ``events`` is the game's dynamic events, ``truth`` a list
    of possessions ``{"id", "start", "chances"}`` whose chances are
    ``{"id", "start", "period", "clock", "startType", "transition", "roster", "touches"}``
    with ``roster`` = {player: minutesPlayedBefore or None} and ``touches`` = {player: n}.
    """
    possessions, chances, chance_players, touches, truth = [], [], [], [], []
    lineup = [int(p) for p in rng.choice(_P5_OFFENSE_POOL, size=5, replace=False)]
    frame = int(rng.integers(0, 500))
    for n in range(int(rng.integers(1, 8))):
        possession_id = f"poss-{game_id}-{n}"
        start = frame
        possessions.append({"id": possession_id, "startFrame": start})
        record = {"id": possession_id, "start": start, "chances": []}
        truth.append(record)
        n_chances = 0 if rng.random() < 0.05 else int(rng.integers(1, 6))
        chance_start = start if rng.random() < 0.7 else start + int(rng.integers(1, 200))
        period = min(1 + n // 2, 5)
        frame = start + int(rng.integers(1, 100))
        for c in range(n_chances):
            for _ in range(int(rng.choice([0, 0, 1, 2]))):
                bench = [p for p in _P5_OFFENSE_POOL if p not in lineup]
                lineup[int(rng.integers(len(lineup)))] = int(rng.choice(bench))
            roster_players = list(lineup)
            draw = rng.random()
            if draw < 0.04:
                roster_players = []
            elif draw < 0.12:
                roster_players.pop(int(rng.integers(len(roster_players))))
            roster = {
                p: (None if rng.random() < 0.1 else round(float(rng.uniform(0.0, 40.0)), 2))
                for p in roster_players
            }
            end = chance_start + int(rng.integers(25, 600))
            chance = {
                "id": f"chance-{game_id}-{n}-{c}", "start": chance_start, "period": period,
                "clock": float(rng.uniform(0.0, 600.0)),
                "startType": str(rng.choice(_P5_START_TYPES)), "transition": bool(rng.random() < 0.3),
                "roster": roster, "touches": {},
            }
            record["chances"].append(chance)
            chances.append({
                "id": chance["id"], "possessionId": possession_id, "period": period,
                "startFrame": chance_start, "endFrame": end, "frontcourtFrame": chance_start,
                "startGameClock": chance["clock"], "startType": chance["startType"],
                "transition": chance["transition"], "qualityIndex": int(rng.integers(0, 6)),
                "offTeamId": 100, "defTeamId": 200,
                "offPlayerIds": list(roster), "defPlayerIds": list(_P5_DEFENSE),
            })
            chance_players.extend(
                {"chanceId": chance["id"], "playerId": p, "offense": True, "minutesPlayedBefore": m}
                for p, m in roster.items()
            )
            chance_players.extend(
                {"chanceId": chance["id"], "playerId": p, "offense": False, "minutesPlayedBefore": 5.0}
                for p in _P5_DEFENSE
            )
            touchers = [(p, int(rng.integers(0, 5))) for p in roster]
            if rng.random() < 0.3:
                touchers.append((int(rng.choice(_P5_DEFENSE)), 1))
            bench = [p for p in _P5_OFFENSE_POOL if p not in roster]
            if rng.random() < 0.2:
                touchers.append((int(rng.choice(bench)), 1))
            for player, count in touchers:
                if player in roster:
                    chance["touches"][player] = count
                for _ in range(count):
                    touches.append({
                        "id": f"touch-{game_id}-{len(touches)}", "chanceId": chance["id"],
                        "playerId": player, "offTeamId": 100,
                        "startFrame": chance_start + int(rng.integers(-30, end - chance_start + 1)),
                    })
            chance_start = end + int(rng.integers(1, 100))
            frame = chance_start
    events = {
        "possessions": [possessions[i] for i in rng.permutation(len(possessions))],
        "chances": [chances[i] for i in rng.permutation(len(chances))],
        "chance_players": [chance_players[i] for i in rng.permutation(len(chance_players))],
        "touches": [touches[i] for i in rng.permutation(len(touches))],
        "passes": [],
    }
    return events, truth


def _p5_expected(truth):
    """Expected player-possession rows from the generator's record, keyed (game, possession, player).

    Each value holds the possession start, its number of chances, the player's touches summed
    over the possession's chances, the number of those chances the player was on, and the
    player's earliest chance with the player's minutesPlayedBefore there.
    """
    expected = {}
    for game_id, possessions in truth.items():
        for possession in possessions:
            for chance in possession["chances"]:
                for player, minutes in chance["roster"].items():
                    key = (game_id, possession["id"], player)
                    row = expected.setdefault(key, {
                        "start": possession["start"], "n_possession_chances": len(possession["chances"]),
                        "touch_count": 0, "n_chances": 0, "first": None, "minutes": None,
                    })
                    row["touch_count"] += chance["touches"].get(player, 0)
                    row["n_chances"] += 1
                    if row["first"] is None or chance["start"] < row["first"]["start"]:
                        row["first"], row["minutes"] = chance, minutes
    return expected


def _p5_describe(truth, game_id, possession_id, player):
    """One possession's chances as seen from one player, for failure messages."""
    possession = next(p for p in truth[game_id] if p["id"] == possession_id)
    parts = [
        f"{c['id']}@{c['start']} on={player in c['roster']} touches={c['touches'].get(player, 0)}"
        for c in possession["chances"]
    ]
    return f"possession {possession_id} start {possession['start']}: " + "; ".join(parts)


class TestPossessionAggregationProperty(unittest.TestCase):
    """Property 5 (possession aggregation): every (possession, player) row's
    touch_count equals the sum of that player's touch counts over the chances of
    the possession.

    """

    def test_possession_rows_sum_their_chances(self):
        """Over 100+ random games: the rows are exactly the (possession, on-court player)
        pairs, one each; touch_count and touches_per_100_poss equal the sum over the
        possession's chances, from the generator and from the opportunity panel; n_chances,
        n_possession_chances, reference_frame and the first-chance controls are right; and
        the panel total equals the opportunity total."""
        import math

        from permutation.tracking import quarter_third
        from scenarios.opportunity import (
            PLAYER_POSSESSION_COLUMNS,
            build_opportunity_panel,
            build_player_possession_panel,
        )

        rng = np.random.default_rng(46_05)
        games = multi_chance = partial = late_first = reordered = 0
        for iteration in range(60):
            events, truth = {}, {}
            for g in range(int(rng.integers(1, 4))):
                game_id = 100 * iteration + g + 1
                events[game_id], truth[game_id] = _p5_game(rng, game_id)
            games += len(events)
            opportunity = build_opportunity_panel(events)
            panel = build_player_possession_panel(opportunity, events)
            expected = _p5_expected(truth)

            self.assertEqual(list(panel.columns), list(PLAYER_POSSESSION_COLUMNS))
            keys = list(zip(panel["gameId"].astype(int), panel["possessionId"].astype(str),
                            panel["playerId"].astype(int)))
            self.assertEqual(len(keys), len(set(keys)), msg=f"iteration {iteration}: repeated rows")
            self.assertEqual(set(keys), set(expected), msg=f"iteration {iteration}: row set")

            # Independent sum over the opportunity panel's chances.
            by_key = opportunity.groupby(["gameId", "possessionId", "playerId"], sort=False)
            opportunity_sums = {
                (int(g), str(p), int(q)): int(v) for (g, p, q), v in by_key["touch_count"].sum().items()
            }
            first_in_order = {
                (int(g), str(p), int(q)): c for (g, p, q), c in by_key["chanceId"].first().items()
            }
            self.assertEqual(int(panel["touch_count"].sum()), int(opportunity["touch_count"].sum()))
            self.assertEqual(int(panel["touch_count"].sum()),
                             sum(row["touch_count"] for row in expected.values()))

            failures = []
            for key, row in zip(keys, panel.to_dict("records")):
                want = expected[key]
                first = want["first"]
                checks = {
                    "touch_count": (row["touch_count"], want["touch_count"]),
                    "touches_per_100_poss": (row["touches_per_100_poss"], want["touch_count"]),
                    "opportunity sum": (row["touch_count"], opportunity_sums[key]),
                    "n_chances": (row["n_chances"], want["n_chances"]),
                    "n_possession_chances": (row["n_possession_chances"], want["n_possession_chances"]),
                    "reference_frame": (row["reference_frame"], want["start"]),
                    "first_chanceId": (row["first_chanceId"], first["id"]),
                    "first_chance_startFrame": (row["first_chance_startFrame"], first["start"]),
                    "period": (row["period"], first["period"]),
                    "chance_startType": (row["chance_startType"], first["startType"]),
                    "transition": (bool(row["transition"]), first["transition"]),
                    "quarter_third": (row["quarter_third"], quarter_third(first["period"], first["clock"])),
                    "canonical_player_id": (row["canonical_player_id"], key[2]),
                }
                minutes = row["minutesPlayedBefore"]
                if want["minutes"] is None:
                    checks["minutesPlayedBefore"] = (math.isnan(minutes), True)
                else:
                    checks["minutesPlayedBefore"] = (minutes, want["minutes"])
                for name, (actual, wanted) in checks.items():
                    if actual != wanted:
                        failures.append(
                            f"{key} {name}: got {actual!r}, expected {wanted!r} "
                            f"({_p5_describe(truth, *key)})"
                        )
                multi_chance += want["n_chances"] >= 2
                partial += want["n_chances"] < want["n_possession_chances"]
                late_first += first["start"] > want["start"]
                reordered += first_in_order[key] != first["id"]
            self.assertFalse(failures, msg=f"iteration {iteration}:\n" + "\n".join(failures[:5]))

        # The generator reached the cases the property is about.
        self.assertGreaterEqual(games, 100)
        for name, count in (("rows over two or more chances", multi_chance),
                            ("rows missing one of the possession's chances", partial),
                            ("rows whose first chance starts after the possession", late_first),
                            ("rows whose first chance is not first in panel order", reordered)):
            self.assertGreater(count, 50, msg=name)

    def test_two_chance_possession_gives_one_row_per_player(self):
        """A possession with two chances and the same five players gives five rows, each
        summing both chances' touches, with the controls of the earlier chance even though
        its records come second."""
        from scenarios.opportunity import build_opportunity_panel, build_player_possession_panel

        players = (1, 2, 3, 4, 5)
        chance_specs = (  # id, possession, start, end, startType, transition, minutes, touches
            ("c2", "P1", 350, 600, "OREB", True, 11.5, {1: 1, 2: 3}),
            ("c1", "P1", 100, 300, "DREB", False, 10.0, {1: 2}),
            ("c3", "P2", 700, 900, "DEFOB", False, 12.0, {4: 1}),
        )
        chances, chance_players, touches = [], [], []
        for chance_id, possession, start, end, start_type, transition, minutes, counts in chance_specs:
            chances.append({
                "id": chance_id, "possessionId": possession, "period": 2, "startFrame": start,
                "endFrame": end, "startGameClock": 300.0, "startType": start_type,
                "transition": transition, "qualityIndex": 4, "offPlayerIds": list(players),
            })
            chance_players.extend(
                {"chanceId": chance_id, "playerId": p, "offense": True, "minutesPlayedBefore": minutes}
                for p in players
            )
            for player, count in counts.items():
                touches.extend(
                    {"id": f"t-{chance_id}-{player}-{i}", "chanceId": chance_id, "playerId": player,
                     "startFrame": start + 10 * i}
                    for i in range(count)
                )
        events = {7: {
            "chances": chances, "chance_players": chance_players, "touches": touches, "passes": [],
            "possessions": [{"id": "P1", "startFrame": 100}, {"id": "P2", "startFrame": 700}],
        }}
        panel = build_player_possession_panel(build_opportunity_panel(events), events)

        self.assertEqual(len(panel), 10)
        p1 = panel[panel["possessionId"] == "P1"].set_index("playerId")
        self.assertEqual(sorted(p1.index), list(players))
        self.assertEqual(p1["touch_count"].to_dict(), {1: 3, 2: 3, 3: 0, 4: 0, 5: 0})
        self.assertEqual(p1["touches_per_100_poss"].to_dict(), {1: 3, 2: 3, 3: 0, 4: 0, 5: 0})
        self.assertTrue((p1["n_chances"] == 2).all())
        self.assertTrue((p1["n_possession_chances"] == 2).all())
        self.assertTrue((p1["reference_frame"] == 100).all())
        self.assertTrue((p1["first_chanceId"] == "c1").all())
        self.assertTrue((p1["minutesPlayedBefore"] == 10.0).all())
        self.assertTrue((p1["chance_startType"] == "DREB").all())
        self.assertFalse(p1["transition"].astype(bool).any())
        p2 = panel[panel["possessionId"] == "P2"].set_index("playerId")
        self.assertEqual(p2["touch_count"].to_dict(), {1: 0, 2: 0, 3: 0, 4: 1, 5: 0})
        self.assertTrue((p2["n_chances"] == 1).all())




_U3_GAME = 7
_U3_DEFENSE = (31, 32, 33, 34, 35)
# (chance id, start, end, offensive roster); both chances belong to possession "poss-1".
_U3_CHANCES = (
    ("c1", 1000, 1200, (21, 22, 23, 24, 25)),
    ("c2", 1250, 1500, (21, 22, 23, 24, 26)),
)
# Possession "poss-1" starts before its first chance, so its start is told apart from c1's.
_U3_POSSESSION_START = 990


def _u3_events():
    """``{7: dynamic events}``: one possession with chances c1 and c2.

    Chance c1 has offensive players 21-25. Player 21 touches twice (frames
    1010 and 1100) and player 22 once (1050); 23, 24 and 25 never touch.
    Completed passes 22 -> 21 and 21 -> 22 count once each. A self-pass by
    23, an incomplete pass toward 24 intercepted by 31 (``toReceiverId``),
    and a completed pass to defender 31 count for no offensive row. Defender
    31 also has a touch in c1. In chance c2 (players 21-24 and 26) players 21
    and 26 touch once each. Each chance's ``offPlayerIds`` lists its roster."""
    chances, chance_players = [], []
    for chance_id, start, end, offense in _U3_CHANCES:
        chances.append({
            "id": chance_id, "possessionId": "poss-1", "period": 1,
            "startFrame": start, "endFrame": end, "frontcourtFrame": start + 50,
            "startGameClock": 500.0, "startType": "DEFOB", "transition": False,
            "qualityIndex": 4, "usable": True,
            "offPlayerIds": list(offense), "defPlayerIds": list(_U3_DEFENSE),
        })
        for is_offense, players in ((True, offense), (False, _U3_DEFENSE)):
            chance_players.extend(
                {"chanceId": chance_id, "playerId": p, "offense": is_offense,
                 "minutesPlayedBefore": 3.5}
                for p in players
            )
    touches = [
        {"id": "t1", "chanceId": "c1", "playerId": 21, "startFrame": 1100},
        {"id": "t2", "chanceId": "c1", "playerId": 22, "startFrame": 1050},
        {"id": "t3", "chanceId": "c1", "playerId": 21, "startFrame": 1010},
        {"id": "t4", "chanceId": "c1", "playerId": 31, "startFrame": 1120},
        {"id": "t5", "chanceId": "c2", "playerId": 21, "startFrame": 1300},
        {"id": "t6", "chanceId": "c2", "playerId": 26, "startFrame": 1400},
    ]
    passes = [
        {"id": "p1", "chanceId": "c1", "passerId": 22, "receiverId": 21, "complete": True},
        {"id": "p2", "chanceId": "c1", "passerId": 21, "receiverId": 22, "complete": True},
        {"id": "p3", "chanceId": "c1", "passerId": 23, "receiverId": 23, "complete": True},
        {"id": "p4", "chanceId": "c1", "passerId": 21, "receiverId": None, "toReceiverId": 31,
         "complete": False},
        {"id": "p5", "chanceId": "c1", "passerId": 22, "receiverId": 31, "complete": True},
    ]
    possessions = [{"id": "poss-1", "startFrame": _U3_POSSESSION_START, "endFrame": 1500}]
    return {_U3_GAME: {"chances": chances, "chance_players": chance_players, "touches": touches,
                       "passes": passes, "possessions": possessions}}


def _u3_planted_events():
    """``_u3_events`` with planted ``offPlayerIds`` mismatches and a roster-less chance.

    c1 drops player 25; c2 adds player 27, who has no ``chance_players``
    record, and lists player 21 twice; new chance c3 (possession "poss-2")
    has no ``chance_players`` records and an empty ``offPlayerIds``."""
    import copy

    events = copy.deepcopy(_u3_events())
    game = events[_U3_GAME]
    chances = {chance["id"]: chance for chance in game["chances"]}
    chances["c1"]["offPlayerIds"] = [21, 22, 23, 24]
    chances["c2"]["offPlayerIds"] = [21, 22, 23, 24, 26, 27, 21]
    game["chances"].append({
        "id": "c3", "possessionId": "poss-2", "period": 1, "startFrame": 1600, "endFrame": 1700,
        "startGameClock": 480.0, "qualityIndex": 4, "offPlayerIds": [], "defPlayerIds": [],
    })
    game["possessions"].append({"id": "poss-2", "startFrame": 1600, "endFrame": 1700})
    return events


class TestOpportunityPanelUnit(unittest.TestCase):
    """worked examples for ``scenarios.opportunity``.

    A chance with five offensive players, two of whom touch the ball, gives
    five rows, three with no touch; a possession with two chances gives one
    player-possession row per player with the touches summed; planted
    ``offPlayerIds`` mismatches are reported and the panel is left unchanged.

    """

    def _panel(self):
        from scenarios.opportunity import build_opportunity_panel

        return build_opportunity_panel(_u3_events())

    def test_five_offensive_players_two_touching_give_five_rows(self):
        from scenarios.opportunity import OPPORTUNITY_COLUMNS

        panel = self._panel()
        self.assertEqual(list(panel.columns), list(OPPORTUNITY_COLUMNS))
        c1 = panel[panel["chanceId"] == "c1"].reset_index(drop=True)
        # One row per offensive record, in chance_players order; defenders give no rows.
        self.assertEqual(c1["playerId"].tolist(), [21, 22, 23, 24, 25])
        self.assertFalse(panel["playerId"].isin(_U3_DEFENSE).any())
        self.assertEqual(len(panel), 10)
        # (touch_count, any_touch, first_touch_frame, passes_received) per player.
        expected = {
            21: (2, 1, 1010.0, 1),
            22: (1, 1, 1050.0, 1),
            23: (0, 0, np.nan, 0),  # its self-pass is not counted
            24: (0, 0, np.nan, 0),  # the intercepted pass toward it is not counted
            25: (0, 0, np.nan, 0),
        }
        for row in c1.itertuples(index=False):
            touches, any_touch, first, received = expected[row.playerId]
            with self.subTest(player=row.playerId):
                self.assertEqual(row.touch_count, touches)
                self.assertEqual(row.any_touch, any_touch)
                self.assertEqual(row.passes_received, received)
                if np.isnan(first):
                    self.assertTrue(np.isnan(row.first_touch_frame))
                else:
                    self.assertEqual(row.first_touch_frame, first)
        self.assertEqual(int((c1["touch_count"] == 0).sum()), 3)
        # Chance columns are shared by every row of the chance.
        self.assertTrue((c1["reference_frame"] == 1000).all())
        self.assertTrue((c1["chance_endFrame"] == 1200).all())
        self.assertTrue((c1["possessionId"] == "poss-1").all())
        self.assertTrue(c1["usable"].all())
        # Without a canonicalization the canonical id is the raw id.
        self.assertEqual(c1["canonical_player_id"].tolist(), c1["playerId"].tolist())

        c2 = panel[panel["chanceId"] == "c2"].set_index("playerId")
        self.assertEqual(c2.index.tolist(), [21, 22, 23, 24, 26])
        self.assertEqual(c2["touch_count"].to_dict(), {21: 1, 22: 0, 23: 0, 24: 0, 26: 1})
        self.assertEqual(int(c2["passes_received"].sum()), 0)

    def test_possession_with_two_chances_gives_one_row_per_player(self):
        from scenarios.opportunity import PLAYER_POSSESSION_COLUMNS, build_player_possession_panel

        possession = build_player_possession_panel(self._panel(), _u3_events())
        self.assertEqual(list(possession.columns), list(PLAYER_POSSESSION_COLUMNS))
        self.assertEqual(possession["playerId"].tolist(), [21, 22, 23, 24, 25, 26])
        self.assertTrue((possession["possessionId"] == "poss-1").all())
        rows = possession.set_index("playerId")
        # Player 21: 2 touches in c1 + 1 in c2.
        self.assertEqual(rows["touch_count"].to_dict(), {21: 3, 22: 1, 23: 0, 24: 0, 25: 0, 26: 1})
        self.assertEqual(rows["touches_per_100_poss"].to_dict(), rows["touch_count"].to_dict())
        self.assertEqual(rows["n_chances"].to_dict(), {21: 2, 22: 2, 23: 2, 24: 2, 25: 1, 26: 1})
        self.assertTrue((rows["n_possession_chances"] == 2).all())
        # reference_frame is the possession start, not the first chance's start.
        self.assertTrue((rows["reference_frame"] == _U3_POSSESSION_START).all())
        self.assertEqual(rows["first_chanceId"].to_dict(),
                         {21: "c1", 22: "c1", 23: "c1", 24: "c1", 25: "c1", 26: "c2"})
        self.assertEqual(rows["first_chance_startFrame"].to_dict(),
                         {21: 1000, 22: 1000, 23: 1000, 24: 1000, 25: 1000, 26: 1250})

    def test_consistent_offplayerids_report_nothing(self):
        from scenarios.opportunity import RECONCILIATION_COLUMNS, reconcile_offplayers, reconciliation_summary

        panel, events = self._panel(), _u3_events()
        report = reconcile_offplayers(panel, events)
        self.assertEqual(list(report.columns), list(RECONCILIATION_COLUMNS))
        self.assertTrue(report.empty)
        summary = reconciliation_summary(panel, events)
        self.assertEqual(summary["chances_checked"], 2)
        self.assertEqual(summary["chances_with_issues"], 0)
        self.assertEqual(sum(summary.values()), 2)

    def test_planted_offplayerids_mismatches_are_flagged(self):
        import copy

        from scenarios.opportunity import build_opportunity_panel, reconcile_offplayers

        panel = self._panel()
        events = _u3_planted_events()
        # The roster comes from chance_players only, so the planted lists change no row.
        pd.testing.assert_frame_equal(build_opportunity_panel(events), panel)
        panel_before = panel.copy()
        events_before = copy.deepcopy(events)

        report = reconcile_offplayers(panel, events)

        # (issue, chanceId, playerId, in_chance_players, in_off_player_ids,
        #  n_chance_players, n_off_player_ids); None marks a missing value.
        expected = [
            ("missing_from_offPlayerIds", "c1", 25, True, False, 5, 4),
            ("duplicate_in_offPlayerIds", "c2", 21, True, True, 5, 7),
            ("missing_from_chance_players", "c2", 27, False, True, 5, 7),
            ("chance_without_roster", "c3", None, None, None, 0, 0),
            ("empty_offPlayerIds", "c3", None, None, None, 0, 0),
        ]
        self.assertEqual(len(report), len(expected))

        def value(x):
            return None if pd.isna(x) else x

        actual = [
            (r["issue"], r["chanceId"], value(r["playerId"]), value(r["in_chance_players"]),
             value(r["in_off_player_ids"]), r["n_chance_players"], value(r["n_off_player_ids"]))
            for r in report.to_dict("records")
        ]
        self.assertEqual(actual, expected)
        self.assertTrue((report["gameId"] == _U3_GAME).all())
        self.assertEqual(report["possessionId"].tolist(), ["poss-1", "poss-1", "poss-1", "poss-2", "poss-2"])
        # Rostered players keep their panel canonical id; 27 has no panel row anywhere.
        canonical = [value(x) for x in report["canonical_player_id"]]
        self.assertEqual(canonical, [25, 21, None, None, None])

        # Reported, never resolved: neither input changed.
        pd.testing.assert_frame_equal(panel, panel_before)
        self.assertEqual(events, events_before)

    def test_missing_offplayerids_field_is_flagged(self):
        from scenarios.opportunity import reconcile_offplayers

        events = _u3_events()
        del events[_U3_GAME]["chances"][1]["offPlayerIds"]
        report = reconcile_offplayers(self._panel(), events)
        # The chance row first, then every rostered player that the absent list cannot hold.
        self.assertEqual(report["issue"].tolist(),
                         ["missing_offPlayerIds"] + ["missing_from_offPlayerIds"] * 5)
        self.assertEqual(report["playerId"].iloc[1:].tolist(), [21, 22, 23, 24, 26])
        self.assertTrue(report["n_off_player_ids"].isna().all())

    def test_reconciliation_summary_counts(self):
        from scenarios.opportunity import RECONCILIATION_ISSUES, RECONCILIATION_TOTALS, reconciliation_summary

        summary = reconciliation_summary(self._panel(), _u3_planted_events())
        self.assertEqual(list(summary), [*RECONCILIATION_TOTALS, *RECONCILIATION_ISSUES])
        self.assertEqual(summary, {
            "chances_checked": 3, "chances_with_issues": 3,
            "missing_from_offPlayerIds": 1, "missing_from_chance_players": 1,
            "duplicate_in_offPlayerIds": 1, "chance_without_roster": 1,
            "empty_offPlayerIds": 1, "missing_offPlayerIds": 0,
        })

    def test_write_reconciliation_to_temp_file(self):
        from scenarios.opportunity import (
            RECONCILIATION_CSV_COLUMNS,
            RECONCILIATION_ISSUES,
            RECONCILIATION_TOTALS,
            write_opportunity_reconciliation,
        )

        panel, events = self._panel(), _u3_planted_events()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nested", "opportunity_reconciliation.csv")
            table = write_opportunity_reconciliation(path, panel, events)
            self.assertTrue(os.path.exists(path))
            written = pd.read_csv(path)
        self.assertEqual(list(written.columns), list(RECONCILIATION_CSV_COLUMNS))
        self.assertEqual(len(written), len(table))

        names = [*RECONCILIATION_TOTALS, *RECONCILIATION_ISSUES]
        summary = written.iloc[:len(names)]
        detail = written.iloc[len(names):]
        self.assertTrue((summary["row_type"] == "summary").all())
        self.assertEqual(summary["issue"].tolist(), names)
        self.assertEqual(summary["count"].astype(int).tolist(), [3, 3, 1, 1, 1, 1, 1, 0])
        self.assertTrue(summary["chanceId"].isna().all())

        self.assertTrue((detail["row_type"] == "detail").all())
        self.assertTrue(detail["count"].isna().all())
        self.assertEqual(detail["issue"].tolist(), [
            "missing_from_offPlayerIds", "duplicate_in_offPlayerIds", "missing_from_chance_players",
            "chance_without_roster", "empty_offPlayerIds",
        ])
        self.assertEqual(detail["chanceId"].tolist(), ["c1", "c2", "c2", "c3", "c3"])
        self.assertEqual(detail["playerId"].iloc[:3].astype(int).tolist(), [25, 21, 27])
        self.assertTrue(detail["playerId"].iloc[3:].isna().all())

    def test_writer_needs_opportunity_and_events_together(self):
        from scenarios.opportunity import write_opportunity_reconciliation

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reconciliation.csv")
            with self.assertRaises(ValueError):
                write_opportunity_reconciliation(path, self._panel(), None)
            self.assertFalse(os.path.exists(path))

    @requires_hotness
    def test_real_reconciliation_of_the_ten_games(self):
        """output/scenarios/opportunity_reconciliation.csv, when present: 2,055 chances checked
        and no player-level disagreement. Read only."""
        from scenarios.opportunity import OPPORTUNITY_RECONCILIATION_CSV, PLAYER_ISSUES

        if not os.path.exists(OPPORTUNITY_RECONCILIATION_CSV):
            self.skipTest("output/scenarios/opportunity_reconciliation.csv not written")
        table = pd.read_csv(OPPORTUNITY_RECONCILIATION_CSV)
        counts = table[table["row_type"] == "summary"].set_index("issue")["count"].astype(int)
        self.assertEqual(counts["chances_checked"], 2055)
        for issue in PLAYER_ISSUES:
            self.assertEqual(counts[issue], 0, msg=issue)
        detail = table[table["row_type"] == "detail"]
        self.assertFalse(detail["issue"].isin(PLAYER_ISSUES).any())


# Kinds of complexShotType value in the self_created truth table.
_U6_LISTED_TYPES = ("dribblePullUp", "stepback", "shakeAndRaise", "offMove")
_U6_UNLISTED_TYPES = ("catchAndShoot", "jumpShot", "layup")
_U6_MISSING_TYPES = (None, np.nan, "  ")
_U6_TYPE_KINDS = {"listed": _U6_LISTED_TYPES, "unlisted": _U6_UNLISTED_TYPES, "missing": _U6_MISSING_TYPES}


def _u6_synthetic_panels(n_rows=3):
    """Every panel with exactly the columns ``required_columns()`` lists, all filled."""
    from scenarios.registry_check import required_columns
    from scenarios.spec import PANELS

    columns = {panel: [] for panel in PANELS}
    for panel, _, _, column in required_columns():
        if column not in columns[panel]:
            columns[panel].append(column)
    return {
        panel: pd.DataFrame({c: np.arange(n_rows, dtype=float) + 1.0 for c in names})
        for panel, names in columns.items()
    }


def _u6_failed(report):
    """``(panel, measure, role, column)`` of the report rows that are not ok."""
    failed = report[~report["ok"]]
    return list(zip(failed["panel"], failed["measure"], failed["role"], failed["column"]))


class TestShotRegistryUnit(unittest.TestCase):
    """``self_created`` truth table, the ``early_clock``
    boundary, and the registry-completeness check on synthetic
    and written panels."""

    # (catchAndShoot, complexShotType kind, touch_has_iso) -> expected self_created,
    # with None for missing. The rule in three-valued logic: not catch-and-shoot
    # AND (listed type OR iso touch).
    TRUTH_TABLE = (
        (True, "listed", True, 0.0),
        (True, "listed", False, 0.0),
        (True, "listed", None, 0.0),
        (True, "unlisted", True, 0.0),
        (True, "unlisted", False, 0.0),
        (True, "unlisted", None, 0.0),
        (True, "missing", True, 0.0),
        (True, "missing", False, 0.0),
        (True, "missing", None, 0.0),
        (False, "listed", True, 1.0),
        (False, "listed", False, 1.0),
        (False, "listed", None, 1.0),
        (False, "unlisted", True, 1.0),
        (False, "unlisted", False, 0.0),
        (False, "unlisted", None, None),
        (False, "missing", True, 1.0),
        (False, "missing", False, None),
        (False, "missing", None, None),
        (None, "listed", True, None),
        (None, "listed", False, None),
        (None, "listed", None, None),
        (None, "unlisted", True, None),
        (None, "unlisted", False, 0.0),
        (None, "unlisted", None, None),
        (None, "missing", True, None),
        (None, "missing", False, None),
        (None, "missing", None, None),
    )

    def _assert_flags(self, actual, expected, labels):
        for value, want, label in zip(actual, expected, labels):
            if want is None:
                self.assertTrue(np.isnan(value), msg=f"{label}: expected missing, got {value}")
            else:
                self.assertEqual(value, want, msg=label)

    def test_self_created_truth_table(self):
        """Every row of TRUTH_TABLE, for every type of its kind, with the flags given as
        bools/None and as 0/1 floats/NaN. Catch-and-shoot is never self-created."""
        from scenarios.shots import SELF_CREATED_TYPES, self_created_flag

        self.assertEqual(SELF_CREATED_TYPES, frozenset(_U6_LISTED_TYPES))
        self.assertEqual(len(self.TRUTH_TABLE), 27)
        catches, types, isos, expected, labels = [], [], [], [], []
        for catch, kind, iso, want in self.TRUTH_TABLE:
            for shot_type in _U6_TYPE_KINDS[kind]:
                catches.append(catch)
                types.append(shot_type)
                isos.append(iso)
                expected.append(want)
                labels.append(f"catch={catch} type={shot_type!r} iso={iso}")

        def as_float(flags):
            return [np.nan if f is None else float(f) for f in flags]

        for catch_in, iso_in in ((catches, isos), (as_float(catches), as_float(isos))):
            out = self_created_flag(catch_in, types, iso_in)
            self.assertEqual(out.shape, (len(expected),))
            self._assert_flags(out, expected, labels)
            catch_rows = np.array([c is True for c in catches])
            self.assertTrue(np.all(out[catch_rows] == 0.0))

    def test_early_clock_boundary(self):
        """14 s exactly is early; 13.99 is not; missing stays missing."""
        from scenarios.shots import EARLY_CLOCK_SECONDS, early_clock_flag

        self.assertEqual(EARLY_CLOCK_SECONDS, 14)
        clocks = [13.99, 14.0, 14.01, 24.0, 0.0, None, np.nan]
        expected = [0.0, 1.0, 1.0, 1.0, 0.0, None, None]
        self._assert_flags(early_clock_flag(clocks), expected, [f"shotClock={c}" for c in clocks])
        self._assert_flags(early_clock_flag(pd.Series([14, 13])), [1.0, 0.0], ["int 14", "int 13"])

    def test_touches_with_iso_reads_isolations_and_iso_drives(self):
        from scenarios.shots import touches_with_iso

        game = {
            "isolations": [{"touchId": "t_iso"}, {"touchId": None}],
            "drives": [
                {"touchId": "t_drive_iso", "category": "iso"},
                {"touchId": "t_drive_pnr", "category": "pnr"},
                {"touchId": "t_drive_none"},
                {"touchId": None, "category": "iso"},
            ],
        }
        self.assertEqual(touches_with_iso(game), {"t_iso", "t_drive_iso"})
        self.assertEqual(touches_with_iso({"isolations": [], "drives": []}), set())

    def test_attach_shot_measures_joins_iso_touches_per_game(self):
        """Through attach_shot_measures on synthetic shots: the iso join is per game and
        on touchId, a shot without a touch has touch_has_iso 0, and self_created and
        early_clock follow their rules."""
        from scenarios.shots import REQUIRED_SHOT_COLUMNS, attach_shot_measures

        # (gameId, touchId, catchAndShoot, complexShotType, shotClock,
        #  expected touch_has_iso, self_created, early_clock)
        rows = (
            (1, "t_iso", False, "jumpShot", 13.99, 1.0, 1.0, 0.0),
            (1, "t_drive_iso", False, None, 14.0, 1.0, 1.0, 1.0),
            (1, "t_drive_pnr", False, "jumpShot", 14.01, 0.0, 0.0, 1.0),
            (1, "t_plain", False, "stepback", 24.0, 0.0, 1.0, 1.0),
            (1, None, False, "jumpShot", 0.0, 0.0, 0.0, 0.0),
            (2, "t_iso", False, "jumpShot", np.nan, 0.0, 0.0, None),
            (1, "t_iso", True, "stepback", 20.0, 1.0, 0.0, 1.0),
            (1, "t_plain", None, "jumpShot", 5.0, 0.0, 0.0, 0.0),
            (1, "t_plain", None, "offMove", 5.0, 0.0, None, 0.0),
        )
        n = len(rows)
        panel = pd.DataFrame({
            "shotId": [f"s{i}" for i in range(n)],
            "gameId": [r[0] for r in rows],
            "chanceId": ["c1"] * n,
            "touchId": pd.Series([r[1] for r in rows], dtype=object),
            "startFrame": np.arange(n) * 10 + 100,
            "shooterId": [7] * n,
            "canonical_player_id": [7] * n,
            "Y_raw": [1, 0] * (n // 2) + [1] * (n % 2),
            "p_primary": [0.5] * n,
            "catchAndShoot": pd.Series([r[2] for r in rows], dtype=object),
            "complexShotType": pd.Series([r[3] for r in rows], dtype=object),
            "three": [False] * n,
            "shotClock": [r[4] for r in rows],
            "releaseTime": [1.0] * n,
            "contested": [True] * n,
            "contestLevel": ["average"] * n,
            "player_prior_fg_pct": [0.45] * n,
            "shooter_minutesPlayedBefore": [10.0] * n,
            "distance": [15.0] * n,
            "period": [1] * n,
            "quarter_third": [1] * n,
        })
        self.assertEqual([c for c in REQUIRED_SHOT_COLUMNS if c not in panel.columns], [])
        game = {
            "chances": [{"id": "c1", "defPlayerIds": [21, 22]}],
            "isolations": [{"touchId": "t_iso"}],
            "drives": [
                {"touchId": "t_drive_iso", "category": "iso"},
                {"touchId": "t_drive_pnr", "category": "pnr"},
            ],
        }
        events = {1: game, 2: {"chances": game["chances"], "isolations": [], "drives": []}}
        out = attach_shot_measures(panel, events, frames_by_game={})

        labels = [f"shot {i} {r[:4]}" for i, r in enumerate(rows)]
        self.assertEqual(list(out.index), list(panel.index))
        self._assert_flags(out["touch_has_iso"].to_numpy(), [r[5] for r in rows], labels)
        self._assert_flags(out["self_created"].to_numpy(), [r[6] for r in rows], labels)
        self._assert_flags(out["early_clock"].to_numpy(), [r[7] for r in rows], labels)
        np.testing.assert_allclose(out["current_residual"], panel["Y_raw"] - 0.5)

    def test_required_columns_cover_every_registry_measure_on_its_panel(self):
        """The non-anomaly rows of required_columns() are exactly each measure's outcome,
        controls, factors and offset on its own panel; the anomaly rows cover every panel."""
        from scenarios.anomaly import ANOMALY_COLUMNS
        from scenarios.registry_check import CONFIRMED_COLUMNS, required_columns
        from scenarios.shots import SHOT_DEFENDER_DISTANCE_PRIMARY_CONTROLS
        from scenarios.spec import MEASURE_REGISTRY, PANELS

        wanted = required_columns()
        expected = []
        for m in MEASURE_REGISTRY.values():
            expected.append((m.panel, m.name, "outcome", m.name))
            expected += [(m.panel, m.name, "control", c) for c in m.controls]
            expected += [(m.panel, m.name, "factor", c) for c in m.factors]
            if m.offset:
                expected.append((m.panel, m.name, "offset", m.offset))
        self.assertEqual([w for w in wanted if w[2] != "anomaly"], expected)
        self.assertEqual(
            [w for w in wanted if w[2] == "anomaly"],
            [(p, "", "anomaly", c) for p in PANELS for c in ANOMALY_COLUMNS],
        )
        self.assertEqual(len(wanted), 162)

        def panel_measures(panel):
            return {name for p, name, role, _ in wanted if p == panel and role == "outcome"}

        self.assertEqual(panel_measures("opportunity"), {
            "any_touch", "touch_count", "passes_received", "denial_share", "passes_per_open_second",
        })
        self.assertEqual(panel_measures("player_possession"), {"touches_per_100_poss"})
        self.assertEqual(panel_measures("person_second"), {"first_touch_hazard"})
        self.assertIn("n_def_within_6ft_start", panel_measures("touch"))
        self.assertIn("current_residual", panel_measures("shot"))
        self.assertIn(("opportunity", "passes_per_open_second", "offset", "open_seconds"), wanted)
        self.assertEqual(set(CONFIRMED_COLUMNS),
                         {("shot", "current_residual"), ("touch", "n_def_within_6ft_start")})

        distance_controls = [c for p, name, role, c in wanted
                             if name == "shot_defender_distance" and role == "control"]
        self.assertEqual(tuple(distance_controls), SHOT_DEFENDER_DISTANCE_PRIMARY_CONTROLS)
        self.assertIn("distance", distance_controls)
        self.assertIn("shotClock", distance_controls)

    def test_check_passes_on_complete_synthetic_panels(self):
        from scenarios.registry_check import REPORT_COLUMNS, check_registry_completeness, required_columns

        report = check_registry_completeness(_u6_synthetic_panels())
        self.assertEqual(list(report.columns), list(REPORT_COLUMNS))
        self.assertEqual(list(zip(report["panel"], report["measure"], report["role"], report["column"])),
                         required_columns())
        self.assertTrue(report["ok"].all())
        self.assertTrue((report["n_rows"] == 3).all() and (report["n_nonnull"] == 3).all())

    def test_check_raises_for_each_absent_registry_column(self):
        """Dropping one checked column fails exactly its rows, and the message names it."""
        from scenarios.registry_check import RegistryCheckError, check_registry_completeness

        cases = (
            ("shot", "current_residual", [("shot", "current_residual", "outcome", "current_residual")]),
            ("touch", "n_def_within_6ft_start",
             [("touch", "n_def_within_6ft_start", "outcome", "n_def_within_6ft_start")]),
            ("opportunity", "denial_share", [("opportunity", "denial_share", "outcome", "denial_share")]),
            ("opportunity", "open_seconds",
             [("opportunity", "passes_per_open_second", "offset", "open_seconds")]),
            ("person_second", "time_bin", [("person_second", "first_touch_hazard", "factor", "time_bin")]),
        )
        for panel, column, failed in cases:
            with self.subTest(panel=panel, column=column):
                panels = _u6_synthetic_panels()
                panels[panel] = panels[panel].drop(columns=[column])
                with self.assertRaises(RegistryCheckError) as caught:
                    check_registry_completeness(panels)
                self.assertIsInstance(caught.exception, ValueError)
                self.assertEqual(_u6_failed(caught.exception.report), failed)
                self.assertIn(f"{panel}.{column} (", str(caught.exception))
                self.assertIn("absent", str(caught.exception))

    def test_check_raises_for_an_all_missing_column_and_a_missing_panel(self):
        from scenarios.registry_check import RegistryCheckError, check_registry_completeness

        panels = _u6_synthetic_panels()
        panels["shot"]["current_residual"] = np.nan
        with self.assertRaises(RegistryCheckError) as caught:
            check_registry_completeness(panels)
        report = caught.exception.report
        self.assertEqual(_u6_failed(report), [("shot", "current_residual", "outcome", "current_residual")])
        row = report[report["column"] == "current_residual"].iloc[0]
        self.assertTrue(row["present"])
        self.assertEqual(row["n_nonnull"], 0)
        self.assertIn("shot.current_residual (outcome of current_residual: no values)", str(caught.exception))

        panels = _u6_synthetic_panels()
        del panels["player_possession"]
        with self.assertRaises(RegistryCheckError) as caught:
            check_registry_completeness(panels)
        failed = _u6_failed(caught.exception.report)
        self.assertTrue(failed)
        self.assertEqual({f[0] for f in failed}, {"player_possession"})

    @requires_hotness
    @requires_tracking
    def test_written_panels_pass_the_registry_check(self):
        """output/scenarios/ panels, when written: 162 rows, all ok, with current_residual on
        the shot panel and n_def_within_6ft_start on the touch panel. Read only."""
        from scenarios.registry_check import PANEL_FILES, check_registry_completeness, load_written_panels
        from scenarios.coverage import OUTPUT_DIR

        absent = [f for f in PANEL_FILES.values() if not os.path.exists(os.path.join(OUTPUT_DIR, f))]
        if absent:
            self.skipTest(f"panels not written: {absent}")
        report = check_registry_completeness(load_written_panels())
        self.assertEqual(len(report), 162)
        self.assertTrue(report["ok"].all())
        for panel, column in (("shot", "current_residual"), ("touch", "n_def_within_6ft_start")):
            row = report[(report["panel"] == panel) & (report["column"] == column)
                         & (report["role"] == "outcome")]
            self.assertEqual(len(row), 1, msg=column)
            self.assertTrue(bool(row["present"].iloc[0]), msg=column)
            self.assertGreater(int(row["n_nonnull"].iloc[0]), 0, msg=column)


def _u8_shot_table(rng, n_groups, n_shots, make_rate=0.5, p_range=(0.3, 0.6)):
    """Synthetic hotness stage shots: ``n_groups`` player-games of ``n_shots`` shots, two games,
    each player in two player-games; makes are Bernoulli(``make_rate``) and p uniform on
    ``p_range``. Carries the shot-panel controls and factors, so the frame is also a shot panel."""
    rows = []
    for g in range(n_groups):
        p = rng.uniform(p_range[0], p_range[1], n_shots)
        y = (rng.random(n_shots) < make_rate).astype(float)
        for i in range(n_shots):
            rows.append({
                "gameId": 100 + g % 2, "canonical_player_id": 1000 + g // 2,
                "startFrame": 50 * (i + 1) + g % 7, "shotId": f"u8-{g}-{i}",
                "Y_raw": y[i], "p_primary": p[i], "residual_primary": y[i] - p[i],
                "zone_ability_fg_pct": 0.45,
                "player_prior_fg_pct": float(rng.uniform(0.35, 0.55)),
                "shooter_minutesPlayedBefore": 2.5 * i + float(rng.uniform(0.0, 2.0)),
                "period": 1 + (4 * i) // n_shots, "quarter_third": int(rng.integers(1, 4)),
            })
    return ShotTable(pd.DataFrame(rows))


def _u8_shot_tiers(shots):
    """Observed tier of every shot slot, in ``shots.frame`` order."""
    from scenarios.anomaly import anomaly_at, flat_anomaly

    flat = flat_anomaly(shots, "p_primary")
    return anomaly_at(flat, shots.offsets[shots.group_of] + shots.slot)["tier"]


def _u8_slots(shots):
    """Every reference point ``(g, k, tier)``, k = 0..n shots of the player-game."""
    from scenarios.anomaly import anomaly_at, flat_anomaly

    flat = flat_anomaly(shots, "p_primary")
    out = []
    for g, ix in enumerate(shots.groups):
        ks = np.arange(len(ix) + 1)
        tiers = anomaly_at(flat, shots.offsets[g] + ks)["tier"]
        out.extend((g, int(k), tiers[k]) for k in ks)
    return out


def _u8_row_context(shots, g, k, rng):
    """Fixed slot columns of an opportunity-style row at player-game ``g``, reference point ``k``."""
    game, player = shots.keys[g]
    return {
        "gameId": game, "canonical_player_id": player, "group": g, "k": k,
        "minutesPlayedBefore": 2.0 * k + float(rng.uniform(0.0, 2.0)),
        "follow_up_same_possession": int(rng.integers(0, 2)),
        "period": int(rng.integers(1, 5)), "quarter_third": int(rng.integers(1, 4)),
        "chance_startType": str(rng.choice(["inbound", "rebound", "steal"])),
        "transition": bool(rng.random() < 0.3),
    }


def _u8_shot_panel(shots, rng, effect=0.0, tier="far"):
    """The shot table's frame with a gaussian ``current_residual``: N(0, 1) noise plus ``effect``
    on the slots whose observed tier is ``tier``."""
    frame = shots.frame.copy()
    planted = np.asarray(_u8_shot_tiers(shots) == tier, dtype=float)
    frame["current_residual"] = rng.normal(0.0, 1.0, len(frame)) + effect * planted
    return frame


class TestContrastEngineUnit(unittest.TestCase):
    """worked examples for ``scenarios.contrasts``.

    Planted far-tier and lower first-touch-hazard effects are detected, the
    hazard keeping touchless player-chances; a true zero effect on many rows
    passes equivalence; an empty or tiny group gives an insufficient, non-
    passing component without raising; the draws of ``run_components`` line up
    with its estimate table; the p-value formulas on hand-counted draws and
    their interval equivalences; and ``n_offset_excluded`` counts the
    zero-open-seconds rows.
    """

    def test_planted_far_tier_effect_detected(self):
        from scenarios.contrasts import OK, run_component
        from scenarios.spec import Component

        rng = np.random.default_rng(8601)
        shots = _u8_shot_table(rng, 160, 14)
        frame = _u8_shot_panel(shots, rng, effect=1.5, tier="far")
        component = Component("B", "offense", True, "current_residual", "far", "reference", "increase")
        result, draws = run_component(component, {"shot": frame}, shots, n_permutations=59, seed=11)
        self.assertEqual(result.status, OK)
        self.assertGreaterEqual(result.comparison_n, 40, msg="too few far-tier rows to plant an effect")
        self.assertEqual(len(draws), 59)
        self.assertGreater(result.estimate, 0.5)
        self.assertLessEqual(result.p_increase, 0.05)
        self.assertGreater(result.p_decrease, 0.5)
        self.assertFalse(result.passes)  # decided by scenarios.verdict, not here

    def test_planted_lower_first_touch_hazard_detected_keeping_touchless_rows(self):
        import math

        from scenarios.contrasts import OK, run_component
        from scenarios.spec import Component

        rng = np.random.default_rng(8602)
        shots = _u8_shot_table(rng, 120, 12)
        base, shift, n_bins = math.log(0.3 / 0.7), -1.2, 6
        rows, chance = [], 0
        for g, k, tier in _u8_slots(shots):
            chance += 1
            logit = base + (shift if tier == "moderate" else 0.0)
            hazard = 1.0 / (1.0 + math.exp(-logit))
            context = _u8_row_context(shots, g, k, rng)
            for t in range(n_bins):  # bins stop at the first touch; touchless chances are censored
                touched = bool(rng.random() < hazard)
                rows.append({**context, "chanceId": f"c{chance}", "time_bin": t,
                             "first_touch_hazard": int(touched), "tier": tier})
                if touched:
                    break
        panel = pd.DataFrame(rows)
        touched_chance = panel.groupby("chanceId")["first_touch_hazard"].transform("max") == 1
        in_groups = panel["tier"].isin(["moderate", "reference"]) & (panel["k"] >= 3)
        touchless_rows = int((in_groups & ~touched_chance).sum())
        self.assertGreater(touchless_rows, 100, msg="the fixture needs touchless player-chances")

        component = Component("D", "offense", False, "first_touch_hazard", "moderate", "reference", "decrease")
        result, _ = run_component(component, {"person_second": panel.drop(columns="tier")}, shots,
                                  n_permutations=39, seed=12)
        self.assertEqual(result.status, OK)
        # Every person-second of the two groups is fitted, touchless chances included.
        self.assertEqual(result.n, int(in_groups.sum()))
        self.assertEqual(result.comparison_n, int((in_groups & (panel["tier"] == "moderate")).sum()))
        self.assertEqual(result.baseline_n, int((in_groups & (panel["tier"] == "reference")).sum()))
        self.assertLess(result.estimate, -0.5)
        self.assertLessEqual(result.p_decrease, 0.05)
        self.assertGreater(result.p_increase, 0.5)

    def test_equivalence_passes_with_zero_effect_and_many_rows(self):
        from scenarios.contrasts import OK, run_component
        from scenarios.spec import Component

        rng = np.random.default_rng(8603)
        shots = _u8_shot_table(rng, 1000, 15)
        frame = _u8_shot_panel(shots, rng, effect=0.0)
        component = Component("A", "offense", True, "current_residual", "ordinary", "reference", "no_change")
        result, _ = run_component(component, {"shot": frame}, shots, n_permutations=40, seed=13)
        self.assertEqual(result.status, OK)
        self.assertGreater(min(result.comparison_n, result.baseline_n), 2000)
        self.assertAlmostEqual(result.margin, 0.10)
        self.assertLessEqual(result.p_equivalence, 0.05,
                             msg=f"d={result.estimate:.4f}, s={result.null_sd:.4f}")
        self.assertGreater(result.noninf_bound, -result.margin)

    def test_insufficient_group_does_not_pass_or_raise(self):
        import math

        from scenarios.contrasts import INSUFFICIENT_ROWS, MIN_GROUP_ROWS, build_component_inputs, run_component, run_components
        from scenarios.spec import Component

        rng = np.random.default_rng(8604)
        # Every shot missed: z < 0 at every tiered slot, so the far group is empty.
        empty = _u8_shot_table(rng, 20, 8, make_rate=0.0)
        # One player-game makes all 6 shots (p = 0.5): z = 2 after 4 makes, so of its shot
        # slots k = 0..5 only k = 4 and 5 are far, 2 rows.
        tiny_frame = pd.concat([
            empty.frame,
            pd.DataFrame([{**empty.frame.iloc[0].to_dict(), "gameId": 100, "canonical_player_id": 5000,
                           "startFrame": 50 * (i + 1), "shotId": f"u8-tiny-{i}", "Y_raw": 1.0,
                           "p_primary": 0.5, "residual_primary": 0.5} for i in range(6)]),
        ], ignore_index=True)
        tiny = ShotTable(tiny_frame)
        component = Component("B", "offense", True, "current_residual", "far", "reference", "increase")
        p_fields = ("p_increase", "p_decrease", "p_two_sided", "p_equivalence",
                    "p_noninferiority", "p_nonsuperiority")
        for label, shots, expected_far in (("empty", empty, 0), ("tiny", tiny, 2)):
            with self.subTest(label):
                frame = _u8_shot_panel(shots, rng)
                result, draws = run_component(component, {"shot": frame}, shots, n_permutations=5)
                self.assertEqual(result.status, INSUFFICIENT_ROWS)
                self.assertEqual(result.comparison_n, expected_far)
                self.assertLess(result.comparison_n, MIN_GROUP_ROWS)
                self.assertGreater(result.baseline_n, MIN_GROUP_ROWS)
                self.assertFalse(result.passes)
                self.assertEqual(draws.size, 0)
                for name in p_fields + ("estimate", "null_sd"):
                    self.assertTrue(math.isnan(getattr(result, name)), msg=name)
                table, null = run_components([component], build_component_inputs(
                    panels={"shot": frame}, shots=shots, verify=False), n_permutations=5)
                self.assertEqual(table["status"].tolist(), [INSUFFICIENT_ROWS])
                self.assertEqual(null.shape, (5, 1))
                self.assertTrue(null.isna().all().all())

    def test_run_components_draws_line_up_with_estimate_table(self):
        from scenarios.contrasts import OK, RESULT_COLUMNS, build_component_inputs, null_statistics, run_component, run_components
        from scenarios.spec import Component

        rng = np.random.default_rng(8605)
        shots = _u8_shot_table(rng, 80, 12)
        frame = _u8_shot_panel(shots, rng, effect=0.5, tier="moderate")
        components = [
            Component("B", "offense", True, "current_residual", "far", "reference", "increase"),
            Component("A", "offense", True, "current_residual", "ordinary", "reference", "no_change"),
            Component("D", "offense", False, "current_residual", "moderate", "reference", "increase"),
        ]
        n_draws = 12
        inputs = build_component_inputs(panels={"shot": frame}, shots=shots, verify=False)
        table, null = run_components(components, inputs, n_permutations=n_draws, seed=14)
        ids = [c.id for c in components]
        self.assertEqual(list(table.columns), list(RESULT_COLUMNS))
        self.assertEqual(table["component"].tolist(), ids)
        self.assertEqual(list(null.columns), ids)
        self.assertEqual(len(null), n_draws)
        self.assertEqual(null.index.name, "draw")
        self.assertTrue((table["status"] == OK).all(), msg=table["status"].tolist())
        for _, row in table.iterrows():
            column = null[row["component"]].to_numpy(dtype=float)
            finite = column[np.isfinite(column)]
            with self.subTest(row["component"]):
                self.assertEqual(int(row["n_permutations"]), finite.size)
                self.assertEqual(int(row["n_failed_draws"]), n_draws - finite.size)
                self.assertAlmostEqual(float(row["null_mean"]), float(finite.mean()), places=12)
                self.assertAlmostEqual(float(row["null_sd"]), float(finite.std(ddof=1)), places=12)
                self.assertAlmostEqual(float(row["estimate"]), float(row["observed"]) - float(finite.mean()),
                                       places=12)
                recomputed = null_statistics(float(row["observed"]), column, float(row["margin"]))
                for name in ("p_increase", "p_decrease", "p_two_sided", "p_equivalence"):
                    self.assertAlmostEqual(float(row[name]), recomputed[name], places=12, msg=name)
        # Row b is the same permutation in every column: one component run alone agrees.
        _, alone = run_component(components[2], inputs, n_permutations=n_draws, seed=14)
        np.testing.assert_allclose(null[ids[2]].to_numpy(dtype=float), alone, rtol=0, atol=1e-12)

    def test_null_statistics_hand_counts(self):
        import math

        from make_miss.inference import summarize_null
        from scenarios.contrasts import Z_ONE_SIDED_95, Z_TWO_SIDED_95, null_statistics

        cases = (
            # T_obs = 0.5, finite draws 0.1, 0.5, 0.7, 0.5: three >= 0.5 and three <= 0.5.
            (0.5, [0.1, 0.5, 0.7, np.nan, 0.5], 4, 1, (1 + 3) / (1 + 4), (1 + 3) / (1 + 4)),
            # T_obs = 0.25, draws 0.1, 0.2, 0.3, 0.9, 1.0, 0.25: >= are 0.3, 0.9, 1.0, 0.25;
            # <= are 0.1, 0.2, 0.25.
            (0.25, [0.1, np.nan, 0.2, 0.3, 0.9, 1.0, 0.25, np.nan], 6, 2, (1 + 4) / (1 + 6), (1 + 3) / (1 + 6)),
            # Above every draw / below every draw.
            (2.0, [0.1, -0.3, 0.4], 3, 0, 1 / 4, 4 / 4),
            (-2.0, [0.1, -0.3, 0.4], 3, 0, 4 / 4, 1 / 4),
        )
        margin = 0.1
        for observed, draws, b, failed, p_inc, p_dec in cases:
            with self.subTest(observed=observed, draws=draws):
                out = null_statistics(observed, draws, margin)
                finite = np.array([x for x in draws if np.isfinite(x)])
                self.assertEqual(out["n_permutations"], b)
                self.assertEqual(out["n_failed_draws"], failed)
                self.assertAlmostEqual(out["p_increase"], p_inc, places=15)
                self.assertAlmostEqual(out["p_decrease"], p_dec, places=15)
                summary = summarize_null(observed, finite)
                self.assertAlmostEqual(out["p_two_sided"], float(summary["empirical_p_value_rank_based"]),
                                       places=15)
                mean, sd = float(finite.mean()), float(finite.std(ddof=1))
                self.assertAlmostEqual(out["null_mean"], mean, places=15)
                self.assertAlmostEqual(out["null_sd"], sd, places=15)
                self.assertAlmostEqual(out["estimate"], observed - mean, places=15)
                self.assertAlmostEqual(out["noninf_bound"], observed - mean - Z_ONE_SIDED_95 * sd, places=15)
                self.assertAlmostEqual(out["ci_low"], observed - mean - Z_TWO_SIDED_95 * sd, places=15)
                self.assertAlmostEqual(out["ci_high"], observed - mean + Z_TWO_SIDED_95 * sd, places=15)
        # Fewer than 2 finite draws: every statistic NaN, the failures still counted.
        out = null_statistics(0.5, [0.2, np.nan, np.nan], margin)
        self.assertEqual((out["n_permutations"], out["n_failed_draws"]), (1, 2))
        for name in ("p_increase", "p_decrease", "p_two_sided", "p_equivalence", "estimate", "null_sd"):
            self.assertTrue(math.isnan(out[name]), msg=name)

    def test_margin_pvalues_match_interval_rules(self):
        import itertools
        import math

        from scipy import stats

        from scenarios.contrasts import Z_ONE_SIDED_95, margin_pvalues

        z = float(stats.norm.ppf(0.95))
        self.assertEqual(Z_ONE_SIDED_95, z)
        self.assertAlmostEqual(z, 1.645, places=3)

        def check(d, s, m):
            out = margin_pvalues(d, s, m)
            lower, upper = d - z * s, d + z * s
            msg = f"d={d!r}, s={s!r}, m={m!r}"
            self.assertEqual(out["p_noninferiority"] <= 0.05, lower > -m, msg=msg)
            self.assertEqual(out["p_nonsuperiority"] <= 0.05, upper < m, msg=msg)
            self.assertEqual(out["p_equivalence"] <= 0.05, (lower > -m) and (upper < m), msg=msg)
            self.assertEqual(out["p_equivalence"], max(out["p_noninferiority"], out["p_nonsuperiority"]))

        sds = (0.001, 0.01, 0.03, 0.05, 0.1, 0.3)
        margins = (0.05, 0.10, math.log(1.25))
        checked = 0
        for d, s, m in itertools.product(np.linspace(-0.6, 0.6, 61), sds, margins):
            bounds = (d - z * s + m, d + z * s - m)
            if min(abs(b) for b in bounds) < 1e-9:  # exactly on a boundary: not tested
                continue
            check(float(d), s, m)
            checked += 1
        self.assertGreater(checked, 1000)
        # Just inside and just outside each one-sided bound.
        for s, m in itertools.product(sds, margins):
            eps = 1e-7 * (m + s)
            for d in (-m + z * s + eps, -m + z * s - eps, m - z * s + eps, m - z * s - eps):
                check(d, s, m)
        # Within the margin but measured precisely enough: equivalence passes.
        self.assertLessEqual(margin_pvalues(0.05, 0.02, 0.1)["p_equivalence"], 0.05)
        self.assertGreater(margin_pvalues(0.05, 0.04, 0.1)["p_equivalence"], 0.05)

    def test_n_offset_excluded_counts_zero_open_seconds_rows(self):
        from scenarios.contrasts import OK, run_component
        from scenarios.spec import Component

        rng = np.random.default_rng(8608)
        shots = _u8_shot_table(rng, 60, 10)
        rows = []
        for g, k, _ in _u8_slots(shots):
            usable = bool(rng.random() < 0.8)
            open_seconds = 0.0 if rng.random() < 0.2 else float(rng.uniform(0.5, 8.0))
            rows.append({**_u8_row_context(shots, g, k, rng), "usable": usable, "open_seconds": open_seconds,
                         "passes_per_open_second": int(rng.poisson(0.3 * open_seconds))})
        panel = pd.DataFrame(rows)
        zero = panel["open_seconds"] == 0
        usable = panel["usable"]
        self.assertGreater(int((zero & usable).sum()), 10)
        self.assertGreater(int((zero & ~usable).sum()), 3)

        component = Component("D", "offense", False, "passes_per_open_second", "moderate", "reference", "decrease")
        for population, members in (("usable", usable), ("all", pd.Series(True, index=panel.index))):
            with self.subTest(population):
                result, _ = run_component(component, {"opportunity": panel}, shots, n_permutations=3,
                                          seed=15, population=population)
                self.assertEqual(result.status, OK)
                self.assertEqual(result.population, population)
                self.assertEqual(result.n_offset_excluded, int((zero & members).sum()))
                # No zero-exposure row is fitted.
                from scenarios.anomaly import anomaly_at, flat_anomaly

                tiers = anomaly_at(flat_anomaly(shots, "p_primary"),
                                   shots.offsets[panel["group"].to_numpy()] + panel["k"].to_numpy())["tier"]
                fitted = members & ~zero & pd.Series(tiers).isin(["moderate", "reference"]).to_numpy()
                self.assertEqual(result.n, int(fitted.sum()))


_P3_GAMES = (101, 102)
_P3_SHOOTERS = (1, 2, 3, 4, 5, 6)
_P3_NON_SHOOTER = 9  # on court in the non-shot panels, never shoots: no player-game


def _p3_shot_frame(rng):
    """Synthetic shot panel that is also the hotness stage shot table: games 101 and 102 x
    players 1-6, 8 to 14 shots per player-game, with the shot_defender_distance model's
    columns. About 15% of the shots are on non-usable chances. The rows come shuffled, so
    the engine has to align them with the shot table by shotId."""
    rows = []
    for game in _P3_GAMES:
        for player in _P3_SHOOTERS:
            n = int(rng.integers(8, 15))
            frames = np.sort(rng.choice(np.arange(100, 20_000), size=n, replace=False))
            p = rng.uniform(0.25, 0.65, n)
            y = (rng.random(n) < p).astype(float)
            prior = float(rng.uniform(0.35, 0.55))
            for j in range(n):
                frame = int(frames[j])
                rows.append({
                    "shotId": f"{game}-{player}-{j}",
                    "gameId": game,
                    "canonical_player_id": player,
                    "startFrame": frame,
                    "Y_raw": y[j],
                    "p_primary": p[j],
                    "residual_primary": y[j] - p[j],
                    "shot_defender_distance": float(rng.normal(5.0, 2.0)),
                    "distance": float(rng.uniform(2.0, 28.0)),
                    "shotClock": float(rng.uniform(1.0, 24.0)),
                    "chance_usable": int(rng.random() < 0.85),
                    "player_prior_fg_pct": prior,
                    "shooter_minutesPlayedBefore": frame / 600.0 + float(rng.uniform(0.0, 0.5)),
                    "period": 1 + frame // 5000,
                    "quarter_third": (frame % 5000) // 1700,
                })
    frame = pd.DataFrame(rows)
    return frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)


def _p3_chance_fields(rng, game):
    """One synthetic chance's start frame and its slot fields."""
    start = int(rng.integers(100, 20_000))
    return start, {
        "gameId": game,
        "reference_frame": start,
        "period": 1 + start // 5000,
        "quarter_third": (start % 5000) // 1700,
        "chance_startType": str(rng.choice(["live", "dead"])),
        "transition": int(rng.random() < 0.3),
    }


def _p3_opportunity_frame(rng):
    """Synthetic opportunity panel: 25 chances per game, each with players 1-6 and the
    non-shooter 9. About a quarter of the player-chances have open_seconds = 0 and about a
    fifth of the chances are non-usable."""
    rows = []
    for game in _P3_GAMES:
        for chance in range(25):
            start, fields = _p3_chance_fields(rng, game)
            usable = int(rng.random() < 0.8)
            for player in _P3_SHOOTERS + (_P3_NON_SHOOTER,):
                open_seconds = 0.0 if rng.random() < 0.25 else float(rng.uniform(0.5, 8.0))
                rows.append({
                    **fields,
                    "canonical_player_id": player,
                    "chanceId": f"{game}-{chance}",
                    "usable": usable,
                    "open_seconds": open_seconds,
                    "passes_per_open_second": float(rng.poisson(0.4 * open_seconds)),
                    "minutesPlayedBefore": start / 600.0 + float(rng.uniform(0.0, 0.5)),
                    "follow_up_same_possession": float(rng.random() < 0.2),
                })
    return pd.DataFrame(rows)


def _p3_person_second_frame(rng):
    """Synthetic person-second panel: 12 chances per game, players 1-6 and 9, time bins
    0..L per player-chance (L in 0-5), first_touch_hazard 1 in the last bin for about 60%
    of the player-chances. Every second of a chance shares the chance's reference frame."""
    rows = []
    for game in _P3_GAMES:
        for chance in range(12):
            start, fields = _p3_chance_fields(rng, game)
            for player in _P3_SHOOTERS + (_P3_NON_SHOOTER,):
                last = int(rng.integers(0, 6))
                touched = bool(rng.random() < 0.6)
                minutes = start / 600.0 + float(rng.uniform(0.0, 0.5))
                follow_up = float(rng.random() < 0.2)
                for second in range(last + 1):
                    rows.append({
                        **fields,
                        "canonical_player_id": player,
                        "chanceId": f"{game}-{chance}",
                        "usable": 1,
                        "time_bin": second,
                        "first_touch_hazard": float(touched and second == last),
                        "minutesPlayedBefore": minutes + second / 60.0,
                        "follow_up_same_possession": follow_up,
                    })
    return pd.DataFrame(rows)


def _p3_slots(shots, games, players, reference):
    """Per row, its player-game in ``shots`` (-1 if none) and k, the number of that
    player-game's shots with startFrame strictly before the row's reference frame."""
    starts = shots.frame["startFrame"].to_numpy(dtype=np.int64)
    group = np.full(len(games), -1, dtype=np.int64)
    k = np.zeros(len(games), dtype=np.int64)
    for i, (game, player, ref) in enumerate(zip(games, players, reference)):
        g = shots.group_index.get((int(game), int(player)))
        if g is None:
            continue
        group[i] = g
        k[i] = int(np.sum(starts[shots.groups[g]] < ref))
    return group, k


def _p3_expected_anomaly(shots, perm, group, k):
    """``as_of_anomaly`` on each player-game's (y, p_primary) in the permuted order
    (``perm`` slot -> source shot, None = observed), read at each row's k."""
    from scenarios.anomaly import ANOMALY_COLUMNS, as_of_anomaly

    y = shots.y
    p = shots.frame["p_primary"].to_numpy(dtype=float)
    order = np.arange(shots.n) if perm is None else perm
    out = {name: np.full(len(group), np.nan) for name in ANOMALY_COLUMNS}
    out["tier"] = np.full(len(group), None, dtype=object)
    for g in np.unique(group):
        rows = group == g
        source = order[shots.groups[g]]
        values = as_of_anomaly(y[source], p[source])
        for name in ANOMALY_COLUMNS:
            out[name][rows] = values[name][k[rows]]
    return out


def _p3_member(label, rows):
    """The group predicates the Property 3 components use, restated from the design."""
    tier = rows["tier"]
    streak = np.asarray(rows["prior_make_streak"], dtype=float)
    if label in ("reference", "ordinary", "moderate", "far"):
        return tier == label
    if label == "streak_low_z":
        return ((tier == "reference") | (tier == "ordinary")) & (streak >= 2)
    if label == "reference_no_streak":
        return (tier == "reference") & (streak < 2)
    raise KeyError(label)


def _p3_run(component, frames, shots, seed, n_permutations):
    """``run_component`` with spies on the per-draw hooks of ``scenarios.contrasts``.

    ``anomaly_at`` is how the engine reads the recomputed anomaly at the plan's rows and
    ``_fit`` is the model call of every fit (observed first, then one per draw). Both
    spies call the real functions and record their inputs; nothing is replaced. Returns
    the result, the draws, the anomaly the engine read on each call and each fit's inputs.
    """
    from unittest import mock

    import scenarios.contrasts as contrasts

    real_anomaly_at, real_fit = contrasts.anomaly_at, contrasts._fit
    read, fits = [], []

    def anomaly_spy(flat, flat_index):
        rows = real_anomaly_at(flat, flat_index)
        read.append({
            "flat_index": np.array(flat_index, copy=True),
            "rows": {name: np.array(values, copy=True) for name, values in rows.items()},
        })
        return rows

    def fit_spy(plan, cols, indicator, with_covariance):
        fits.append({
            "rows": plan.rows.copy(),
            "flat_index": plan.flat_index.copy(),
            "cols": {name: np.array(values, dtype=float, copy=True) for name, values in cols.items()},
            "factors": {name: np.array(codes, copy=True) for name, codes in plan.panel.factors.items()},
            "indicator": np.array(indicator, dtype=float, copy=True),
            "offset": None if plan.offset is None else np.array(plan.offset, copy=True),
            "n_offset_excluded": plan.n_offset_excluded,
            "with_covariance": with_covariance,
        })
        return real_fit(plan, cols, indicator, with_covariance)

    inputs = contrasts.ComponentInputs(shots=shots, frames=frames)
    with mock.patch.object(contrasts, "anomaly_at", anomaly_spy), \
            mock.patch.object(contrasts, "_fit", fit_spy):
        result, draws = contrasts.run_component(
            component, inputs, n_permutations=n_permutations, seed=seed)
    return result, draws, read, fits


class TestPermutationRecomputationProperty(unittest.TestCase):
    """Property 3 (permutation recomputation): on every draw of ``run_component`` the
    tiers, z, prior makes and prior make streaks the engine uses equal ``as_of_anomaly``
    on each player-game's permuted shot order, read at the row's k; slot attributes
    (controls, factors, offsets, fixed outcomes) are unchanged, so the rows excluded for
    open_seconds = 0 are the same in every draw; and on the shot panel the outcome and
    the shot characteristics move with their shot (``values[perm]``).

    Draw b must be the b-th ``ShotTable.draw`` of ``np.random.default_rng(seed)``; the
    expected anomaly is computed from those permutations independently of the engine's
    ``flat_anomaly``/``anomaly_at`` layout.

    """

    N_DRAWS = 100

    def _check_anomaly(self, shots, result, read, fits, seed, group, k, kept, component):
        """Checks shared by every panel; returns the expected permutations (None first)."""
        from scenarios.anomaly import ANOMALY_COLUMNS

        self.assertEqual(result.status, "ok", msg="the observed fit must succeed for draws to run")
        self.assertEqual(len(fits), self.N_DRAWS + 1)
        self.assertEqual(len(read), self.N_DRAWS + 1)
        self.assertEqual([f["with_covariance"] for f in fits], [True] + [False] * self.N_DRAWS)
        self.assertGreater(len(kept), 0)

        rng = np.random.default_rng(seed)
        perms = [None] + [shots.draw(rng) for _ in range(self.N_DRAWS)]
        expected_flat_index = shots.offsets[group[kept]] + k[kept]
        observed_tiers = observed_indicator = None
        tier_changes = indicator_changes = 0
        for b, (perm, used, fit) in enumerate(zip(perms, read, fits)):
            where = "observed fit" if b == 0 else f"draw {b - 1}"
            if perm is not None:  # a within-player-game re-ordering of whole shots
                for ix in shots.groups:
                    np.testing.assert_array_equal(np.sort(perm[ix]), ix, err_msg=where)
            # The same rows, read at the same (group, k), in every fit.
            np.testing.assert_array_equal(fit["rows"], kept, err_msg=where)
            np.testing.assert_array_equal(fit["flat_index"], expected_flat_index, err_msg=where)
            np.testing.assert_array_equal(used["flat_index"], expected_flat_index, err_msg=where)

            expected = _p3_expected_anomaly(shots, perm, group[kept], k[kept])
            for name in ANOMALY_COLUMNS:
                ours, theirs = used["rows"][name], expected[name]
                if name == "tier":
                    bad = np.flatnonzero(ours != theirs)
                    self.assertEqual(
                        bad.size, 0,
                        msg=f"{where}: tier differs at panel row {kept[bad[:1]]}: "
                            f"engine {ours[bad[:1]]}, as_of_anomaly {theirs[bad[:1]]}")
                else:
                    np.testing.assert_allclose(
                        np.asarray(ours, dtype=float), theirs, rtol=0, atol=1e-12,
                        err_msg=f"{where}: {name}")

            comparison = _p3_member(component.comparison, expected)
            baseline = _p3_member(component.baseline, expected)
            self.assertFalse(np.any(comparison & baseline))
            indicator = np.full(len(kept), np.nan)
            indicator[baseline] = 0.0
            indicator[comparison] = 1.0
            np.testing.assert_array_equal(fit["indicator"], indicator, err_msg=f"{where}: group indicator")

            if b == 0:
                observed_tiers, observed_indicator = expected["tier"], indicator
            else:
                tier_changes += bool(np.any(expected["tier"] != observed_tiers))
                indicator_changes += not np.array_equal(indicator, observed_indicator, equal_nan=True)
        # Non-vacuous: permuting the order changes the tiers and the groups.
        self.assertGreater(tier_changes, self.N_DRAWS // 2)
        self.assertGreater(indicator_changes, self.N_DRAWS // 2)
        return perms

    def _check_fixed(self, fits, frame, kept, columns, factors):
        """Every listed column and factor is the slot's own value, identical in every fit."""
        for b, fit in enumerate(fits):
            where = "observed fit" if b == 0 else f"draw {b - 1}"
            for name in columns:
                np.testing.assert_array_equal(
                    fit["cols"][name], frame[name].to_numpy(dtype=float)[kept], err_msg=f"{where}: {name}")
            self.assertEqual(set(fit["factors"]), set(factors), msg=where)
            for name in factors:
                np.testing.assert_array_equal(fit["factors"][name], fits[0]["factors"][name],
                                              err_msg=f"{where}: factor {name}")
                # The codes partition the rows exactly as the slot's own values do.
                np.testing.assert_array_equal(
                    pd.factorize(fit["factors"][name])[0],
                    pd.factorize(frame[name].astype(str).to_numpy()[kept])[0],
                    err_msg=f"{where}: factor {name}")

    def test_shot_panel_tiers_recomputed_and_whole_shots_move(self):
        from scenarios.spec import MEASURE_REGISTRY, Component

        component = Component("C", "defense", True, "shot_defender_distance", "ordinary", "reference")
        measure = MEASURE_REGISTRY[component.measure]
        self.assertEqual(set(measure.controls), {"player_prior_fg_pct", "shooter_minutesPlayedBefore",
                                                 "distance", "shotClock"})
        for data_seed, seed in ((8401, 20_260_946), (8402, 77)):
            panel = _p3_shot_frame(np.random.default_rng(data_seed))
            shots = ShotTable(panel)
            result, _, read, fits = _p3_run(component, {"shot": panel}, shots, seed, self.N_DRAWS)

            ordered = shots.frame  # prepared shot-panel row i is shot i of the shot table
            group, k = _p3_slots(shots, ordered["gameId"], ordered["canonical_player_id"],
                                 ordered["startFrame"])
            np.testing.assert_array_equal(group, shots.group_of)
            kept = np.flatnonzero(k >= 3)
            perms = self._check_anomaly(shots, result, read, fits, seed, group, k, kept, component)

            # Slot attributes stay put.
            self._check_fixed(fits, ordered, kept, ("player_prior_fg_pct", "shooter_minutesPlayedBefore"),
                              measure.factors)
            # Shot attributes move with their shot: the outcome (masked to usable chances
            # before it moves) and the shot characteristics are values[perm].
            usable = ordered["chance_usable"].to_numpy(dtype=float) == 1.0
            moving = {
                "shot_defender_distance": np.where(usable, ordered["shot_defender_distance"], np.nan),
                "distance": ordered["distance"].to_numpy(dtype=float),
                "shotClock": ordered["shotClock"].to_numpy(dtype=float),
            }
            moved = 0
            for b, (perm, fit) in enumerate(zip(perms, fits)):
                order = np.arange(shots.n) if perm is None else perm
                for name, values in moving.items():
                    np.testing.assert_array_equal(fit["cols"][name], values[order[kept]],
                                                  err_msg=f"draw {b - 1}: {name}")
                moved += perm is not None and not np.array_equal(order[kept], kept)
                self.assertIsNone(fit["offset"])
            self.assertGreater(moved, self.N_DRAWS // 2)

    def test_opportunity_offset_exclusions_fixed_across_draws(self):
        from scenarios.spec import MEASURE_REGISTRY, Component

        component = Component("D", "offense", False, "passes_per_open_second", "ordinary", "reference")
        measure = MEASURE_REGISTRY[component.measure]
        self.assertEqual(measure.offset, "open_seconds")
        self.assertTrue(measure.tracking)
        for data_seed, seed in ((8411, 20_260_946), (8412, 5)):
            rng = np.random.default_rng(data_seed)
            shots = ShotTable(_p3_shot_frame(rng))
            frame = _p3_opportunity_frame(rng)
            result, _, read, fits = _p3_run(component, {"opportunity": frame}, shots, seed, self.N_DRAWS)

            group, k = _p3_slots(shots, frame["gameId"], frame["canonical_player_id"],
                                 frame["reference_frame"])
            usable = frame["usable"].to_numpy() == 1
            open_seconds = frame["open_seconds"].to_numpy(dtype=float)
            zero = open_seconds == 0
            kept = np.flatnonzero((group >= 0) & (k >= 3) & usable & ~zero)
            self._check_anomaly(shots, result, read, fits, seed, group, k, kept, component)
            self._check_fixed(fits, frame, kept, (measure.name, *measure.controls), measure.factors)

            # Zero-open-seconds rows: counted among usable chances, and never fit.
            self.assertEqual(result.n_offset_excluded, int(np.sum(usable & zero)))
            # Non-vacuous: some excluded rows would otherwise be eligible for a group.
            self.assertGreater(int(np.sum((group >= 0) & (k >= 3) & usable & zero)), 0)
            for b, fit in enumerate(fits):
                where = "observed fit" if b == 0 else f"draw {b - 1}"
                self.assertEqual(fit["n_offset_excluded"], result.n_offset_excluded, msg=where)
                self.assertFalse(np.any(zero[fit["rows"]]), msg=where)
                np.testing.assert_array_equal(fit["offset"], np.log(open_seconds[kept]), err_msg=where)
                self.assertTrue(np.all(np.isfinite(fit["offset"])), msg=where)

    def test_person_second_streak_groups_recomputed_slots_fixed(self):
        from scenarios.spec import MEASURE_REGISTRY, Component

        component = Component("E", "offense", False, "first_touch_hazard",
                              "streak_low_z", "reference_no_streak")
        measure = MEASURE_REGISTRY[component.measure]
        self.assertIn("time_bin", measure.factors)
        data_seed, seed = 8421, 20_260_946
        rng = np.random.default_rng(data_seed)
        shots = ShotTable(_p3_shot_frame(rng))
        frame = _p3_person_second_frame(rng)
        result, _, read, fits = _p3_run(component, {"person_second": frame}, shots, seed, self.N_DRAWS)

        group, k = _p3_slots(shots, frame["gameId"], frame["canonical_player_id"],
                             frame["reference_frame"])
        kept = np.flatnonzero((group >= 0) & (k >= 3))
        self._check_anomaly(shots, result, read, fits, seed, group, k, kept, component)
        self._check_fixed(fits, frame, kept, (measure.name, *measure.controls), measure.factors)
        for fit in fits:
            self.assertIsNone(fit["offset"])
            self.assertEqual(fit["n_offset_excluded"], 0)


# Property 9 fixtures: 4 games x 10 players = 40 player-games of 5-15 shots, and
# 40 chances per game with 5 of the 10 players on court, so each player-game has
# about 20 player-chances and every tier occurs.
_P9_SEED = 20_260_909
_P9_GAMES = (1, 2, 3, 4)
_P9_PLAYERS = tuple(range(101, 111))
_P9_GAME_FRAMES = 60_000      # 40 minutes at 25 frames per second
_P9_PERIOD_FRAMES = 15_000
_P9_CHANCES_PER_GAME = 40
_P9_START_TYPES = ("dead_ball", "live_ball", "made_shot")
_P9_BASE_HAZARD = 0.15        # per-second first-touch probability
# B = 39 draws: with B + 1 = 40, p <= 0.05 means the observed statistic ranks in the
# top 2 (p_increase), the bottom 2 (p_decrease) or the top or bottom 1 (p_two_sided,
# (1 + 2 min(#below, #above)) / 40) of the 40 exchangeable values, so each rejects
# with probability exactly 2/40 = 0.05 under the null when no draw fails or ties.
_P9_B = 39
_P9_N_NULL = 150              # null datasets per outcome
_P9_P_FIELDS = ("p_increase", "p_decrease", "p_two_sided")


def _p9_row_anomaly(frame, table):
    """Observed-order anomaly (``tier``, ``prior_makes``, ...) of each row of ``frame``,
    looked up at the player's shots strictly before ``reference_frame``."""
    from scenarios.anomaly import anomaly_at, flat_anomaly
    from scenarios.contrasts import shot_lookup

    group, k = shot_lookup(frame, table)
    index = np.where(group >= 0, table.offsets[np.maximum(group, 0)] + k, -1)
    return anomaly_at(flat_anomaly(table, "p_primary"), index)


def _p9_shots(rng, plant=0.0):
    """Synthetic hotness stage shots and the ShotTable built from them.

    Makes are Bernoulli(p) with p uniform on [0.30, 0.65], independent of shot
    order, so whole shots are exchangeable within each player-game.
    ``current_residual`` is ``Y_raw - p_primary`` (the shot's own residual, which
    carries the finite-sequence bias). ``shot_defender_distance`` is a player effect
    plus N(0, 1.5) noise plus ``plant`` on the shots whose observed tier is moderate.
    """
    parts = []
    skill = dict(zip(_P9_PLAYERS, rng.normal(0.0, 1.0, len(_P9_PLAYERS))))
    for game in _P9_GAMES:
        for player in _P9_PLAYERS:
            n = int(rng.integers(5, 16))
            frames = np.sort(rng.choice(np.arange(300, _P9_GAME_FRAMES - 300), n, replace=False))
            p = rng.uniform(0.30, 0.65, n)
            y = (rng.random(n) < p).astype(float)
            parts.append(pd.DataFrame({
                "shotId": [f"p9-{game}-{player}-{i}" for i in range(n)],
                "gameId": game, "canonical_player_id": player, "startFrame": frames,
                "Y_raw": y, "p_primary": p,
                "player_prior_fg_pct": float(rng.uniform(0.38, 0.52)),
                "shooter_minutesPlayedBefore": frames / 1500.0 * float(rng.uniform(0.6, 0.9)),
                "distance": rng.uniform(2.0, 26.0, n), "shotClock": rng.uniform(1.0, 24.0, n),
                "shot_defender_distance": 5.0 + skill[player] + rng.normal(0.0, 1.5, n),
                "chance_usable": 1,
            }))
    shots = pd.concat(parts, ignore_index=True)
    shots["residual_primary"] = shots["Y_raw"] - shots["p_primary"]
    shots["current_residual"] = shots["residual_primary"]
    shots["period"] = shots["startFrame"] // _P9_PERIOD_FRAMES + 1
    shots["quarter_third"] = (shots["startFrame"] % _P9_PERIOD_FRAMES) * 3 // _P9_PERIOD_FRAMES
    table = ShotTable(shots)
    if plant:
        tier = _p9_row_anomaly(shots.assign(reference_frame=shots["startFrame"]), table)["tier"]
        shots["shot_defender_distance"] += plant * (tier == "moderate")
    return shots, table


def _p9_opportunity(rng, table, hazard_shift=0.0):
    """Synthetic opportunity panel: every on-court player of every chance, touches or not.

    Each player-chance lasts 2-10 s. Its first touch comes from a per-second
    hazard of 0.15, with ``hazard_shift`` added to the log-odds on rows whose
    observed tier is moderate; ``any_touch`` is 1 when the touch falls before the
    chance end. ``passes_per_open_second`` is Poisson(0.3 open_seconds) with
    open_seconds 0 on about one row in eight, and about 10% of rows are not usable.
    """
    import math

    rows = []
    for game in _P9_GAMES:
        starts = np.sort(rng.choice(np.arange(300, _P9_GAME_FRAMES - 400), _P9_CHANCES_PER_GAME, replace=False))
        for j, start in enumerate(starts):
            start = int(start)
            end = start + 25 * int(rng.integers(2, 11)) + int(rng.integers(0, 25))
            context = {
                "gameId": game, "chanceId": f"{game}-c{j}", "possessionId": f"{game}-p{j}",
                "period": start // _P9_PERIOD_FRAMES + 1,
                "quarter_third": (start % _P9_PERIOD_FRAMES) * 3 // _P9_PERIOD_FRAMES,
                "chance_startType": str(rng.choice(_P9_START_TYPES)),
                "transition": int(rng.random() < 0.3), "qualityIndex": 4,
                "frontcourtFrame": start + 50, "reference_frame": start, "chance_endFrame": end,
            }
            for player in rng.choice(_P9_PLAYERS, 5, replace=False):
                open_seconds = float(rng.integers(0, 8))
                rows.append({
                    **context, "playerId": int(player), "canonical_player_id": int(player),
                    "minutesPlayedBefore": start / 1500.0 * float(rng.uniform(0.6, 0.9)),
                    "follow_up_same_possession": int(rng.random() < 0.15),
                    "usable": int(rng.random() < 0.9), "open_seconds": open_seconds,
                    "passes_per_open_second": int(rng.poisson(0.3 * open_seconds)),
                })
    frame = pd.DataFrame(rows)
    moderate = _p9_row_anomaly(frame, table)["tier"] == "moderate"
    logit = math.log(_P9_BASE_HAZARD / (1.0 - _P9_BASE_HAZARD)) + hazard_shift * moderate
    hazard = 1.0 / (1.0 + np.exp(-logit))
    start = frame["reference_frame"].to_numpy(dtype=np.int64)
    end = frame["chance_endFrame"].to_numpy(dtype=np.int64)
    touch_bin = rng.geometric(hazard) - 1                 # 0-based second of the first touch
    touch_frame = np.minimum(start + 25 * touch_bin + rng.integers(0, 25, len(frame)), end)
    touched = touch_bin <= (end - start) // 25
    frame["any_touch"] = touched.astype(np.int64)
    frame["first_touch_frame"] = np.where(touched, touch_frame, np.nan)
    return frame


def _p9_world(rng, plant=0.0, hazard_shift=0.0, panels=("shot", "opportunity", "person_second")):
    """``ComponentInputs`` holding the requested synthetic panels and their shot table.

    The person-second panel is built from the opportunity panel by
    ``scenarios.opportunity.build_person_second_panel`` (bins to the first touch,
    touchless player-chances censored at the chance end)."""
    from scenarios.contrasts import ComponentInputs
    from scenarios.opportunity import build_person_second_panel

    shots, table = _p9_shots(rng, plant)
    frames = {"shot": shots}
    if "opportunity" in panels or "person_second" in panels:
        opportunity = _p9_opportunity(rng, table, hazard_shift)
        frames["opportunity"] = opportunity
        if "person_second" in panels:
            frames["person_second"] = build_person_second_panel(opportunity)
    return ComponentInputs(shots=table, frames={name: frames[name] for name in panels})


def _p9_component(measure, comparison="moderate", baseline="reference", direction="no_change"):
    from scenarios.spec import Component

    return Component("P9", "offense", False, measure, comparison, baseline, direction)


def _p9_dense_reference(frame, table, component, measure, usable_column="usable"):
    """Comparison-indicator coefficient, cluster-robust SE and row count from a dense
    dummy-variable fit.

    Rows and design follow the convention of ``run_component`` and ``fit_model``:
    rows in the comparison or baseline group (observed-order tiers) with a finite
    outcome and controls, usable when the measure is a tracking one, and an
    exposure > 0 when it has an offset; the design is the 0/1 indicator, the
    controls standardised on those rows, and one dummy per factor level except the
    most frequent one. The player effect enters as one dummy column per player
    (no absorption), ``log(exposure)`` is added to the linear predictor, and the
    penalised objective ``sum(loss) + ridge / 2 * ||theta||^2`` (ridge on every
    coefficient, ``permutation.permutation.RIDGE``) is minimised by plain Newton steps
    with step halving. The SE is the player-game cluster sandwich ``H^-1 M H^-1``
    with the penalised Hessian ``H``, unpenalised cluster scores and the small-sample
    factor ``G / (G - 1) * (n - 1) / (n - p)``, p the number of columns.
    """
    from scipy.special import expit

    from permutation.permutation import RIDGE
    from scenarios.contrasts import shot_lookup
    from scenarios.spec import GROUP_PREDICATES

    rows = _p9_row_anomaly(frame, table)
    comparison = GROUP_PREDICATES[component.comparison](rows)
    baseline = GROUP_PREDICATES[component.baseline](rows)
    y = pd.to_numeric(frame[measure.name]).to_numpy(dtype=float)
    keep = (comparison | baseline) & np.isfinite(y)
    controls = [pd.to_numeric(frame[c]).to_numpy(dtype=float) for c in measure.controls]
    for values in controls:
        keep &= np.isfinite(values)
    if measure.tracking:
        keep &= pd.to_numeric(frame[usable_column]).to_numpy(dtype=float) == 1.0
    offset = np.zeros(len(frame))
    if measure.offset is not None:
        exposure = pd.to_numeric(frame[measure.offset]).to_numpy(dtype=float)
        keep &= np.isfinite(exposure) & (exposure > 0)
        offset = np.log(np.where(keep, exposure, 1.0))

    columns = [comparison[keep].astype(float)]
    for values in controls:
        values = values[keep]
        if values.std() > 0:
            columns.append((values - values.mean()) / values.std())
    for name in measure.factors:
        codes = pd.factorize(frame[name].astype(str))[0][keep]
        counts = np.bincount(codes)
        for level in np.nonzero(counts)[0]:
            if level != int(counts.argmax()):
                columns.append((codes == level).astype(float))
    players = np.unique(frame["canonical_player_id"].to_numpy()[keep], return_inverse=True)[1]
    design = np.column_stack(columns + [(players == level).astype(float) for level in range(players.max() + 1)])
    y, offset = y[keep], offset[keep]
    clusters = np.unique(shot_lookup(frame, table)[0][keep], return_inverse=True)[1]
    family, ridge = measure.family, RIDGE[measure.family]
    n, p = design.shape

    def mean_weight(theta):
        eta = design @ theta + offset
        if family == "binomial":
            mu = expit(eta)
            return eta, mu, mu * (1.0 - mu)
        mu = np.exp(eta)
        return eta, mu, mu

    def objective(theta):
        eta, mu, _ = mean_weight(theta)
        loss = np.sum(np.logaddexp(0.0, eta) - y * eta) if family == "binomial" else np.sum(mu - y * eta)
        return float(loss + 0.5 * ridge * theta @ theta)

    theta = np.zeros(p)
    for _ in range(200):
        _, mu, w = mean_weight(theta)
        hessian = design.T @ (design * w[:, None]) + ridge * np.eye(p)
        step = np.linalg.solve(hessian, design.T @ (y - mu) - ridge * theta)
        scale, current = 1.0, objective(theta)
        while objective(theta + scale * step) > current and scale > 1e-12:
            scale *= 0.5
        theta = theta + scale * step
        if np.max(np.abs(scale * step)) < 1e-14:
            break
    _, mu, w = mean_weight(theta)
    bread = np.linalg.inv(design.T @ (design * w[:, None]) + ridge * np.eye(p))
    n_clusters = int(clusters.max()) + 1
    scores = np.zeros((n_clusters, p))
    np.add.at(scores, clusters, design * (y - mu)[:, None])
    correction = n_clusters / (n_clusters - 1) * (n - 1) / (n - p)
    covariance = correction * bread @ (scores.T @ scores) @ bread
    return float(theta[0]), float(np.sqrt(covariance[0, 0])), n


class TestInferenceCalibrationProperty(unittest.TestCase):
    """Property 9 (inference calibration): under a null with the real group
    structure scaled down, each rank-based component p-value (``p_increase``,
    ``p_decrease``, ``p_two_sided``) is at most 0.05 about 5% of the time, for a
    gaussian shot-panel outcome, a binomial opportunity outcome and the
    person-second first-touch hazard; an offset fit and a hazard fit with
    ``time_bin`` factors match a dense dummy-variable fit; planted moderate-tier
    effects are detected.


    Sizes: 40 player-games of 5-15 shots (about 400 shots), 800 player-chances and
    about 3,600 person-seconds per synthetic dataset; ``_P9_N_NULL = 150`` null
    datasets per outcome at ``B = _P9_B = 39`` (see ``_P9_B`` for why B + 1 = 40
    makes every rejection probability exactly 0.05).
    """

    def _null_pvalues(self, index, measure, panels):
        """p-values of ``_P9_N_NULL`` independent null datasets for one outcome."""
        from scenarios.contrasts import OK, run_component

        component = _p9_component(measure)
        values = {name: [] for name in _P9_P_FIELDS}
        failed, statuses = 0, []
        for i in range(_P9_N_NULL):
            inputs = _p9_world(np.random.default_rng([_P9_SEED, index, i]), panels=panels)
            result, _ = run_component(component, inputs, n_permutations=_P9_B, seed=_P9_SEED + 1000 * index + i)
            statuses.append(result.status)
            if result.status != OK:
                continue
            failed += result.n_failed_draws
            for name in _P9_P_FIELDS:
                values[name].append(getattr(result, name))
        return {name: np.asarray(v) for name, v in values.items()}, statuses, failed

    def test_null_false_positive_rate_is_about_five_percent(self):
        """Each outcome uses its own datasets, so the three outcomes' rejections are
        independent and pool to 3N = 450 datasets per p-value.

        Under the null a rejection is Bernoulli(0.05) (see ``_P9_B``), so with N
        datasets the rate has SD sqrt(0.05 * 0.95 / N): 0.0178 for N = 150 and
        0.0103 for 450. Each per-outcome rate must be at most 0.05 + 3 SD = 0.103,
        and each pooled rate within 0.05 +/- 3 SD = [0.019, 0.081] (a false alarm
        chance of about 0.1-0.3% per bound). The fixed seeds make the run
        deterministic."""
        import math

        from scenarios.contrasts import OK

        outcomes = (
            ("current_residual", ("shot",)),
            ("any_touch", ("shot", "opportunity")),
            ("first_touch_hazard", ("shot", "opportunity", "person_second")),
        )
        rates, pooled = {}, {name: [] for name in _P9_P_FIELDS}
        for index, (measure, panels) in enumerate(outcomes):
            pvalues, statuses, failed = self._null_pvalues(index, measure, panels)
            with self.subTest(measure=measure):
                self.assertEqual(statuses.count(OK), _P9_N_NULL, msg=sorted(set(statuses)))
                self.assertEqual(failed, 0, msg="failed draws make the test conservative")
                bound = 0.05 + 3.0 * math.sqrt(0.05 * 0.95 / _P9_N_NULL)
                for name in _P9_P_FIELDS:
                    rate = float(np.mean(pvalues[name] <= 0.05))
                    rates[(measure, name)] = rate
                    pooled[name].append(pvalues[name] <= 0.05)
                    self.assertLessEqual(rate, bound, msg=f"{measure} {name}: rate {rate:.3f} > {bound:.3f}")
        n_pooled = len(outcomes) * _P9_N_NULL
        half_width = 3.0 * math.sqrt(0.05 * 0.95 / n_pooled)
        for name in _P9_P_FIELDS:
            rate = float(np.mean(np.concatenate(pooled[name])))
            with self.subTest(pooled=name):
                self.assertLessEqual(abs(rate - 0.05), half_width,
                                     msg=f"pooled {name}: rate {rate:.3f}; per outcome {rates}")

    def test_offset_and_hazard_fits_match_dense_reference(self):
        """``run_component``'s observed coefficient and cluster-robust SE equal the dense
        reference to 1e-8 for ``passes_per_open_second`` (poisson, log open-seconds
        offset, zero-open-seconds and unusable rows excluded) and for
        ``first_touch_hazard`` (binomial with ``time_bin`` factors)."""
        from scenarios.contrasts import OK, run_component
        from scenarios.spec import MEASURE_REGISTRY

        inputs = _p9_world(np.random.default_rng([_P9_SEED, 9]))
        for measure_name, panel in (("passes_per_open_second", "opportunity"), ("first_touch_hazard", "person_second")):
            with self.subTest(measure_name):
                measure = MEASURE_REGISTRY[measure_name]
                component = _p9_component(measure_name)
                # Two draws: the fewest that give status "ok"; only the observed fit is compared.
                result, _ = run_component(component, inputs, n_permutations=2, seed=1)
                self.assertEqual(result.status, OK)
                coefficient, se, n = _p9_dense_reference(inputs.frames[panel], inputs.shots, component, measure)
                self.assertEqual(result.n, n)
                if measure.offset is not None:
                    self.assertGreater(result.n_offset_excluded, 0)
                if measure_name == "first_touch_hazard":
                    self.assertIn("time_bin", measure.factors)
                    self.assertGreater(inputs.frames[panel]["time_bin"].nunique(), 5)
                self.assertLessEqual(abs(result.observed - coefficient), 1e-8 * max(1.0, abs(coefficient)),
                                     msg=f"{result.observed!r} vs {coefficient!r}")
                self.assertLessEqual(abs(result.observed_se - se), 1e-8 * max(1.0, se),
                                     msg=f"{result.observed_se!r} vs {se!r}")

    def test_planted_effects_are_detected(self):
        """A moderate-tier effect planted in the observed order: +2.5 ft on
        ``shot_defender_distance`` (gaussian, about 1.7 noise SD) and -2 on the
        first-touch log-odds per second, which lowers ``any_touch`` (binomial) and
        ``first_touch_hazard``. With B = 39 the smallest one-sided p is 1/40 = 0.025."""
        from scenarios.contrasts import OK, run_component

        inputs = _p9_world(np.random.default_rng([_P9_SEED, 10]), plant=2.5, hazard_shift=-2.0)
        for measure, direction in (("shot_defender_distance", "increase"), ("any_touch", "decrease"),
                                   ("first_touch_hazard", "decrease")):
            with self.subTest(measure):
                component = _p9_component(measure, direction=direction)
                result, _ = run_component(component, inputs, n_permutations=_P9_B, seed=_P9_SEED)
                self.assertEqual(result.status, OK)
                p_value = result.p_increase if direction == "increase" else result.p_decrease
                self.assertLessEqual(p_value, 0.05, msg=f"estimate {result.estimate:.3f}")
                if direction == "increase":
                    self.assertGreater(result.estimate, 0.0)
                else:
                    self.assertLess(result.estimate, 0.0)


# --------------------------------------------------------------------------
# Property 10 (decision-rule correctness)
# --------------------------------------------------------------------------
_P10_SEED = 4_610_010
_P10_ALPHA = 0.05
# Permutation count behind the consistent p-values: its floor 1/1001 is below
# 0.05/21, so every verdict is reachable.
_P10_B = 1000
# The design's direction table ("How each component is tested"), restated.
_P10_SUPPORT = {
    "increase": "p_increase",
    "decrease": "p_decrease",
    "no_change": "p_equivalence",
    "not_lower": "p_noninferiority",
    "not_higher": "p_nonsuperiority",
}
_P10_CONTRADICTION = {
    "increase": "p_decrease",
    "decrease": "p_increase",
    "no_change": "p_two_sided",
    "not_lower": "p_decrease",
    "not_higher": "p_increase",
}
_P10_SUPPORT_MUST_FAIL = frozenset({"no_change", "not_lower", "not_higher"})
_P10_P_FIELDS = ("p_increase", "p_decrease", "p_two_sided",
                 "p_equivalence", "p_noninferiority", "p_nonsuperiority")
_P10_INSUFFICIENT = ("insufficient_rows", "insufficient_null")
# The design's access-mechanism signatures: (access, off-ball pressure,
# passes per open second, access after lineup control).
_P10_SIGNATURES = {
    "restriction": ("decrease", "increase", "no_change", "stays"),
    "teammate_choice": ("decrease", "no_change", "decrease", "stays"),
    "fewer_opportunities": ("decrease", "no_change", "no_change", "shrinks_half"),
}
_P10_COLUMNS = ("access", "off_ball_pressure", "passes_per_open_second", "access_after_lineup")
_P10_DIRECTION_READINGS = ("increase", "decrease", "no_change", "unresolved")
_P10_LINEUP_READINGS = ("stays", "shrinks_half", "unresolved")


def _p10_holm(pvalues):
    """Holm restated: sort ascending, multiply the i-th smallest (1-based) of m by
    m - i + 1, take the running maximum and cap at 1. Returns a list in input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order, start=1):
        running = max(running, (m - rank + 1) * pvalues[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def _p10_arbitrary_p(rng):
    """Any value in [0, 1], unrelated to other p-values: exactly 0.05, 0, 1, or log-uniform."""
    r = rng.random()
    if r < 0.08:
        return 0.05
    if r < 0.11:
        return 1.0
    if r < 0.13:
        return 0.0
    return float(10.0 ** rng.uniform(-6.0, 0.0))


def _p10_consistent_pvalues(rng, u, s, m, b=_P10_B):
    """The six p-values of one component as a permutation null of ``b`` draws gives them.

    ``T_obs`` sits ``u`` null SDs above the null mean, so each draw is at least
    ``T_obs`` with probability ``sf(u)``; a few draws may tie with it (ties count
    on both sides). ``p_increase``/``p_decrease`` are the rank-based one-sided
    p-values, so their sum is at least ``1 + 1/(b + 1)``; ``p_two_sided`` follows
    ``make_miss.inference.summarize_null``; the margin p-values come from
    ``margin_pvalues(u s, s, m)``.
    """
    from scipy import stats
    from scenarios.contrasts import margin_pvalues

    ties = int(rng.integers(1, 4)) if rng.random() < 0.2 else 0
    rest = b - ties
    k_gt = int(rng.binomial(rest, float(stats.norm.sf(u))))
    k_ge, k_le = k_gt + ties, rest - k_gt + ties
    out = {
        "p_increase": (1 + k_ge) / (1 + b),
        "p_decrease": (1 + k_le) / (1 + b),
        "p_two_sided": (1 + min(2 * min(k_ge, k_le), b)) / (1 + b),
    }
    out.update(margin_pvalues(u * s, s, m))
    return out


def _p10_state(rng, direction, mode):
    """(u, s, m) of one component: u in null SDs, s the null SD, m the margin.

    ``support``: the prediction clearly holds. ``contradict``: the data clearly
    point the opposite way (outside the margin for no_change / not_lower /
    not_higher). ``inside``: a significant but precisely measured change well
    inside the margin (passes no_change / not_lower / not_higher while their
    contradiction p is tiny). ``random``: anything.
    """
    import math

    m = float(rng.choice([0.10, math.log(1.25)]))
    s = m * float(10.0 ** rng.uniform(-1.5, 0.5))
    sign = {"increase": 1.0, "decrease": -1.0, "not_lower": 1.0,
            "not_higher": -1.0}.get(direction, float(rng.choice([-1.0, 1.0])))
    big = float(rng.uniform(4.0, 8.0))
    directional = direction in ("increase", "decrease")
    if mode == "support":
        if directional:
            return sign * big, s, m
        return float(rng.uniform(-1.0, 1.0)), m / float(rng.uniform(5.0, 20.0)), m
    if mode == "contradict":
        return -sign * big, (s if directional else m * float(rng.uniform(0.5, 2.0))), m
    if mode == "inside" and not directional:
        return -sign * big, m / float(rng.uniform(40.0, 80.0)), m
    return float(rng.normal(0.0, 3.0)), s, m


def _p10_status(rng, rate=0.04):
    """"ok", or with probability ``rate`` one of the insufficient statuses."""
    return str(rng.choice(_P10_INSUFFICIENT)) if rng.random() < rate else "ok"


def _p10_consistent_rows(rng):
    """``{component id: (component, status, p-values)}`` for every pre-registered component,
    with mutually consistent p-values. Each scenario gets a mode so that supported,
    contradicted, inconclusive and the no-change / not-lower exceptions all occur."""
    from scenarios.spec import SCENARIOS

    component_modes = ["random", "support", "contradict", "inside"]
    rows = {}
    for scenario in SCENARIOS:
        mode = str(rng.choice(["random", "support", "support_inside", "contradict"],
                              p=[0.4, 0.25, 0.15, 0.2]))
        primaries = scenario.primary_components
        target = primaries[int(rng.integers(len(primaries)))].id
        for c in scenario.components:
            if not c.primary or mode == "random":
                cmode = str(rng.choice(component_modes))
            elif mode == "support":
                cmode = "support"
            elif mode == "support_inside":
                cmode = "inside" if c.direction in _P10_SUPPORT_MUST_FAIL and rng.random() < 0.7 else "support"
            else:
                cmode = "contradict" if c.id == target else str(rng.choice(component_modes))
            status = _p10_status(rng)
            pvalues = (_p10_consistent_pvalues(rng, *_p10_state(rng, c.direction, cmode))
                       if status == "ok" else {})
            rows[c.id] = (c, status, pvalues)
    return rows


def _p10_arbitrary_rows(rng):
    """Like ``_p10_consistent_rows`` but with arbitrary p-values, except that a set-level
    share of the p_increase / p_decrease pairs is kept consistent. In an adversarial scenario
    every primary support p is tiny and one increase/decrease primary component also gets
    a tiny contradiction p, which no real permutation null can produce."""
    from scenarios.spec import SCENARIOS

    floor = 1.0 + 1.0 / (_P10_B + 1)
    # Per set: how often an increase/decrease component gets an independent (possibly
    # inconsistent) p_increase / p_decrease pair, and how often a scenario is
    # adversarial. Rates of 0 leave sets that must decide without raising.
    free_rate = float(rng.choice([0.0, 0.1, 0.3, 1.0]))
    adversarial_rate = float(rng.choice([0.0, 0.35]))
    rows = {}
    for scenario in SCENARIOS:
        adversarial = rng.random() < adversarial_rate
        directional = [c.id for c in scenario.primary_components if c.direction in ("increase", "decrease")]
        target = directional[int(rng.integers(len(directional)))] if directional else None
        for c in scenario.components:
            status = _p10_status(rng)
            pvalues = {}
            if status == "ok":
                pvalues = {f: _p10_arbitrary_p(rng) for f in _P10_P_FIELDS}
                if rng.random() >= free_rate:
                    lead = pvalues["p_increase"]
                    pvalues["p_decrease"] = float(rng.uniform(min(1.0, max(0.0, floor - lead)), 1.0))
                    if rng.random() < 0.5:
                        pvalues["p_increase"], pvalues["p_decrease"] = pvalues["p_decrease"], lead
                if adversarial and c.primary:
                    pvalues[_P10_SUPPORT[c.direction]] = float(10.0 ** rng.uniform(-6.0, -3.0))
                    if c.id == target:
                        pvalues[_P10_CONTRADICTION[c.direction]] = float(10.0 ** rng.uniform(-6.0, -3.5))
            rows[c.id] = (c, status, pvalues)
    return rows


def _p10_results(rows):
    """``ContrastResult`` objects for the rows, with the component's descriptors filled in."""
    from scenarios.contrasts import ContrastResult

    return [ContrastResult(component=c.id, status=status, scenario=c.scenario, role=c.role,
                           primary=c.primary, measure=c.measure, comparison=c.comparison,
                           baseline=c.baseline, direction=c.direction, **pvalues)
            for c, status, pvalues in rows.values()]


def _p10_expected(rows):
    """Every decision from the design's definitions, without ``scenarios.verdict``.

    Returns (per-component dict, per-scenario dict, raises) where ``raises`` marks
    p-values for which some primary component would both pass and contradict
    (the inconsistency ``scenarios.verdict`` raises ``VerdictError`` on). A scenario
    both supported and contradicted gets verdict ``"both"``.
    """
    from scenarios.spec import SCENARIOS

    a = _P10_ALPHA
    comp = {}
    for cid, (c, status, p) in rows.items():
        ok = status == "ok"
        support = p[_P10_SUPPORT[c.direction]] if ok else 1.0
        contra = p[_P10_CONTRADICTION[c.direction]] if ok else 1.0
        comp[cid] = {"support_p": support, "contradiction_p": contra, "passes": ok and support <= a,
                     "insufficient": not ok, "exploratory": not c.primary}
    primary = [c for s in SCENARIOS for c in s.components if c.primary]
    for c, adjusted in zip(primary, _p10_holm([comp[c.id]["contradiction_p"] for c in primary])):
        e = comp[c.id]
        e["contradiction_p_holm"] = adjusted
        e["contradicts"] = adjusted <= a and (c.direction not in _P10_SUPPORT_MUST_FAIL or e["support_p"] > a)
    scenario_p = [max(comp[c.id]["support_p"] for c in s.primary_components) for s in SCENARIOS]
    verdicts = {}
    for s, p, adjusted in zip(SCENARIOS, scenario_p, _p10_holm(scenario_p)):
        contradicting = [c.id for c in s.primary_components if comp[c.id]["contradicts"]]
        supported, contradicted = adjusted <= a, bool(contradicting)
        verdict = ("both" if supported and contradicted else "supported" if supported
                   else "contradicted" if contradicted else "inconclusive")
        verdicts[s.id] = {
            "scenario_p": p, "scenario_p_holm": adjusted, "supported": supported,
            "contradicted": contradicted, "verdict": verdict,
            "n_primary": len(s.primary_components),
            "n_passing": sum(comp[c.id]["passes"] for c in s.primary_components),
            "n_contradicting": len(contradicting),
            "n_insufficient": sum(comp[c.id]["insufficient"] for c in s.primary_components),
            "contradicting_components": ",".join(contradicting),
        }
    raises = any(comp[c.id]["passes"] and comp[c.id]["contradicts"] for c in primary)
    return comp, verdicts, raises


def _p10_decide(results):
    """decide_component on every result, then both Holm families: (decisions, contradictions, verdicts)."""
    from scenarios.verdict import contradiction_decisions, decide_component, scenario_verdicts

    decisions = {r.component: decide_component(r) for r in results}
    contradictions = contradiction_decisions(decisions)
    return decisions, contradictions, scenario_verdicts(decisions, contradictions)


def _p10_reading(status, p_increase, p_decrease, p_two_sided):
    """A direction column's reading by the approved rule: up / down when that one-sided p
    is at most 0.05 (and the other is not), unchanged when the two-sided p is above
    0.05, otherwise (or when the contrast is not "ok") unresolved."""
    if status != "ok":
        return "unresolved"
    up, down = p_increase <= _P10_ALPHA, p_decrease <= _P10_ALPHA
    if up and not down:
        return "increase"
    if down and not up:
        return "decrease"
    if not up and not down and p_two_sided > _P10_ALPHA:
        return "no_change"
    return "unresolved"


def _p10_lineup_reading(without, with_):
    """Access after lineup control: shrinks_half when |with| <= 0.5 |without|, else stays;
    unresolved when either contrast is not "ok"."""
    if without.status != "ok" or with_.status != "ok":
        return "unresolved"
    return "shrinks_half" if abs(with_.estimate) <= 0.5 * abs(without.estimate) else "stays"


def _p10_signature_match(readings):
    """The mechanism whose signature equals all four readings, else mixed_or_unresolved."""
    matches = [name for name, signature in _P10_SIGNATURES.items() if tuple(readings) == signature]
    return matches[0] if matches else "mixed_or_unresolved"


def _p10_random_readings(rng):
    """Four column readings: half the time a signature with 0-2 columns changed at random."""
    options = [_P10_DIRECTION_READINGS] * 3 + [_P10_LINEUP_READINGS]
    if rng.random() < 0.5:
        readings = list(_P10_SIGNATURES[str(rng.choice(list(_P10_SIGNATURES)))])
        for column in rng.choice(4, size=int(rng.integers(0, 3)), replace=False):
            readings[column] = str(rng.choice(options[column]))
        return tuple(readings)
    return tuple(str(rng.choice(o)) for o in options)


def _p10_mechanism_results(rng, tier):
    """The diagnostic contrasts of ``tier`` (``mechanism_components``) as ``ContrastResult``
    objects whose p-values and estimates aim at random target readings, plus the
    touches-per-100 trigger contrast. Returns ``{key: ContrastResult}``."""
    from scenarios.contrasts import ContrastResult
    from scenarios.verdict import mechanism_components

    contrasts = mechanism_components(tier)
    targets = _p10_random_readings(rng)
    u_for = {"increase": lambda: float(rng.uniform(4.0, 8.0)),
             "decrease": lambda: -float(rng.uniform(4.0, 8.0)),
             "no_change": lambda: float(rng.uniform(-0.5, 0.5))}
    out = {}

    def make(key, status, estimate, pvalues):
        c = contrasts[key].component
        return ContrastResult(component=c.id, status=status, scenario=c.scenario, role=c.role,
                              measure=c.measure, comparison=c.comparison, baseline=c.baseline,
                              controls=",".join(contrasts[key].extra_controls),
                              estimate=estimate, **pvalues)

    for key, target in zip(("access", "off_ball_pressure", "passes_per_open_second", "touches_per_100_poss"),
                           targets[:3] + ("unresolved",)):
        status = _p10_status(rng, rate=0.07)
        if status != "ok":
            out[key] = make(key, status, float("nan"), {})
            continue
        u = u_for[target]() if target in u_for else float(rng.normal(0.0, 3.0))
        s, m = float(10.0 ** rng.uniform(-1.5, 0.0)), 0.2
        out[key] = make(key, status, u * s, _p10_consistent_pvalues(rng, u, s, m))
    status = _p10_status(rng, rate=0.07)
    if status != "ok":
        out["access_after_lineup"] = make("access_after_lineup", status, float("nan"), {})
    else:
        without = out["access"].estimate
        if not np.isfinite(without):
            without = float(rng.normal(0.0, 1.0))
        if targets[3] == "shrinks_half":
            ratio = float(rng.uniform(-0.45, 0.45))
        elif targets[3] == "stays":
            ratio = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.5))
        else:
            ratio = float(rng.choice([-1.0, 1.0]) * rng.choice([rng.uniform(0.0, 0.45), rng.uniform(0.55, 1.5)]))
        u = float(rng.normal(0.0, 3.0))
        out["access_after_lineup"] = make("access_after_lineup", status, without * ratio,
                                          _p10_consistent_pvalues(rng, u, 0.1, 0.2))
    return out


class TestDecisionRuleProperty(unittest.TestCase):
    """Property 10 (decision-rule correctness): on randomly injected p-values the
    margin p-values match their interval forms, the support and contradiction
    p-values follow the direction table, a component passes exactly when its
    support p is at most 0.05, Holm matches a restatement in both families (fixed
    sizes 6 and 21, insufficient primary components at p = 1, secondary
    components in neither), the no-change / not-lower / not-higher contradiction
    exceptions and the verdict rules hold, supported and contradicted never hold
    together, and the access-mechanism readings and attribution follow their
    definitions.


    Every loop is seeded (``_P10_SEED``) and draws at least 200 random p-value sets.
    "Consistent" p-values are what a permutation null of B = 1000 draws can give
    (``p_increase + p_decrease >= 1 + 1/(B + 1)``, margin p-values from one d and
    s); "arbitrary" ones are any values in [0, 1].
    """

    def _assert_pipeline(self, expected, decisions, contradictions, verdicts, where):
        """decide_component, contradiction_decisions and scenario_verdicts against ``_p10_expected``."""
        comp, exp_verdicts, _ = expected
        for cid, e in comp.items():
            d = decisions[cid]
            for key in ("support_p", "contradiction_p", "passes", "insufficient", "exploratory"):
                self.assertEqual(getattr(d, key), e[key], msg=f"{where}: {cid} {key}")
            if e["exploratory"]:
                self.assertNotIn(cid, contradictions, msg=f"{where}: secondary {cid} in the family")
            else:
                c = contradictions[cid]
                self.assertEqual(c.contradiction_p, e["contradiction_p"], msg=f"{where}: {cid}")
                self.assertEqual(c.contradiction_p_holm, e["contradiction_p_holm"], msg=f"{where}: {cid}")
                self.assertEqual(c.contradicts, e["contradicts"], msg=f"{where}: {cid} contradicts")
        self.assertEqual(list(verdicts), list(exp_verdicts), msg=where)
        for sid, e in exp_verdicts.items():
            v = verdicts[sid]
            for key, value in e.items():
                self.assertEqual(getattr(v, key), value, msg=f"{where}: scenario {sid} {key}")
            self.assertFalse(v.supported and v.contradicted, msg=f"{where}: scenario {sid}")

    def test_margin_pvalues_match_their_intervals(self):
        """p_equivalence <= 0.05 iff d +/- z s lies in (-m, m); p_noninferiority <= 0.05
        iff d - z s > -m; p_nonsuperiority <= 0.05 iff d + z s < m; z = Phi^-1(0.95).
        Points within 1e-9 of a boundary are skipped. null_statistics reports the
        same bound and one-sided p-values whose sum is at least (B + 2)/(B + 1)."""
        from scipy import stats
        from scenarios.contrasts import Z_ONE_SIDED_95, margin_pvalues, null_statistics

        z = float(stats.norm.ppf(0.95))
        self.assertEqual(Z_ONE_SIDED_95, z)
        rng = np.random.default_rng([_P10_SEED, 1])
        checked, outcomes = 0, set()
        for i in range(3000):
            m = float(10.0 ** rng.uniform(-2.0, 0.5))
            s = 0.0 if rng.random() < 0.02 else m * float(10.0 ** rng.uniform(-2.0, 1.0))
            if rng.random() < 0.5:
                d = float(rng.uniform(-3.0, 3.0)) * m
            else:  # near one of the four interval ends
                d = float(rng.choice([-1.0, 1.0]) * m + rng.choice([-1.0, 1.0]) * z * s
                          + rng.normal(0.0, 0.05 * max(s, m)))
            lower, upper = d - z * s, d + z * s
            if min(abs(lower + m), abs(upper - m)) < 1e-9:
                continue
            p = margin_pvalues(d, s, m)
            where = f"draw {i}: d={d!r} s={s!r} m={m!r} p={p}"
            self.assertEqual(p["p_noninferiority"] <= 0.05, lower > -m, msg=where)
            self.assertEqual(p["p_nonsuperiority"] <= 0.05, upper < m, msg=where)
            self.assertEqual(p["p_equivalence"] <= 0.05, -m < lower and upper < m, msg=where)
            self.assertEqual(p["p_equivalence"], max(p["p_noninferiority"], p["p_nonsuperiority"]), msg=where)
            outcomes.add((lower > -m, upper < m))
            checked += 1
        self.assertGreaterEqual(checked, 2500)
        self.assertEqual(len(outcomes), 4, msg=f"interval cases seen: {outcomes}")

        for i in range(200):
            b = int(rng.integers(20, 80))
            draws = np.round(rng.normal(0.0, 1.0, b), int(rng.integers(0, 3)))
            observed = float(draws[0] if rng.random() < 0.2 else rng.normal(0.0, 2.0))
            margin = float(10.0 ** rng.uniform(-1.5, 0.5))
            out = null_statistics(observed, draws, margin)
            where = f"null draw {i}: B={b} observed={observed!r} margin={margin!r}"
            self.assertGreaterEqual(out["p_increase"] + out["p_decrease"], (b + 2) / (b + 1) - 1e-12, msg=where)
            self.assertEqual(out["noninf_bound"], out["estimate"] - z * out["null_sd"], msg=where)
            if abs(out["noninf_bound"] + margin) >= 1e-9:
                self.assertEqual(out["p_noninferiority"] <= 0.05, out["noninf_bound"] > -margin, msg=where)

    def test_direction_maps_and_pass_rule(self):
        """For every pre-registered component and random arbitrary p-values,
        decide_component's support and contradiction p are the direction table's,
        it passes exactly when support p <= 0.05, an insufficient status gives both
        p = 1 and no pass, and secondary components are exploratory. results_table
        rows decide the same as ContrastResult objects."""
        from scenarios.contrasts import results_table
        from scenarios.spec import COMPONENTS
        from scenarios.verdict import ALPHA, CONTRADICTION_P, SUPPORT_MUST_FAIL, SUPPORT_P, decide_component

        self.assertEqual(ALPHA, _P10_ALPHA)
        self.assertEqual(dict(SUPPORT_P), _P10_SUPPORT)
        self.assertEqual(dict(CONTRADICTION_P), _P10_CONTRADICTION)
        self.assertEqual(set(SUPPORT_MUST_FAIL), set(_P10_SUPPORT_MUST_FAIL))
        rng = np.random.default_rng([_P10_SEED, 2])
        at_alpha = 0
        for i in range(200):
            rows = {}
            for c in COMPONENTS:
                status = _p10_status(rng, rate=0.15)
                rows[c.id] = (c, status, {f: _p10_arbitrary_p(rng) for f in _P10_P_FIELDS} if status == "ok" else {})
            results = _p10_results(rows)
            comp, _, _ = _p10_expected(rows)
            for r in results:
                c, status, p = rows[r.component]
                d = decide_component(r)
                e = comp[c.id]
                where = f"set {i}: {c.id} ({c.direction}, {status}) {p}"
                self.assertEqual((d.component, d.scenario, d.direction, d.primary),
                                 (c.id, c.scenario, c.direction, c.primary), msg=where)
                self.assertEqual(d.status, status, msg=where)
                self.assertEqual(d.support_p, e["support_p"], msg=where)
                self.assertEqual(d.contradiction_p, e["contradiction_p"], msg=where)
                self.assertEqual(d.passes, status == "ok" and e["support_p"] <= 0.05, msg=where)
                self.assertEqual(d.insufficient, status != "ok", msg=where)
                self.assertEqual(d.exploratory, not c.primary, msg=where)
                if status != "ok":
                    self.assertEqual((d.support_p, d.contradiction_p, d.passes), (1.0, 1.0, False), msg=where)
                elif e["support_p"] == 0.05:
                    self.assertTrue(d.passes, msg=where)
                    at_alpha += 1
            if i % 20 == 0:
                for (_, row), r in zip(results_table(results).iterrows(), results):
                    self.assertEqual(decide_component(row), decide_component(r), msg=f"set {i}: {r.component}")
        self.assertGreater(at_alpha, 0)

    def test_holm_matches_restatement(self):
        """holm equals the sort / multiply by m - i + 1 / running max / cap restatement
        for sequences and mappings (ties, 0, 1 and exactly 0.05 included); the
        adjusted values are non-decreasing in the sorted order, never below the raw
        p and at most 1."""
        from scenarios.verdict import holm

        rng = np.random.default_rng([_P10_SEED, 3])
        for i in range(400):
            n = int(rng.integers(0, 31))
            values = [_p10_arbitrary_p(rng) for _ in range(n)]
            if rng.random() < 0.3:
                values = [round(v, 2) for v in values]
            expected = _p10_holm(values)
            got = holm(values)
            where = f"set {i}: {values}"
            self.assertEqual([float(v) for v in got], expected, msg=where)
            ordered = sorted(range(n), key=lambda k: values[k])
            for k in range(n):
                self.assertGreaterEqual(got[k], values[k], msg=where)
                self.assertLessEqual(got[k], 1.0, msg=where)
            for k_prev, k_next in zip(ordered, ordered[1:]):
                self.assertLessEqual(got[k_prev], got[k_next], msg=where)
            keys = [f"k{k}" for k in rng.permutation(n)]
            mapped = holm(dict(zip(keys, values)))
            self.assertEqual(list(mapped), keys, msg=where)
            self.assertEqual([mapped[k] for k in keys], expected, msg=where)

    def test_families_have_fixed_sizes_and_ignore_secondary_components(self):
        """With 1-4 primary components forced insufficient, the contradiction family
        still holds all 21 primary components and the scenario family all 6, the
        insufficient ones at p = 1; re-randomizing (or dropping) the secondary
        components' p-values and statuses changes no family value or verdict; a
        family of the wrong size raises."""
        from scenarios.spec import SCENARIOS
        from scenarios.verdict import contradiction_decisions, scenario_verdicts

        primary_ids = [c.id for s in SCENARIOS for c in s.primary_components]
        secondary = [c for s in SCENARIOS for c in s.secondary_components]
        self.assertEqual(len(primary_ids), 21)
        self.assertEqual(len(SCENARIOS), 6)
        self.assertGreater(len(secondary), 0)
        rng = np.random.default_rng([_P10_SEED, 4])
        for i in range(200):
            rows = _p10_consistent_rows(rng)
            for cid in rng.choice(primary_ids, size=int(rng.integers(1, 5)), replace=False):
                rows[cid] = (rows[cid][0], str(rng.choice(_P10_INSUFFICIENT)), {})
            expected = _p10_expected(rows)
            decisions, contradictions, verdicts = _p10_decide(_p10_results(rows))
            where = f"set {i}"
            self._assert_pipeline(expected, decisions, contradictions, verdicts, where)
            self.assertEqual(sorted(contradictions), sorted(primary_ids), msg=where)
            self.assertEqual(list(verdicts), [s.id for s in SCENARIOS], msg=where)
            for s in SCENARIOS:
                for c in s.primary_components:
                    if rows[c.id][1] != "ok":
                        self.assertEqual(contradictions[c.id].contradiction_p, 1.0, msg=where)
                        self.assertEqual(decisions[c.id].support_p, 1.0, msg=where)
                        self.assertEqual(verdicts[s.id].scenario_p, 1.0, msg=where)
                        self.assertFalse(verdicts[s.id].supported, msg=where)

            changed = dict(rows)
            for c in secondary:
                status = _p10_status(rng, rate=0.3)
                changed[c.id] = (c, status, {f: _p10_arbitrary_p(rng) for f in _P10_P_FIELDS}
                                 if status == "ok" else {})
            _, contradictions2, verdicts2 = _p10_decide(_p10_results(changed))
            self.assertEqual(contradictions2, contradictions, msg=where)
            self.assertEqual(verdicts2, verdicts, msg=where)
            primaries_only = {cid: d for cid, d in decisions.items() if d.primary}
            self.assertEqual(contradiction_decisions(primaries_only), contradictions, msg=where)
            self.assertEqual(scenario_verdicts(primaries_only, contradictions), verdicts, msg=where)

            if i == 0:
                with self.assertRaises(ValueError):
                    contradiction_decisions(decisions, family_size=20)
                dropped = {cid: d for cid, d in decisions.items() if cid != primary_ids[0]}
                with self.assertRaises(ValueError):
                    contradiction_decisions(dropped)
                with self.assertRaises(ValueError):
                    scenario_verdicts(decisions, contradictions, family_size=5)
                with self.assertRaises(ValueError):
                    scenario_verdicts(decisions, contradictions, SCENARIOS[:5])

    def test_contradiction_exceptions(self):
        """For random families of 1-30 primary decisions over all five directions, a
        component contradicts exactly when its Holm-adjusted contradiction p <= 0.05
        and, for no_change / not_lower / not_higher, its support p > 0.05; increase and
        decrease pairs are consistent (sum >= 1 + 1/(B + 1)) and never raise; secondary
        decisions are ignored."""
        from scenarios.verdict import ComponentDecision, contradiction_decisions

        rng = np.random.default_rng([_P10_SEED, 5])
        directions = list(_P10_SUPPORT)
        floor = 1.0 + 1.0 / (_P10_B + 1)
        blocked = {d: 0 for d in _P10_SUPPORT_MUST_FAIL}
        contradicted = {d: 0 for d in directions}
        for i in range(300):
            n = int(rng.integers(1, 31))
            decisions = []
            for k in range(n + int(rng.integers(0, 4))):
                direction = directions[int(rng.integers(5))]
                insufficient = rng.random() < 0.05
                if insufficient:
                    support = contra = 1.0
                elif direction in ("increase", "decrease"):
                    lead = _p10_arbitrary_p(rng)
                    other = float(rng.uniform(min(1.0, max(0.0, floor - lead)), 1.0))
                    support, contra = (lead, other) if rng.random() < 0.5 else (other, lead)
                else:
                    support, contra = _p10_arbitrary_p(rng), _p10_arbitrary_p(rng)
                primary = k < n
                decisions.append(ComponentDecision(
                    component=f"X.c{k}", scenario="X", direction=direction, primary=primary,
                    exploratory=not primary, insufficient=insufficient,
                    status="insufficient_rows" if insufficient else "ok",
                    support_p=support, contradiction_p=contra,
                    passes=(not insufficient) and support <= _P10_ALPHA))
            primaries = [d for d in decisions if d.primary]
            out = contradiction_decisions(decisions, family_size=n)
            self.assertEqual(list(out), [d.component for d in primaries])
            for d, adjusted in zip(primaries, _p10_holm([d.contradiction_p for d in primaries])):
                where = f"family {i}: {d}"
                expected = adjusted <= _P10_ALPHA and (d.direction not in _P10_SUPPORT_MUST_FAIL
                                                       or d.support_p > _P10_ALPHA)
                self.assertEqual(out[d.component].contradiction_p_holm, adjusted, msg=where)
                self.assertEqual(out[d.component].contradicts, expected, msg=where)
                if expected:
                    contradicted[d.direction] += 1
                elif adjusted <= _P10_ALPHA and d.direction in _P10_SUPPORT_MUST_FAIL:
                    blocked[d.direction] += 1
        self.assertTrue(all(blocked.values()), msg=f"exception applied: {blocked}")
        self.assertTrue(all(contradicted.values()), msg=f"contradictions: {contradicted}")

    def test_verdict_rules_on_consistent_pvalues(self):
        """Consistent p-values for all 26 components: every decision, both Holm
        families and every verdict match the definitions (scenario p = largest
        primary support p; supported iff Holm-adjusted scenario p <= 0.05;
        contradicted iff a primary component contradicts; inconclusive otherwise),
        nothing raises, and supported and contradicted never hold together.
        ``evaluate`` on the results_table gives the same tables."""
        from scenarios.contrasts import results_table
        from scenarios.verdict import evaluate

        rng = np.random.default_rng([_P10_SEED, 6])
        floor = 1.0 + 1.0 / (_P10_B + 1)
        seen = {"supported": 0, "contradicted": 0, "inconclusive": 0}
        exceptions, insufficient = 0, 0
        for i in range(300):
            rows = _p10_consistent_rows(rng)
            for c, status, p in rows.values():
                if status == "ok":
                    self.assertGreaterEqual(p["p_increase"] + p["p_decrease"], floor - 1e-12)
            expected = _p10_expected(rows)
            comp, exp_verdicts, raises = expected
            where = f"set {i}"
            self.assertFalse(raises, msg=f"{where}: consistent p-values make a component pass and contradict")
            results = _p10_results(rows)
            decisions, contradictions, verdicts = _p10_decide(results)
            self._assert_pipeline(expected, decisions, contradictions, verdicts, where)
            for sid, v in verdicts.items():
                seen[v.verdict] += 1
                if v.supported:
                    self.assertTrue(all(decisions[c.id].passes for c, _, _ in rows.values()
                                        if c.scenario == sid and c.primary),
                                    msg=f"{where}: {sid} supported with a failing primary component")
            for cid, e in comp.items():
                c = rows[cid][0]
                if c.primary and e["insufficient"]:
                    insufficient += 1
                if (c.primary and c.direction in _P10_SUPPORT_MUST_FAIL
                        and e["contradiction_p_holm"] <= _P10_ALPHA and e["support_p"] <= _P10_ALPHA):
                    exceptions += 1
                    self.assertFalse(contradictions[cid].contradicts, msg=f"{where}: {cid}")
            if i % 10 == 0:
                out = evaluate(results_table(results))
                table = out.scenario_table.set_index("scenario_id")
                for sid, e in exp_verdicts.items():
                    for key in ("scenario_p", "scenario_p_holm", "verdict", "supported", "contradicted"):
                        self.assertEqual(table.loc[sid, key], e[key], msg=f"{where}: table {sid} {key}")
                components = out.component_table.set_index("component")
                for cid, e in comp.items():
                    row = components.loc[cid]
                    for key in ("support_p", "contradiction_p", "passes", "exploratory", "insufficient"):
                        self.assertEqual(row[key], e[key], msg=f"{where}: table {cid} {key}")
                    if e["exploratory"]:
                        self.assertTrue(np.isnan(row["contradiction_p_holm"]), msg=f"{where}: {cid}")
                        self.assertTrue(pd.isna(row["contradicts"]), msg=f"{where}: {cid}")
                    else:
                        self.assertEqual(row["contradiction_p_holm"], e["contradiction_p_holm"], msg=f"{where}: {cid}")
                        self.assertEqual(bool(row["contradicts"]), e["contradicts"], msg=f"{where}: {cid}")
        self.assertTrue(all(seen.values()), msg=f"verdicts seen: {seen}")
        self.assertGreater(exceptions, 0)
        self.assertGreater(insufficient, 0)

    def test_inconsistent_pvalues_raise_exactly_when_a_component_passes_and_contradicts(self):
        """Arbitrary p-values, adversarially chosen so that a scenario's primary
        components all pass while an increase/decrease primary component also has
        a tiny contradiction p: VerdictError is raised exactly when some primary
        component would both pass and contradict (which needs p_increase and
        p_decrease both <= 0.05, impossible for permutation p-values), and that
        covers every set where a scenario would be both supported and contradicted.
        Every other set decides as defined, with no scenario both supported and
        contradicted."""
        from scenarios.contrasts import results_table
        from scenarios.verdict import VerdictError, evaluate

        rng = np.random.default_rng([_P10_SEED, 7])
        floor = 1.0 + 1.0 / (_P10_B + 1)
        counts = {"raise": 0, "both": 0, "decided": 0}
        for i in range(400):
            rows = _p10_arbitrary_rows(rng)
            expected = _p10_expected(rows)
            comp, exp_verdicts, raises = expected
            where = f"set {i}"
            both = any(v["verdict"] == "both" for v in exp_verdicts.values())
            if both:
                counts["both"] += 1
                self.assertTrue(raises, msg=f"{where}: supported and contradicted without a passing contradiction")
            results = _p10_results(rows)
            if raises:
                counts["raise"] += 1
                for cid, e in comp.items():
                    if e["passes"] and e.get("contradicts"):
                        c, _, p = rows[cid]
                        self.assertIn(c.direction, ("increase", "decrease"), msg=f"{where}: {cid}")
                        self.assertLess(p["p_increase"] + p["p_decrease"], floor, msg=f"{where}: {cid}")
                with self.assertRaises(VerdictError, msg=where):
                    _p10_decide(results)
                if counts["raise"] % 10 == 1:
                    with self.assertRaises(VerdictError, msg=where):
                        evaluate(results_table(results))
            else:
                counts["decided"] += 1
                decisions, contradictions, verdicts = _p10_decide(results)
                self._assert_pipeline(expected, decisions, contradictions, verdicts, where)
        self.assertTrue(all(counts.values()), msg=f"cases seen: {counts}")

    def test_classify_direction_follows_the_reading_rule(self):
        """Direction columns: decrease / increase when that one-sided p <= 0.05,
        no_change when the two-sided p > 0.05, otherwise (or not "ok") unresolved,
        for consistent and arbitrary p-values, as ContrastResult or mapping rows."""
        from dataclasses import asdict
        from scenarios.contrasts import ContrastResult
        from scenarios.spec import MECHANISM_COLUMN_PVALUES, MECHANISM_UNCHANGED_RULE
        from scenarios.verdict import classify_direction

        self.assertEqual(MECHANISM_UNCHANGED_RULE, "not_significant")
        self.assertEqual(dict(MECHANISM_COLUMN_PVALUES),
                         {"increase": "p_increase", "decrease": "p_decrease", "no_change": "p_two_sided"})
        rng = np.random.default_rng([_P10_SEED, 8])
        seen = {r: 0 for r in _P10_DIRECTION_READINGS}
        for i in range(600):
            status = _p10_status(rng, rate=0.1)
            p = {}
            if status == "ok":
                if rng.random() < 0.5:
                    u = float(rng.choice([rng.normal(0.0, 2.0), rng.uniform(-8.0, 8.0)]))
                    p = _p10_consistent_pvalues(rng, u, 0.1, 0.2)
                else:
                    p = {f: _p10_arbitrary_p(rng) for f in _P10_P_FIELDS}
            result = ContrastResult(component="mechanism.any_touch.far_vs_reference", status=status, **p)
            expected = _p10_reading(status, *(p.get(f, float("nan")) for f in
                                              ("p_increase", "p_decrease", "p_two_sided")))
            self.assertEqual(classify_direction(result), expected, msg=f"draw {i}: {status} {p}")
            self.assertEqual(classify_direction(asdict(result)), expected, msg=f"draw {i}: mapping")
            seen[expected] += 1
        self.assertTrue(all(seen.values()), msg=f"readings seen: {seen}")

    def test_classify_lineup_follows_the_half_boundary(self):
        """shrinks_half exactly when |with control| <= 0.5 |without| (exactly half
        shrinks; 0 vs 0 shrinks), stays otherwise, unresolved when either contrast
        is not "ok"; an "ok" contrast without a finite estimate raises."""
        from scenarios.contrasts import ContrastResult
        from scenarios.verdict import classify_lineup

        rng = np.random.default_rng([_P10_SEED, 9])
        seen = {r: 0 for r in _P10_LINEUP_READINGS}
        for i in range(600):
            without = float(rng.normal(0.0, 1.0) * 10.0 ** rng.uniform(-3.0, 1.0))
            kind = rng.random()
            if kind < 0.1:
                with_ = float(rng.choice([-0.5, 0.5])) * without
            elif kind < 0.15:
                without = 0.0
                with_ = float(rng.choice([0.0, rng.normal()]))
            else:
                with_ = without * float(rng.uniform(-2.0, 2.0))
                if abs(abs(with_) - 0.5 * abs(without)) < 1e-9:
                    continue
            a = ContrastResult(component="a", status=_p10_status(rng, rate=0.1), estimate=without)
            b = ContrastResult(component="b", status=_p10_status(rng, rate=0.1), estimate=with_)
            expected = _p10_lineup_reading(a, b)
            if kind < 0.1 and expected != "unresolved":
                self.assertEqual(expected, "shrinks_half")
            self.assertEqual(classify_lineup(a, b), expected,
                             msg=f"draw {i}: without={without!r} with={with_!r} {a.status}/{b.status}")
            seen[expected] += 1
        self.assertTrue(all(seen.values()), msg=f"readings seen: {seen}")
        with self.assertRaises(ValueError):
            classify_lineup(ContrastResult(component="a", status="ok", estimate=0.3),
                            ContrastResult(component="b", status="ok"))

    def test_attribute_mechanism_needs_all_four_columns(self):
        """A mechanism is attributed exactly when all four readings equal its
        signature (restated from the design), else mixed_or_unresolved, whether
        readings are given as strings or mappings; an unknown reading raises."""
        from scenarios.spec import MECHANISMS
        from scenarios.verdict import attribute_mechanism

        self.assertEqual({s.mechanism: tuple(getattr(s, c) for c in _P10_COLUMNS) for s in MECHANISMS},
                         _P10_SIGNATURES)
        rng = np.random.default_rng([_P10_SEED, 10])
        seen = {name: 0 for name in list(_P10_SIGNATURES) + ["mixed_or_unresolved"]}
        for i in range(600):
            readings = _p10_random_readings(rng)
            expected = _p10_signature_match(readings)
            columns = dict(zip(_P10_COLUMNS, readings))
            if rng.random() < 0.3:
                columns = {k: {"reading": v} for k, v in columns.items()}
            self.assertEqual(attribute_mechanism(columns), expected, msg=f"draw {i}: {readings}")
            seen[expected] += 1
        self.assertTrue(all(seen.values()), msg=f"attributions seen: {seen}")
        with self.assertRaises(ValueError):
            attribute_mechanism(dict(zip(_P10_COLUMNS, ("decrease", "increase", "no_change", "up"))))

    def test_mechanism_diagnostic_follows_trigger_readings_and_signatures(self):
        """Random diagnostic contrasts for both tiers: mechanism_trigger and the
        table's ``triggered`` hold exactly when any_touch or touches_per_100_poss is
        "ok" with two-sided p <= 0.05; every column reading follows the rules; the
        mechanism is the signature match when triggered, else not_triggered."""
        from scenarios.verdict import mechanism_diagnostic_table, mechanism_trigger

        rng = np.random.default_rng([_P10_SEED, 11])
        seen = {name: 0 for name in list(_P10_SIGNATURES) + ["mixed_or_unresolved", "not_triggered"]}
        for i in range(200):
            by_tier = {tier: _p10_mechanism_results(rng, tier) for tier in ("moderate", "far")}
            results = [r for tier_results in by_tier.values() for r in tier_results.values()]
            table = mechanism_diagnostic_table(results).set_index("tier")
            for tier, r in by_tier.items():
                where = f"draw {i} {tier}"
                triggered = any(r[k].status == "ok" and r[k].p_two_sided <= _P10_ALPHA
                                for k in ("access", "touches_per_100_poss"))
                readings = tuple(_p10_reading(r[k].status, r[k].p_increase, r[k].p_decrease, r[k].p_two_sided)
                                 for k in _P10_COLUMNS[:3])
                readings += (_p10_lineup_reading(r["access"], r["access_after_lineup"]),)
                expected = _p10_signature_match(readings) if triggered else "not_triggered"
                self.assertEqual(mechanism_trigger(results, tier), triggered, msg=where)
                self.assertEqual(bool(table.loc[tier, "triggered"]), triggered, msg=where)
                for column, reading in zip(_P10_COLUMNS, readings):
                    self.assertEqual(table.loc[tier, f"{column}_reading"], reading, msg=f"{where}: {column}")
                self.assertEqual(table.loc[tier, "mechanism"], expected, msg=f"{where}: {readings}")
                seen[expected] += 1
        self.assertTrue(all(seen.values()), msg=f"mechanisms seen: {seen}")


if __name__ == "__main__":
    unittest.main()

"""Robustness: Shot-selection stage selection models with permutation restricted within player-game-HALF
(keeps coarse within-game drift in shot type / difficulty out of the null)."""
import sys, types
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [os.path.join(ROOT, 'src'), ROOT]
import numpy as np, pandas as pd
from selection import shot_selection as s48
shots = s48.load_shot_table(None)
events = s48.load_game_events(shots.frame["gameId"].unique().tolist(), s48.MATCHES_DIR)
panel, _ = s48.build_shot_selection_panel(shots, events, "q")
half = (pd.to_numeric(shots.frame["period"], errors="coerce").to_numpy() >= 3).astype(int)
blocks = []
for ix in shots.groups:
    for h in (0, 1):
        b = ix[half[ix] == h]
        if len(b) > 1: blocks.append(b)
def draw(self, rng):
    perm = np.arange(self.n)
    for b in blocks: perm[b] = rng.permutation(b)
    return perm
shots.draw = types.MethodType(draw, shots)
est, _ = s48.run_shot_selection_inference(panel, shots, int(sys.argv[1]), 4848, "q")
print(est[["model","n_rows","bias_corrected_estimate","ratio_per_sd","ratio_ci95_low","ratio_ci95_high","p_value_permutation","p_value_two_sided","n_permutations"]].to_string())

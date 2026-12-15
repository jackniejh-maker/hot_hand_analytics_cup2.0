"""Permutation stage shot-level models with permutation restricted within player-game-half."""
import sys
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [os.path.join(ROOT, 'src'), ROOT]
import numpy as np, pandas as pd
from permutation import permutation as P
from permutation.analysis import prepare_permutation_data, run_shot_conditioned_models
orig_init = P.ShotTable.__init__
def init(self, df):
    orig_init(self, df)
    half = (pd.to_numeric(self.frame["period"], errors="coerce").to_numpy() >= 3).astype(int)
    self._blocks = [b for ix in self.groups for h in (0,1) for b in [ix[half[ix]==h]] if len(b)>1]
def draw(self, rng):
    perm = np.arange(self.n)
    for b in self._blocks: perm[b] = rng.permutation(b)
    return perm
P.ShotTable.__init__ = init; P.ShotTable.draw = draw
prep = prepare_permutation_data(pd.read_csv(os.path.join(ROOT, "output/hotness", "stage4_hotness_dataset.csv")))
est, cov, _ = run_shot_conditioned_models(prep, n_permutations=int(sys.argv[1]), seed=4545)
pd.set_option("display.width", 250)
cols = ["outcome","specification","exposure","n","bias_corrected_statistic","p_value_permutation","p_value_bh"]
print(est[est.outcome.isin(["distance","closestDefDist"])][cols].to_string())
print("n p<0.05:", (est.p_value_permutation<0.05).sum(), "of", len(est))
print(est.sort_values("p_value_permutation")[cols].head(10).to_string())

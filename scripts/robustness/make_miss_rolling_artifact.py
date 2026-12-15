"""Check: is the make-vs-miss stage rolling adjusted-residual signal an artifact of permuting outcomes with p_hat held fixed?
(1) synthetic null: y ~ Bern(p_hat) independently; outcome-only permutation rank p for rolling adjusted slopes -> false-positive rate.
(2) parametric null: distribution of the observed statistic itself under y~Bern(p_hat); where does the real observed fall?
(3) whole-shot permutation (shuffle (y, p_hat) together within player-game): rank p of observed."""
import sys, copy, json
import os; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [os.path.join(ROOT, 'src'), ROOT]
import numpy as np
from make_miss.data import load_hotness_dataset, build_permutation_data
from make_miss.permute import generate_permutations, compute_rolling_secondary_stats
KEYS = ["prior3_slope_adj","prior5_slope_adj","prior7_slope_adj","ewma_slope_adj","prior3_slope_raw","prior7_slope_raw"]
def rankp(obs, null):
    null = null[~np.isnan(null)]; B=len(null)
    p = 2*min(np.mean(null<=obs), np.mean(null>=obs)); return (1+min(p,1)*B)/(1+B)
pd_ = build_permutation_data(load_hotness_dataset())
obs = {k: float(v[0]) for k,v in compute_rolling_secondary_stats(pd_.y[None,:], pd_).items() if k in KEYS}
print("observed", obs)
fill = np.where(pd_.valid_phat, pd_.phat, np.nanmean(pd_.phat))
rng = np.random.default_rng(5)
R, B = int(sys.argv[1]), int(sys.argv[2])
fp = {k: [] for k in KEYS}; par = {k: [] for k in KEYS}
for r in range(R):
    s = copy.copy(pd_); s.y = (rng.random(pd_.n) < fill).astype(float)
    st = compute_rolling_secondary_stats(generate_permutations(s, B, rng), s)
    for k in KEYS:
        fp[k].append(rankp(st[k][0], st[k][1:])); par[k].append(st[k][0])
out = {}
for k in KEYS:
    a=np.array(par[k]); out[k] = dict(observed=obs[k], synthetic_FPR_at_05=float(np.mean(np.array(fp[k])<0.05)),
        parametric_null_mean=float(a.mean()), parametric_null_sd=float(a.std(ddof=1)), parametric_p=rankp(obs[k], a))
# (3) whole-shot permutation: permute y and phat jointly
B3 = 2000; s = copy.copy(pd_)
idx = np.arange(pd_.n); ys=[]; null3={k:[] for k in KEYS}
for b in range(B3):
    perm = idx.copy()
    for gs, gn in zip(pd_.group_start, pd_.group_size):
        if gn>1: perm[gs:gs+gn] = gs + rng.permutation(gn)
    s.y = pd_.y[perm]; s.phat = pd_.phat[perm]; s.valid_phat = pd_.valid_phat[perm]
    st = compute_rolling_secondary_stats(s.y[None,:], s)
    for k in KEYS: null3[k].append(st[k][0])
for k in KEYS:
    a=np.array(null3[k]); out[k].update(wholeshot_null_mean=float(np.nanmean(a)), wholeshot_p=rankp(obs[k], a))
print(json.dumps(out, indent=1))

"""Paired bootstrap over held-out claims for the fact-check runs. One resample of claim indices is shared
by every language AND every model (all runs use the same 285 held-out claims), so the across-model mean
has an honest interval. Columns: gap before, gain of the paper's method (fc_), gain of the cv variant
(fcv2cv_) where it exists, and cv - paper. 2,000 resamples."""
import os, numpy as np
from sklearn.metrics import roc_auc_score as A
MS = ['llama3b', 'mistral7b', 'gemma9b', 'mistral24b', 'gemma27b', 'qwen32b', 'llama70b', 'deepseek67b']
Z = {m: np.load(f'results/scores_fc_{m}.npz') for m in MS if os.path.exists(f'results/scores_fc_{m}.npz')}
V = {m: np.load(f'results/scores_fcv2cv_{m}.npz') for m in Z
     if os.path.exists(f'results/scores_fcv2cv_{m}.npz') and 'd3_te_de' in np.load(f'results/scores_fcv2cv_{m}.npz').files}
Z = {m: z for m, z in Z.items() if 'd3_te_de' in z.files}
z0 = next(iter(Z.values())); te = z0['te']; y = z0['y'][te]; n = len(te)
for z in list(Z.values()) + list(V.values()):
    assert (z['te'] == te).all()
NE = ['de', 'ar', 'zh', 'ru']


def stats(ix):
    yy = y[ix]; out = {}
    for m, z in Z.items():
        en = A(yy, z['base_te_en'][ix]); b = np.mean([A(yy, z[f'base_te_{l}'][ix]) for l in NE])
        a = np.mean([A(yy, z[f'd3_te_{l}'][ix]) for l in NE])
        row = [en - b, a - b]
        if m in V:
            row.append(np.mean([A(yy, V[m][f'd3_te_{l}'][ix]) for l in NE]) - b)
        out[m] = row
    return out


pt = stats(np.arange(n))
rs = np.random.RandomState(0)
bs = [stats(rs.randint(0, n, n)) for _ in range(2000)]
ci = lambda v: f'[{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]'
print(f"{'model':12s} {'gap':>24s} {'gain paper':>24s} {'gain cv':>24s} {'cv - paper':>24s}")
for m in Z:
    g = [b[m] for b in bs]
    cells = [f'{pt[m][0]:+.3f} {ci([x[0] for x in g])}', f'{pt[m][1]:+.3f} {ci([x[1] for x in g])}']
    if m in V:
        cells += [f'{pt[m][2]:+.3f} {ci([x[2] for x in g])}', f'{pt[m][2] - pt[m][1]:+.3f} {ci([x[2] - x[1] for x in g])}']
    print(f'{m:12s} ' + ' '.join(f'{c:>24s}' for c in cells))
mean = lambda d, k, ms: np.mean([d[m][k] for m in ms])
ms = list(Z); mv = list(V)
print(f"{'MEAN (%d)' % len(ms):12s} gap {mean(pt, 0, ms):+.3f} {ci([mean(b, 0, ms) for b in bs])}  "
      f"gain {mean(pt, 1, ms):+.3f} {ci([mean(b, 1, ms) for b in bs])}  "
      f"closed {mean(pt, 1, ms) / mean(pt, 0, ms) * 100:.0f}% (ratio of means)")
if mv:
    print(f"{'cv models':12s} n={len(mv)}: paper gain {mean(pt, 1, mv):+.3f}  cv gain {mean(pt, 2, mv):+.3f}  "
          f"diff {mean(pt, 2, mv) - mean(pt, 1, mv):+.3f} {ci([mean(b, 2, mv) - mean(b, 1, mv) for b in bs])}")

"""Paired bootstrap over held-out claims (same resample in every language) for the fact-check runs.
Gap = EN AUROC - mean non-EN AUROC; gain = non-EN mean after depth 3 - before. 2,000 resamples."""
import glob, numpy as np
from sklearn.metrics import roc_auc_score as A
B = 2000
rs = np.random.RandomState(0)
rows = []
for f in sorted(glob.glob('results/scores_fc_*.npz')):
    z = np.load(f); tag = f.split('scores_')[1][:-4]
    if 'd3_te_de' not in z.files: continue
    y = z['y'][z['te']]; ne = [l for l in z['langs'] if l != 'en']
    def stats(ix):
        yy = y[ix]
        en = A(yy, z['base_te_en'][ix])
        b = np.mean([A(yy, z[f'base_te_{l}'][ix]) for l in ne])
        a = np.mean([A(yy, z[f'd3_te_{l}'][ix]) for l in ne])
        return en - b, en - a, a - b
    pt = stats(np.arange(len(y)))
    bs = np.array([stats(rs.randint(0, len(y), len(y))) for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    p_gain = (bs[:, 2] <= 0).mean()
    rows.append((tag, pt, lo, hi, p_gain, bs))
    print(f"{tag:16s} gap {pt[0]:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}]  after {pt[1]:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}]"
          f"  gain {pt[2]:+.3f} [{lo[2]:+.3f},{hi[2]:+.3f}]  P(gain<=0)={p_gain:.3f}")
# mean over models: resample claims independently per model (models share claims, so this is conservative-ish)
m = np.mean([r[5] for r in rows], axis=0); p = np.mean([r[1] for r in rows], axis=0)
lo, hi = np.percentile(m, [2.5, 97.5], axis=0)
print(f"{'MEAN (%d models)' % len(rows):16s} gap {p[0]:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}]  after {p[1]:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}]"
      f"  gain {p[2]:+.3f} [{lo[2]:+.3f},{hi[2]:+.3f}]  P(gain<=0)={(m[:, 2] <= 0).mean():.4f}")

"""RoSh's gain on the claims it was fitted on (fit half) vs held-out claims, per run. A large drop from fit
to held-out means the fitted maps do not carry over to new claims of that dataset."""
import glob, numpy as np
from sklearn.metrics import roc_auc_score as A
NE = ['de', 'ar', 'zh', 'ru']
print(f"{'run':18s} {'gain fit half':>14s} {'gain held-out':>14s} {'held/fit':>9s}")
for pat in ['fc_', 'bmsub_', 'rs0_']:
    for f in sorted(glob.glob(f'results/scores_{pat}*.npz')):
        z = np.load(f)
        if 'd3_te_de' not in z.files or 'd3_tr_de' not in z.files:
            continue
        y = z['y']; tr, te = z['tr'], z['te']
        g = lambda part, idx: np.mean([A(y[idx], z[f'd3_{part}_{l}']) - A(y[idx], z[f'base_{part}_{l}']) for l in NE])
        gf, gt = g('tr', tr), g('te', te)
        print(f"{f.split('scores_')[1][:-4]:18s} {gf:+14.3f} {gt:+14.3f} {gt / gf if gf > 0 else float('nan'):9.2f}")

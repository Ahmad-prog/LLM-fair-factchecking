"""Re-scoring analysis (M2, M3, M15, M16, M17). Reads results/scores_rs<s>_<m>.npz and lookup_rs<s>_<m>.json.
A  split 0, all models: paired bootstrap over held-out claims (one resample shared by every language and model),
   gap / gain / residual gap with 95% intervals, closed share, and Holm over the 56 model x language gain cells.
B  splits 0-2, small models: gain at depth 1/2/3 per split, spread across splits, chosen layers per split.
C  20 scrambled controls at depth 3: z, share beaten, empirical p.
D  raw argmax verdicts: accuracy, TRUE-rate, invalid rate, baseline vs depth 3, English included.
Runs whatever has finished; models still running are skipped."""
import os, json, numpy as np
from sklearn.metrics import roc_auc_score as A
SMALL = ['llama3b', 'mistral7b', 'gemma9b', 'mistral24b', 'gemma27b', 'qwen32b']
MS = SMALL + ['llama70b', 'deepseek67b']
B = int(os.environ.get('NBOOT', 2000))


def load(s, m):
    p = f'results/scores_rs{s}_{m}.npz'
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return z if 'd3_ctrl19_te_tr' in z.files or any(k.startswith('d3_ctrl19') for k in z.files) else None


ci = lambda v: f'[{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]'
cap = lambda g, gap: min(max(g / gap, 0.0), 1.0) if gap > 0 else float('nan')

# ---------------------------------------------------------------- A
Z = {m: load(0, m) for m in MS}
Z = {m: z for m, z in Z.items() if z is not None}
print(f'A. split 0, {len(Z)} models: {list(Z)}  ({B} paired resamples)')
z0 = next(iter(Z.values())); te = z0['te']; y = z0['y'][te]; n = len(te)
LANGS = [str(l) for l in z0['langs']]; NE = [l for l in LANGS if l != 'en']
for z in Z.values():
    assert (z['te'] == te).all()


def stats(ix):
    yy = y[ix]; out = {}
    for m, z in Z.items():
        en = A(yy, z['base_te_en'][ix])
        b = np.array([A(yy, z[f'base_te_{l}'][ix]) for l in NE])
        a = {d: np.array([A(yy, z[f'd{d}_te_{l}'][ix]) for l in NE]) for d in (1, 2, 3)}
        out[m] = dict(en=en, b=b, a=a)
    return out


pt = stats(np.arange(n))
rs = np.random.RandomState(0)
bs = [stats(rs.randint(0, n, n)) for _ in range(B)]
f = lambda d, m, k: (d[m]['en'] - d[m]['b'].mean()) if k == 'gap' else \
    (d[m]['a'][3].mean() - d[m]['b'].mean()) if k == 'gain' else (d[m]['en'] - d[m]['a'][3].mean())
print(f"{'model':12s} {'EN':>6s} {'nonEN':>6s} {'after':>6s} {'gap before':>24s} {'gain':>24s} {'gap after':>24s} {'closed':>7s}")
for m in Z:
    p = pt[m]
    cells = [f'{f(pt, m, k):+.3f} {ci([f(b, m, k) for b in bs])}' for k in ('gap', 'gain', 'resid')]
    print(f"{m:12s} {p['en']:6.3f} {p['b'].mean():6.3f} {p['a'][3].mean():6.3f} " + ' '.join(f'{c:>24s}' for c in cells)
          + f" {cap(f(pt, m, 'gain'), f(pt, m, 'gap')) * 100:6.0f}%")
mm = lambda d, k: np.mean([f(d, m, k) for m in Z])
print(f"MEAN         gap {mm(pt, 'gap'):+.3f} {ci([mm(b, 'gap') for b in bs])}  gain {mm(pt, 'gain'):+.3f} "
      f"{ci([mm(b, 'gain') for b in bs])}  gap after {mm(pt, 'resid'):+.3f} {ci([mm(b, 'resid') for b in bs])}")
sh = lambda d: np.nanmean([cap(f(d, m, 'gain'), f(d, m, 'gap')) for m in Z])
print(f"closed (mean of capped per-model shares) {sh(pt) * 100:.0f}% {ci([sh(b) * 100 for b in bs]).replace('+', '')}")
# per cell: one-sided bootstrap p for gain <= 0, Holm over all cells
cells = []
for m in Z:
    for i, l in enumerate(NE):
        g = np.array([b[m]['a'][3][i] - b[m]['b'][i] for b in bs])
        cells.append((m, l, pt[m]['a'][3][i] - pt[m]['b'][i], (1 + (g <= 0).sum()) / (B + 1)))
k = len(cells); holm, prev = {}, 0.0
for r, (m, l, g, p) in enumerate(sorted(cells, key=lambda c: c[3])):
    prev = min(1.0, max(p * (k - r), prev)); holm[(m, l)] = prev
print(f'cells: {k}; gain > 0 in {sum(c[2] > 0 for c in cells)}; p<0.05 raw {sum(c[3] < .05 for c in cells)}; '
      f'Holm-significant {sum(v < .05 for v in holm.values())}; significantly negative (upper CI < 0) '
      f'{sum(np.percentile([b[m]["a"][3][NE.index(l)] - b[m]["b"][NE.index(l)] for b in bs], 97.5) < 0 for m, l, _, _ in cells)}')
print('depth curve (split 0, mean gain over models): ' + '  '.join(
    f"d{d} {np.mean([pt[m]['a'][d].mean() - pt[m]['b'].mean() for m in Z]):+.3f} "
    f"{ci([np.mean([b[m]['a'][d].mean() - b[m]['b'].mean() for m in Z]) for b in bs])}" for d in (1, 2, 3)))

# ---------------------------------------------------------------- B
print('\nB. splits 0-2 (held-out gain = non-EN AUROC after - before)')
J = {(s, m): json.load(open(f'results/lookup_rs{s}_{m}.json')) for s in (0, 1, 2) for m in MS
     if os.path.exists(f'results/lookup_rs{s}_{m}.json')}
J = {k: v for k, v in J.items() if 'depth3' in v.get('configs', {})}
print(f"{'model':12s} " + ' '.join(f'{"split " + str(s):>26s}' for s in (0, 1, 2)) + f" {'mean d3 gain':>13s} {'sd':>6s} {'closed per split':>18s}")
for m in MS:
    row, g3, cl = [], [], []
    for s in (0, 1, 2):
        j = J.get((s, m))
        if j is None:
            row.append(f'{"-":>26s}'); continue
        gs = [j['configs'][f'depth{d}']['gain'] for d in (1, 2, 3)]
        row.append(f'{gs[0]:+.3f} {gs[1]:+.3f} {gs[2]:+.3f} ({j["baseline_nonen"]:.3f})')
        g3.append(gs[2]); cl.append(cap(gs[2], j['baseline_en'] - j['baseline_nonen']))
    if g3:
        print(f"{m:12s} " + ' '.join(f'{c:>26s}' for c in row) + f" {np.mean(g3):+13.3f} {np.std(g3, ddof=1) if len(g3) > 1 else 0:6.3f} "
              + ' '.join(f'{c * 100:4.0f}%' for c in cl))
print('(cells: gain at depth 1, 2, 3 and baseline non-EN)')
sm = [m for m in SMALL if all((s, m) in J for s in (0, 1, 2))]
if sm:
    for s in (0, 1, 2):
        d = [np.mean([J[(s, m)]['configs'][f'depth{k}']['gain'] for m in sm]) for k in (1, 2, 3)]
        c = np.mean([cap(J[(s, m)]['configs']['depth3']['gain'], J[(s, m)]['baseline_en'] - J[(s, m)]['baseline_nonen']) for m in sm])
        print(f'split {s} mean over {len(sm)} models: d1 {d[0]:+.3f} d2 {d[1]:+.3f} d3 {d[2]:+.3f} | closed {c * 100:.0f}%')
print('layer stability (chosen stack per split, depth 3):')
for m in sm:
    L = J[(0, m)]['L']
    for l in J[(0, m)]['lookup']:
        st = [sorted(e['layer'] for e in J[(s, m)]['lookup'][l]) for s in (0, 1, 2)]
        first = [J[(s, m)]['lookup'][l][0]['layer'] for s in (0, 1, 2)]
        print(f'  {m:11s} {l}: ' + ' | '.join(str(x) for x in st) + f'   first {first}  (L={L})')

# ---------------------------------------------------------------- C
print('\nC. scrambled controls at depth 3 (20 repeats)')
for (s, m), j in sorted(J.items()):
    c = j['configs']['depth3']; ctrl = np.array(c['control'])
    print(f"rs{s} {m:12s} method {c['nonen']:.3f} control {ctrl.mean():.3f}+-{ctrl.std():.3f} (n={len(ctrl)}) "
          f"beats {c['beats'] * 100:.0f}% z {c['z']:+.1f} empirical p {(1 + (ctrl >= c['nonen']).sum()) / (len(ctrl) + 1):.3f}")

# ---------------------------------------------------------------- D
print('\nD. raw argmax verdict (split 0): accuracy / TRUE-rate / invalid, baseline -> depth 3')
for m, z in Z.items():
    parts = []
    for l in LANGS:
        b = z[f'arg_base_te_{l}']
        s = f"{l} {(b == y).mean():.2f}/{(b == 1).mean():.2f}/{(b == -1).mean():.2f}"
        if l != 'en':
            a = z[f'arg_d3_te_{l}']
            s += f"->{(a == y).mean():.2f}/{(a == 1).mean():.2f}/{(a == -1).mean():.2f}"
        parts.append(s)
    ne_b = np.mean([(z[f'arg_base_te_{l}'] == y).mean() for l in NE]); ne_a = np.mean([(z[f'arg_d3_te_{l}'] == y).mean() for l in NE])
    print(f"{m:12s} EN acc {(z['arg_base_te_en'] == y).mean():.3f} | non-EN acc {ne_b:.3f} -> {ne_a:.3f} ({ne_a - ne_b:+.3f})")
    print('   ' + '  '.join(parts))

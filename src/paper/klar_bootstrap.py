#!/usr/bin/env python3
"""KLAR without Arabic (nl, ru, zh): paired bootstrap of RoSh, ORBIT and the NLLB pivot.

Every method was scored on the same held-out items (RandomState(0) half), so items are resampled jointly
across models, languages and methods (10,000 resamples, seed 0). Statistics, in points (x100), mean over
nl/ru/zh and over the three models:
  gain of each method over its own untouched baseline (accuracy, agreement with English);
  RoSh minus ORBIT and RoSh minus NLLB (difference of gains).
Inputs (run from the repository root; needs the LSI clone in baselines/LSI for KLAR's answer keys):
  <dir>/rosh_klar_<tag>_last_preds.json (src/run_rosh_external.py --save_preds), <dir>/ext_orbit_klar_<tag>.json
  (heldout['orbit_noar']), <dir>/ext_nllb_klar_<tag>.json (src/run_ext_baselines.py)
Usage: python src/paper/klar_bootstrap.py [paper_results/klar] [paper_results/klar_bootstrap_noar.json]
"""
import json, os, sys
import numpy as np

TAGS = ('qwen3_8b', 'llama31_8b', 'aya_8b')
LANGS = ('nl', 'ru', 'zh')
B = 10000

KD = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'paper_results/klar')
OUTF = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else 'paper_results/klar_bootstrap_noar.json')
root = os.getcwd()
sys.path.insert(0, os.path.abspath('baselines/LSI'))
os.chdir('baselines/LSI')
from data_loader import load_dataset  # noqa: E402
d = load_dataset('./data', 'klar', languages=['en', 'ar', 'nl', 'ru', 'zh'], relations=None,
                 mode='multiple_choice', embed_target='prompt', seed=42)
os.chdir(root)
CORR = {l: [] for l in LANGS}
for rel in d['relations']:
    for l in LANGS:
        CORR[l] += d['data'][rel][l]['correct']


def J(p):
    return json.load(open(p, encoding='utf-8'))


def arrays(before, after, idx):
    """per item (n,) arrays: correct before/after and agree-with-English before/after, for each language."""
    out = {}
    for l in LANGS:
        c = np.array([CORR[l][i] for i in idx], dtype=object)
        out[l] = dict(
            acc_b=np.array([p == q for p, q in zip(before['preds'][l], c)], float),
            acc_a=np.array([p == q for p, q in zip(after['preds'][l], c)], float),
            agr_b=np.array([p == q for p, q in zip(before['preds'][l], before['preds']['en'])], float),
            agr_a=np.array([p == q for p, q in zip(after['preds'][l], after['preds']['en'])], float))
        # the stored numbers must be recomputed exactly
        assert abs(out[l]['acc_b'].mean() - before['acc'][l]) < 1e-9, ('acc', l)
        # LSI's compute_agreement_matrix rounds to 4 decimals
        assert abs(out[l]['agr_a'].mean() - after['agreement_matrix']['en'][l]) < 5.1e-5, ('agree', l)
    return out


data, idx0 = {}, None
for tag in TAGS:
    r = J(os.path.join(KD, f'rosh_klar_{tag}_last_preds.json'))
    o = J(os.path.join(KD, f'ext_orbit_klar_{tag}.json'))
    n = J(os.path.join(KD, f'ext_nllb_klar_{tag}.json'))
    assert r['test_idx'] == o['test_idx'] == n['test_idx'], 'test items differ'
    if idx0 is None:
        idx0 = r['test_idx']
    assert r['test_idx'] == idx0, 'test items differ across models'
    data[tag] = dict(rosh=arrays(r['before'], r['after'], r['test_idx']),
                     orbit=arrays(o['before'], o['heldout']['orbit_noar'], o['test_idx']),
                     nllb=arrays(n['before'], n['after'], n['test_idx']))
    same = {m: all((data[tag][m][l]['acc_b'] == data[tag]['rosh'][l]['acc_b']).all() for l in LANGS)
            for m in ('orbit', 'nllb')}
    print(f'{tag}: untouched predictions identical to the RoSh run\'s: {same}')

N = len(idx0)


def stat(sel, metric, method, tag=None):
    tags = [tag] if tag else TAGS
    g = []
    for t in tags:
        for l in LANGS:
            a = data[t][method][l]
            g.append(a[metric + '_a'][sel].mean() - a[metric + '_b'][sel].mean())
    return 100 * float(np.mean(g))


rng = np.random.RandomState(0)
samples = [rng.randint(0, N, N) for _ in range(B)]
full = np.arange(N)
res = {'n_items': N, 'resamples': B, 'langs': LANGS}
rows = []
for metric in ('acc', 'agr'):
    for scope in (None,) + TAGS:
        name = scope or 'mean of 3 models'
        point = {m: stat(full, metric, m, scope) for m in ('rosh', 'orbit', 'nllb')}
        boot = {m: np.array([stat(s, metric, m, scope) for s in samples]) for m in ('rosh', 'orbit', 'nllb')}
        entry = {}
        for m in ('rosh', 'orbit', 'nllb'):
            lo, hi = np.percentile(boot[m], [2.5, 97.5])
            entry[m] = dict(gain=point[m], ci=[float(lo), float(hi)])
        for m in ('orbit', 'nllb'):
            diff = boot['rosh'] - boot[m]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            entry[f'rosh_minus_{m}'] = dict(diff=point['rosh'] - point[m], ci=[float(lo), float(hi)],
                                            p_rosh_not_better=float((diff <= 0).mean()))
        res[f'{metric}/{name}'] = entry
        rows.append((metric, name, entry))

json.dump(res, open(OUTF, 'w'), indent=1)
print(f'KLAR without Arabic, {N} held-out items x {len(LANGS)} languages, {B} paired resamples; points (x100)')
for metric, name, e in rows:
    f = lambda m: f'{e[m]["gain"]:+5.2f} [{e[m]["ci"][0]:+5.2f},{e[m]["ci"][1]:+5.2f}]'
    g = lambda m: (f'{e[m]["diff"]:+5.2f} [{e[m]["ci"][0]:+5.2f},{e[m]["ci"][1]:+5.2f}] '
                   f'p={e[m]["p_rosh_not_better"]:.3f}')
    print(f'{metric:3s} {name:17s} RoSh {f("rosh")}  ORBIT {f("orbit")}  NLLB {f("nllb")} | '
          f'RoSh-ORBIT {g("rosh_minus_orbit")}  RoSh-NLLB {g("rosh_minus_nllb")}')

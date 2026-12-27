#!/usr/bin/env python3
"""[Superseded by src/paper/boot_final.py, which gives the paper's intervals from the score files listed in
 paper_results/scores/SOURCES.json.]

Paired bootstrap for the six-language headline numbers (intervals in the paper). CPU only.

For each of the eight models it reads the per-claim held-out scores of
  RoSh   results/scores_rs0_<m>.npz         base_te_<l> (unmodified), d3_te_<l> (three-layer RoSh)
  ORBIT  results/orbit_scores_<m>.npz       base_te_<l>, orbit_noar_te_<l> (layer and lambda chosen on the six
         languages) if the file has it, else orbit_te_<l> (chosen over all seven); --noar_models reads
         orbit_scores_<m>_noar.npz instead (a run tagged <m>_noar, as for four of the paper's models)
  NLLB   results/rb_scores_nllb600_<m>.npz  orig_<l> (unmodified), tt_<l> (NLLB-200-distilled-600M into English,
         English prompt)
Each method is measured against the unmodified scores of its own run, as in the paper.

Statistics (English is never modified; languages pt pl de zh ru tr):
  gap_m    = AUROC_en - mean_l AUROC_l, per model, before and after
  closed   = 1 - sum_m max(gap_after_m, 0) / sum_m gap_before_m           (the paper's Eq. closed)
  gain_m   = mean_l AUROC_l after - before, per model
  lowered  = number of (model, language) pairs whose AUROC falls by more than 0.01
Resampling: the 750 held-out claims (a claim keeps all its languages and all methods: paired), B resamples,
(a) claims with replacement, (b) subjects with replacement (a claim is drawn as often as its subject).
Reports the full-data value, the 2.5 / 97.5 percentiles and, for RoSh minus each baseline, the share of
resamples where RoSh is not better.

usage: python src/tables/boot_six.py [--B 10000] [--noar_models llama3b,...] [--out results/boot_six.json]
The paper: --B 10000 --noar_models llama3b,mistral24b,gemma27b,deepseek67b (claims: RoSh - ORBIT +21 points
[12, 31], RoSh - NLLB +24 [7, 42]; RoSh's point is 76% here because scores_rs0 is a separate rescoring).
"""
import argparse
import json
import os

import numpy as np

MODELS = ['llama3b', 'mistral7b', 'gemma9b', 'mistral24b', 'gemma27b', 'qwen32b', 'llama70b', 'deepseek67b']
SIX = ['pt', 'pl', 'de', 'zh', 'ru', 'tr']
ap = argparse.ArgumentParser()
ap.add_argument('--B', type=int, default=10000)
ap.add_argument('--chunk', type=int, default=1000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--noar_models', default='', help='models whose ORBIT scores are in orbit_scores_<m>_noar.npz')
ap.add_argument('--data', default='data/bm8_parallel.json')
ap.add_argument('--out', default='results/boot_six.json')
a = ap.parse_args()
NOAR = [m for m in a.noar_models.split(',') if m]

data = json.load(open(a.data, encoding='utf-8'))
S = {}            # method -> model -> {'before': {l: scores}, 'after': {l: scores}}
te = y = None
for m in MODELS:
    r = np.load(f'results/scores_rs0_{m}.npz', allow_pickle=True)
    if te is None:
        te = r['te']
        y_full = r['y']
        y = y_full[te] if len(y_full) == len(data) else y_full
    assert np.array_equal(r['te'], te), m
    S.setdefault('rosh', {})[m] = dict(before={l: r[f'base_te_{l}'] for l in ['en'] + SIX},
                                       after={l: r[f'd3_te_{l}'] for l in SIX})
    suf = '_noar' if m in NOAR else ''
    o = np.load(f'results/orbit_scores_{m}{suf}.npz', allow_pickle=True)
    var = 'orbit_noar' if f'orbit_noar_te_{SIX[0]}' in o.files else 'orbit'
    assert np.array_equal(o['te'], te), m
    S.setdefault('orbit', {})[m] = dict(before={l: o[f'base_te_{l}'] for l in ['en'] + SIX},
                                        after={l: o[f'{var}_te_{l}'] for l in SIX})
    n = np.load(f'results/rb_scores_nllb600_{m}.npz', allow_pickle=True)
    assert np.array_equal(n['te'], te), m
    S.setdefault('nllb', {})[m] = dict(before={l: n[f'orig_{l}'] for l in ['en'] + SIX},
                                       after={l: n[f'tt_{l}'] for l in SIX})
N = len(te)
yb = y.astype(bool)


class Auc:
    """Weighted Mann-Whitney AUROC for one score vector under many weight vectors (ties count one half)."""

    def __init__(self, s):
        o = np.argsort(s, kind='mergesort')
        self.o = o
        ss = s[o]
        self.pos = yb[o]
        lo = np.searchsorted(ss, ss, side='left')
        hi = np.searchsorted(ss, ss, side='right')
        self.lo, self.hi = lo, hi

    def __call__(self, W):                                # W: (b, N) weights in the original claim order
        w = W[:, self.o]
        wn = w * (~self.pos)
        cn = np.concatenate([np.zeros((w.shape[0], 1)), np.cumsum(wn, axis=1)], axis=1)
        less = cn[:, self.lo]
        le = cn[:, self.hi]
        wp = w * self.pos
        num = (wp * (less + 0.5 * (le - less))).sum(1)
        den = wp.sum(1) * wn.sum(1)
        return num / den


AU = {meth: {m: {k: {l: Auc(v) for l, v in d[k].items()} for k in ('before', 'after')}
             for m, d in ms.items()} for meth, ms in S.items()}
from sklearn.metrics import roc_auc_score                     # self-check of the weighted AUROC
for meth in AU:
    for m in MODELS[:2]:
        for k, l in (('before', 'en'), ('after', 'pt')):
            ref = roc_auc_score(y, S[meth][m][k][l])
            got = float(AU[meth][m][k][l](np.ones((1, N)))[0])
            assert abs(ref - got) < 1e-9, (meth, m, k, l, ref, got)
            w = np.random.default_rng(1).integers(0, 3, N).astype(float)
            rep = np.repeat(np.arange(N), w.astype(int))
            ref2 = roc_auc_score(y[rep], S[meth][m][k][l][rep])
            got2 = float(AU[meth][m][k][l](w[None, :])[0])
            assert abs(ref2 - got2) < 1e-9, (meth, m, k, l, 'weighted', ref2, got2)
print('AUROC self-check passed')


def stats(W):
    """All statistics for a (b, N) batch of weights -> dict of arrays of length b."""
    out = {}
    for meth in AU:
        gb, ga, gains, low = [], [], [], 0
        for m in MODELS:
            A = AU[meth][m]
            en = A['before']['en'](W)
            b = {l: A['before'][l](W) for l in SIX}
            f = {l: A['after'][l](W) for l in SIX}
            mb = np.mean([b[l] for l in SIX], axis=0)
            mf = np.mean([f[l] for l in SIX], axis=0)
            gb.append(en - mb)
            ga.append(en - mf)
            gains.append(mf - mb)
            out[f'{meth}/gain/{m}'] = mf - mb
            low = low + sum((f[l] - b[l] < -0.01).astype(int) for l in SIX)
        gb, ga = np.array(gb), np.array(ga)
        out[f'{meth}/closed'] = 1 - np.maximum(ga, 0).sum(0) / gb.sum(0)
        out[f'{meth}/lowered'] = low
        out[f'{meth}/gap_before_mean'] = gb.mean(0)
    for base in ('orbit', 'nllb'):
        out[f'rosh_minus_{base}/closed'] = out['rosh/closed'] - out[f'{base}/closed']
        out[f'rosh_minus_{base}/lowered'] = out['rosh/lowered'] - out[f'{base}/lowered']
    return out


point = {k: float(v[0]) for k, v in stats(np.ones((1, N))).items()}
subj = np.array([data[i]['subject'] for i in te])
_, sid = np.unique(subj, return_inverse=True)
rng = np.random.default_rng(a.seed)
res = dict(n_claims=int(N), n_subjects=int(sid.max() + 1), B=a.B, langs=SIX, noar_models=NOAR,
           note='each method against its own run\'s unmodified scores; RoSh per-claim scores from scores_rs0 '
                '(may differ slightly from the lookup_<m>.json numbers the paper prints)', point=point)
for kind in ('claims', 'subjects'):
    acc = {}
    for start in range(0, a.B, a.chunk):
        b = min(a.chunk, a.B - start)
        if kind == 'claims':
            idx = rng.integers(0, N, size=(b, N))
            W = np.zeros((b, N))
            np.add.at(W, (np.repeat(np.arange(b), N), idx.ravel()), 1)
        else:
            G = sid.max() + 1
            draw = rng.integers(0, G, size=(b, G))
            cnt = np.zeros((b, G))
            np.add.at(cnt, (np.repeat(np.arange(b), G), draw.ravel()), 1)
            W = cnt[:, sid]
        for k, v in stats(W).items():
            acc.setdefault(k, []).append(v)
    summ = {}
    for k, v in acc.items():
        v = np.concatenate(v)
        d = dict(point=point[k], lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
        if k.startswith('rosh_minus_') and k.endswith('/closed'):
            d['p_rosh_not_better'] = float((v <= 0).mean())
        if k.startswith('rosh_minus_') and k.endswith('/lowered'):
            d['p_rosh_not_fewer'] = float((v >= 0).mean())
        summ[k] = d
    res[kind] = summ
    print(f'== {kind}')
    for k in ['rosh/closed', 'orbit/closed', 'nllb/closed', 'rosh_minus_orbit/closed', 'rosh_minus_nllb/closed',
              'rosh/lowered', 'orbit/lowered', 'nllb/lowered']:
        d = summ[k]
        print(f'  {k:26s} {d["point"]:+.3f} [{d["lo"]:+.3f}, {d["hi"]:+.3f}]'
              + (f'  p_not_better {d["p_rosh_not_better"]:.4f}' if 'p_rosh_not_better' in d else ''))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, 'w'), indent=1)
print('wrote', a.out)

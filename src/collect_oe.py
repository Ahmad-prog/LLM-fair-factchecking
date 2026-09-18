#!/usr/bin/env python3
"""Open-ended arms: the metrics the paper's headline claim is stated in.

The paper reports Spearman rank correlation with English improving "+0.16 to +0.29", citing
en-ar 2.52 -> 18.17 and en-nl 16.21 -> 38.27, i.e. percentage points. rank_corr below is on
the same scale once multiplied by 100. RankC is the Qi et al. (2023) consistency metric,
computed by their code alongside it.
"""
import json, glob, os
import numpy as np

ROOT = os.path.join(os.environ.get('FFC_ROOT', '.'),
                    'baselines/LSI/runs/results')
LANGS = ['en', 'ar', 'nl', 'ru', 'zh']


def find(arm):
    for pat in (f'{arm}-*', f'{arm}_*-*'):
        hits = sorted(glob.glob(os.path.join(
            ROOT, 'Qwen3-8B', 'klar', '*', 'open_end', 'layer_*', 'pooling-*',
            'pivot-*', 'global', pat, 'results.json')))
        if hits:
            return hits[-1]
    return None


print(f"{'arm':12}{'top1 before':>13}{'after':>8}{'   RankC before':>17}{'after':>8}"
      f"{'   Spearman before':>20}{'after':>8}{'  delta':>9}")
for arm in ['identity', 'random', 'pca', 'mean_shift']:
    p = find(arm)
    if not p:
        continue
    d = json.load(open(p, encoding='utf-8'))
    acc = d['accuracy']
    t1b = np.mean([acc[l]['first_token']['before']['top_1'] for l in LANGS if l != 'en'])
    t1a = np.mean([acc[l]['first_token']['after']['top_1'] for l in LANGS if l != 'en'])
    rc, r2 = d['rankc'], d['rankc2']
    sb, sa = r2['rank_corr_avg_before'], r2['rank_corr_avg_after']
    print(f'{arm:12}{100*t1b:13.2f}{100*t1a:8.2f}{100*rc["avg_before"]:17.2f}'
          f'{100*rc["avg_after"]:8.2f}{100*sb:20.2f}{100*sa:8.2f}{100*(sa-sb):+9.2f}')
print()
print('paper claims Spearman improves by +16 to +29 points on this scale')

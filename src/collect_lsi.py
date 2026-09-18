#!/usr/bin/env python3
"""Collect the LSI reproduction into one table.

Reads the per-arm global results the paper's own pipeline writes and prints accuracy and
cross-lingual agreement before and after each correction, so the reproduced numbers can be
laid beside the ones reported in the paper.
"""
import json, os, glob, sys

ROOT = os.path.join(os.environ.get('FFC_ROOT', '.'),
                    'baselines/LSI/runs/results')
LANGS = ['en', 'ar', 'nl', 'ru', 'zh']
ARMS = ['identity', 'random', 'pca', 'mean_shift']


def find(model, mode, arm):
    # their run label is base_method + n_components, so pca lands in 'pca_1-alpha...'
    # while identity/random/mean_shift keep their bare names
    for pat_arm in (f'{arm}-*', f'{arm}_*-*'):
        pat = os.path.join(ROOT, model, 'klar', '*', mode, 'layer_*', 'pooling-*',
                           'pivot-*', 'global', pat_arm, 'results.json')
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return None


for model in sorted(os.listdir(ROOT)) if os.path.isdir(ROOT) else []:
    for mode in ['multiple_choice', 'open_end']:
        rows = []
        for arm in ARMS:
            p = find(model, mode, arm)
            if not p:
                continue
            d = json.load(open(p, encoding='utf-8'))
            acc, ag = d.get('accuracy', {}), d.get('agreement', {})
            key_b = 'mc_before' if mode == 'multiple_choice' else 'oe_before'
            key_a = 'mc_after' if mode == 'multiple_choice' else 'oe_after'
            per = {}
            for l in LANGS:
                v = acc.get(l, {})
                b = v.get(key_b, v.get('mc_before', v.get('acc_before')))
                a = v.get(key_a, v.get('mc_after', v.get('acc_after')))
                per[l] = (b, a)
            rows.append((arm, per, ag.get('avg_before'), ag.get('avg_after'),
                         ag.get('avg_delta')))
        if not rows:
            continue
        print(f'\n=== {model} | KLAR | {mode} ===')
        head = 'arm'.ljust(12) + ''.join(f'{l:>14}' for l in LANGS) + '   agreement'
        print(head)
        for arm, per, ab, aa, ad in rows:
            cells = ''
            for l in LANGS:
                b, a = per[l]
                cells += ('        n/a   ' if b is None else
                          f'  {100*b:5.1f}->{100*a:5.1f}')
            agtxt = ('' if ab is None else
                     f'   {ab:.4f}->{aa:.4f} ({ad:+.4f})')
            print(arm.ljust(12) + cells + agtxt)

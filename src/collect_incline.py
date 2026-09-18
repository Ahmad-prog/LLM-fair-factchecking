#!/usr/bin/env python3
"""INCLINE results: the sigma sweep per language, against the no-intervention point.

sigma = 0 is the model untouched. Their loop prints exact-match for 21 sigma values with no
validation split, so "best EM" is the best that any sigma achieves ON THE TEST SET. If the
paper reports that number, part of the gain is selection rather than method - which is why
both the sigma=0 point and the full curve are shown here.
"""
import json, collections, sys, os

p = sys.argv[1] if len(sys.argv) > 1 else 'baselines/INCLINE/results/incline_ncwm.json'
p = os.path.join(os.environ.get('FFC_ROOT', '.'), p)
rows = json.load(open(p, encoding='utf-8'))
corpus = rows[0].get('corpus', '?')

by = collections.defaultdict(dict)
for r in rows:
    by[r['lang']][r['sigma']] = r['em']

print(f'INCLINE on XCOPA, bloomz-7b1-mt, alignment corpus = {corpus}')
print()
head = '  lang   sigma=0   best EM   at sigma     gain   |  curve (top 5 sigmas)'
print(head)
print('  ' + '-' * (len(head) - 2))
for lg, d in sorted(by.items()):
    base = d.get(0.0)
    bs, bv = max(d.items(), key=lambda kv: kv[1])
    top = sorted(d.items(), key=lambda kv: -kv[1])[:5]
    curve = '  '.join(f'{s:+.1f}={v:.3f}' for s, v in top)
    if base is None:
        print(f'  {lg:5}  {"n/a":>7}  {bv:8.3f}  {bs:+9.1f}  {"n/a":>7}   |  {curve}')
    else:
        print(f'  {lg:5}  {base:7.3f}  {bv:8.3f}  {bs:+9.1f}  {bv - base:+7.3f}   |  {curve}')
print()
print(f'  {len(by)} languages, {sum(len(v) for v in by.values())} sigma evaluations')

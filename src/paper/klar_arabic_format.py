#!/usr/bin/env python3
"""KLAR Arabic gains split by prompt format, for RoSh, ORBIT and the NLLB pivot.

47.6% of KLAR's Arabic multiple-choice prompts put the answer cue before the options, so the prompt
ends on option D's text. This splits each method's held-out Arabic accuracy (before -> after) into
the two formats, using the saved per-item predictions:
  <dir>/rosh_klar_<tag>_last_preds.json   (before/after preds, test_idx)
  <dir>/ext_orbit_klar_<tag>.json         (before preds, heldout['orbit'] preds, test_idx)
  <dir>/ext_nllb_klar_<tag>.json          (before/after preds, test_idx)
Run from the repository root (needs the LSI clone in baselines/LSI). This is why the paper leaves KLAR's Arabic out.
Usage: python src/paper/klar_arabic_format.py [paper_results/klar]   (writes <dir>/ar_format_split.json)
"""
import json, os, re, sys
from statistics import mean

TAGS = ('qwen3_8b', 'llama31_8b', 'aya_8b')


def load(p):
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


KD = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'paper_results/klar')
root = os.getcwd()
sys.path.insert(0, os.path.abspath('baselines/LSI'))
os.chdir('baselines/LSI')
from data_loader import load_dataset  # noqa: E402
d = load_dataset('./data', 'klar', languages=['en', 'ar', 'nl', 'ru', 'zh'], relations=None,
                 mode='multiple_choice', embed_target='prompt', seed=42)
os.chdir(root)
texts, corr = [], []
for rel in d['relations']:
    texts += d['data'][rel]['ar']['texts']
    corr += d['data'][rel]['ar']['correct']
OPT = re.compile(r'A\) (.*?)  B\) (.*?)  C\) (.*?)  D\) (.*?)(?=\n|$)')
cue_before = [not t[OPT.search(t).end():].strip() for t in texts]


def split(before, after, idx):
    out = {}
    for name, flag in (('cue_before_options', True), ('cue_after_options', False)):
        ii = [k for k, i in enumerate(idx) if cue_before[i] == flag]
        b = mean(before[k] == corr[idx[k]] for k in ii)
        a = mean(after[k] == corr[idx[k]] for k in ii)
        out[name] = dict(n=len(ii), before=100 * b, after=100 * a, gain=100 * (a - b))
    return out


res = {'share_cue_before_all': mean(cue_before)}
for tag in TAGS:
    row = {}
    r = load(os.path.join(KD, f'rosh_klar_{tag}_last_preds.json'))
    if r:
        row['rosh'] = split(r['before']['preds']['ar'], r['after']['preds']['ar'], r['test_idx'])
    o = load(os.path.join(KD, f'ext_orbit_klar_{tag}.json'))
    if o and o.get('done'):
        row['orbit'] = split(o['before']['preds']['ar'], o['heldout']['orbit']['preds']['ar'], o['test_idx'])
    n = load(os.path.join(KD, f'ext_nllb_klar_{tag}.json'))
    if n and n.get('done'):
        row['nllb'] = split(n['before']['preds']['ar'], n['after']['preds']['ar'], n['test_idx'])
    res[tag] = row

json.dump(res, open(os.path.join(KD, 'ar_format_split.json'), 'w'), indent=1)
print(f"share of Arabic prompts with the cue before the options: {100 * res['share_cue_before_all']:.1f}%")
print(f'{"model":11s} {"method":6s} {"cue before options (n, before->after, gain)":>44s} {"cue after options":>36s}')
for tag in TAGS:
    for m, s in res[tag].items():
        cb, ca = s['cue_before_options'], s['cue_after_options']
        print(f'{tag:11s} {m:6s} {cb["n"]:5d} {cb["before"]:6.2f}->{cb["after"]:6.2f} ({cb["gain"]:+6.2f})'
              f'       {ca["n"]:5d} {ca["before"]:6.2f}->{ca["after"]:6.2f} ({ca["gain"]:+6.2f})')

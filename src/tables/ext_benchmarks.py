#!/usr/bin/env python3
"""[Earlier version of the paper (KLAR and mParaRel, with Arabic). This paper: KLAR without Arabic,
 src/paper/klar_bootstrap.py and src/paper/appendix_tables.py.]

RoSh vs ORBIT vs pivot NLLB on KLAR and mParaRel (the paper's external table), with and without Arabic.

Reads (run from the repository root):
  results/rosh_klar_<tag>_last.json, results/rosh_mpararel_aya_8b_last.json   (RoSh, as in the paper)
  results/ext_orbit_<data>_<tag>.json, results/ext_nllb_<data>_<tag>.json     (src/run_ext_baselines.py)
Every method is compared with its own run's baseline (all baselines are the same LSI scorer on the same split).
Gains in points (x100): multiple-choice accuracy (non-English mean) and agreement with English (non-English mean).
ORBIT: 'orbit' (layer and lambda chosen on all four non-English languages) for the with-Arabic columns and
'orbit_noar' (chosen without Arabic) for the without-Arabic columns.
Also: per-language gains, model-language pairs lowered by more than one point, and the KLAR Arabic prompt format
(answer cue before the options vs after) with the baseline accuracy on each part.
Writes results/ext_table.json and prints the tables.
"""
import json, os, re, sys
from statistics import mean

CONF = [('klar', 'qwen3_8b'), ('klar', 'llama31_8b'), ('klar', 'aya_8b'), ('mpararel', 'aya_8b')]
NONEN = ['ar', 'nl', 'ru', 'zh']
NOAR = ['nl', 'ru', 'zh']


def load(p):
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def ag_en(block, langs):
    return mean(block['agreement_matrix']['en'][l] for l in langs)


def acc(block, langs):
    return mean(block['acc'][l] for l in langs)


def gains(before, after, langs):
    return dict(acc=100 * (acc(after, langs) - acc(before, langs)),
                agree=100 * (ag_en(after, langs) - ag_en(before, langs)),
                per_lang={l: 100 * (after['acc'][l] - before['acc'][l]) for l in langs},
                base_acc=100 * acc(before, langs), base_agree=100 * ag_en(before, langs))


out = {}
for data, tag in CONF:
    key = f'{data}/{tag}'
    r = load(f'results/rosh_{data}_{tag}_last.json')
    o = load(f'results/ext_orbit_{data}_{tag}.json')
    n = load(f'results/ext_nllb_{data}_{tag}.json')
    row = {}
    if r:
        row['rosh'] = {'with_ar': gains(r['before'], r['after'], NONEN), 'no_ar': gains(r['before'], r['after'], NOAR)}
    if o and o.get('done'):
        h = o['heldout']
        row['orbit'] = {'with_ar': gains(o['before'], h['orbit'], NONEN),
                        'no_ar': gains(o['before'], h.get('orbit_noar', h['orbit']), NOAR),
                        'choice': o['choice']}
        row['orbit_perlang'] = {'with_ar': gains(o['before'], h['orbit_perlang'], NONEN),
                                'no_ar': gains(o['before'], h['orbit_perlang'], NOAR)}
    if n and n.get('done'):
        row['nllb'] = {'with_ar': gains(n['before'], n['after'], NONEN), 'no_ar': gains(n['before'], n['after'], NOAR),
                       'translation_quality': n.get('translation_quality')}
    # same baseline check: every run scores the untouched model with the same scorer on the same split
    bases = {m: round(row[m]['with_ar']['base_acc'], 2) for m in row if 'with_ar' in row[m]}
    row['baseline_check'] = bases
    out[key] = row

# KLAR Arabic prompt format, from the LSI data and the baseline predictions saved by the ORBIT/NLLB runs
fmt = {}
try:
    sys.path.insert(0, os.path.abspath('baselines/LSI'))
    cwd = os.getcwd()
    os.chdir('baselines/LSI')
    from data_loader import load_dataset
    d = load_dataset('./data', 'klar', languages=['en', 'ar', 'nl', 'ru', 'zh'], relations=None,
                     mode='multiple_choice', embed_target='prompt', seed=42)
    os.chdir(cwd)
    texts = []
    for rel in d['relations']:
        texts += d['data'][rel]['ar']['texts']
    OPT = re.compile(r'A\) (.*?)  B\) (.*?)  C\) (.*?)  D\) (.*?)(?=\n|$)')
    cue_before = [not t[OPT.search(t).end():].strip() for t in texts]
    fmt['share_cue_before_options'] = mean(cue_before)
    for tag in ('qwen3_8b', 'llama31_8b', 'aya_8b'):
        src = load(f'results/ext_nllb_klar_{tag}.json') or load(f'results/ext_orbit_klar_{tag}.json')
        if not src:
            continue
        idx = src['test_idx']
        pb = src['before']['preds']['ar']
        corr = []
        for rel in d['relations']:
            corr += d['data'][rel]['ar']['correct']
        a_before = [p == corr[i] for p, i in zip(pb, idx) if cue_before[i]]
        a_after = [p == corr[i] for p, i in zip(pb, idx) if not cue_before[i]]
        fmt[tag] = dict(n_cue_before=len(a_before), acc_cue_before=100 * mean(a_before) if a_before else None,
                        n_cue_after=len(a_after), acc_cue_after=100 * mean(a_after) if a_after else None)
except Exception as e:
    fmt['error'] = f'{type(e).__name__}: {e}'
out['klar_arabic_format'] = fmt

json.dump(out, open('results/ext_table.json', 'w'), indent=1)

for part, langs in (('with_ar', 'with Arabic'), ('no_ar', 'without Arabic')):
    print(f'\n=== gains in points, {langs} (acc / agreement with English) ===')
    print(f'{"config":22s} {"base acc":>9s} {"RoSh":>13s} {"ORBIT":>13s} {"ORBIT/lang":>13s} {"NLLB":>13s}')
    for key, row in out.items():
        if key == 'klar_arabic_format':
            continue
        b = next((row[m][part]['base_acc'] for m in ('rosh', 'orbit', 'nllb') if m in row), float('nan'))
        cells = []
        for m in ('rosh', 'orbit', 'orbit_perlang', 'nllb'):
            cells.append(f'{row[m][part]["acc"]:+5.2f}/{row[m][part]["agree"]:+5.2f}' if m in row else '      -      ')
        print(f'{key:22s} {b:9.2f} ' + ' '.join(f'{c:>13s}' for c in cells))
    for data in ('klar',):
        ks = [k for k in out if k.startswith(data + '/')]
        for m in ('rosh', 'orbit', 'orbit_perlang', 'nllb'):
            vals = [out[k][m][part] for k in ks if m in out[k]]
            if len(vals) == len(ks):
                print(f'  {data} mean of {len(ks)} models, {m:13s}: acc {mean(v["acc"] for v in vals):+5.2f}, '
                      f'agreement {mean(v["agree"] for v in vals):+5.2f}')
print('\nper-language accuracy gains (points):')
for key, row in out.items():
    if key == 'klar_arabic_format':
        continue
    for m in ('rosh', 'orbit', 'nllb'):
        if m in row:
            pl = row[m]['with_ar']['per_lang']
            print(f'  {key:20s} {m:6s} ' + ' '.join(f'{l} {pl[l]:+6.2f}' for l in NONEN))
print('\nKLAR Arabic prompt format:', json.dumps(out['klar_arabic_format']))
print('baseline check (base acc per method, must match):', {k: v['baseline_check'] for k, v in out.items() if k != 'klar_arabic_format'})

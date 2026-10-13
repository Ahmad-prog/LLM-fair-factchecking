"""Exact numbers for the re-run appendix: raw argmax verdicts (split 0), layer stability (splits 0-2),
per-cell gains (split 0). Writes results/rs_summary.json."""
import json, numpy as np
SMALL = ['llama3b', 'mistral7b', 'gemma9b', 'mistral24b', 'gemma27b', 'qwen32b']
MS = SMALL + ['llama70b', 'deepseek67b']
out = dict(argmax={}, layers={}, cells=[])
for m in MS:
    z = np.load(f'results/scores_rs0_{m}.npz'); y = z['y'][z['te']]
    NE = [str(l) for l in z['langs'] if l != 'en']
    r = lambda a: dict(acc=float((a == y).mean()), true=float((a == 1).mean()), invalid=float((a == -1).mean()))
    en = r(z['arg_base_te_en'])
    b = {l: r(z[f'arg_base_te_{l}']) for l in NE}; a = {l: r(z[f'arg_d3_te_{l}']) for l in NE}
    mean = lambda d, k: float(np.mean([d[l][k] for l in NE]))
    out['argmax'][m] = dict(en=en, before={k: mean(b, k) for k in en}, after={k: mean(a, k) for k in en},
                            per_lang_before=b, per_lang_after=a, true_rate_label=float(y.mean()))
    j = json.load(open(f'results/lookup_rs0_{m}.json'))
    for l, p in j['configs']['depth3']['per_lang'].items():
        out['cells'].append([m, l, p['auroc'] - p['auroc_before']])
for m in SMALL:
    J = [json.load(open(f'results/lookup_rs{s}_{m}.json')) for s in (0, 1, 2)]
    L = J[0]['L']
    out['layers'][m] = dict(L=L, langs={l: [[e['layer'] for e in j['lookup'][l]] for j in J] for l in J[0]['lookup']})
json.dump(out, open('results/rs_summary.json', 'w'), indent=1)
neg = [c for c in out['cells'] if c[2] <= 0]
print('non-positive cells:', neg)
same = near = tot = 0; ov = []
for m, d in out['layers'].items():
    for l, st in d['langs'].items():
        f = [s[0] for s in st]; tot += 1
        same += len(set(f)) == 1
        near += (max(f) - min(f)) <= 0.1 * d['L']
        sets = [set(s) for s in st]
        ov.append(np.mean([len(sets[i] & sets[k]) / 3 for i in range(3) for k in range(i + 1, 3)]))
print(f'first layer identical on all 3 splits: {same}/{tot}; within 10% of depth: {near}/{tot}; '
      f'mean pairwise overlap of the 3-layer stacks: {np.mean(ov):.2f}')
for m, d in out['argmax'].items():
    print(m, {k: (round(v['acc'], 3), round(v['true'], 3), round(v['invalid'], 3)) for k, v in
              (('en', d['en']), ('before', d['before']), ('after', d['after']))}, 'label TRUE rate', round(d['true_rate_label'], 3))

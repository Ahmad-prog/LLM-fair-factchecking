#!/usr/bin/env python3
"""Every number the paper prints, recomputed from the result files with the paper's definitions.

Reads paper_results/ (per-claim scores of RoSh, ORBIT and NLLB named in scores/SOURCES.json, boot_final.json, the
probe, the controls, KLAR, the ORBIT settings and the layer-depth file) and writes paper_results/paper_numbers.json:
  closed.<method>        share of the gap closed (Eq. closed), six languages; closed_ar.<method> with Arabic
  lowered.<method>       model-language pairs lowered by more than 0.01 AUROC; worst.<method> the largest drop
  gain.<method>          per-model gain in mean non-English AUROC; gap_before / gap_after.rosh per model
  boot.<stat>.point/lo/hi  paired bootstrap over claims (boot_final.json; Table 1 and Section 5.2 intervals)
  probe.*                Section 3 (probe gap, answer gap, shares at the best and at fixed layers)
  controls.*             Section 5.3 (wrong pairs, free linear map, shift alone, rotation alone)
  ladder.*               Section 5.2 and the appendix ORBIT table (own grid, per model, per language)
  depth.share            Section 4 (why three layers)
  klar.*                 Section 5.4 and the KLAR appendix table
Usage: python src/paper/paper_numbers.py [paper_results] [--show]
"""
import json
import os
import sys

MODELS = ['llama3b', 'mistral7b', 'gemma9b', 'mistral24b', 'gemma27b', 'qwen32b', 'llama70b', 'deepseek67b']
SIX = ['pt', 'pl', 'de', 'zh', 'ru', 'tr']
SEVEN = SIX + ['ar']


def mean(x):
    x = list(x)
    return sum(x) / len(x)


def compute_all(res):
    L = lambda f: json.load(open(os.path.join(res, f), encoding='utf-8'))
    V = {}
    rows = {'rosh': {}, 'orbit': {}, 'nllb': {}}
    for m in MODELS:
        d = L(f'lookup_{m}.json'); pl = d['configs']['depth3']['per_lang']
        rows['rosh'][m] = dict(en=d['baseline_en'], b={l: pl[l]['auroc_before'] for l in SEVEN},
                               a={l: pl[l]['auroc'] for l in SEVEN})
        o = L(f'orbit_{m}.json')
        var6 = 'orbit_noar' if 'orbit_noar' in o['heldout'] else 'orbit'
        rows['orbit'][m] = dict(en=o['baseline']['en'], b={l: o['baseline']['per_lang'][l] for l in SEVEN},
                                a={l: o['heldout'][var6]['per_lang'][l]['auroc'] for l in SIX},
                                a7={l: o['heldout']['orbit']['per_lang'][l]['auroc'] for l in SEVEN})
        r = L(f'rb_scores_nllb600_{m}.json')['results']
        rows['nllb'][m] = dict(en=r['orig']['en']['auroc'], b={l: r['orig'][l]['auroc'] for l in SEVEN},
                               a={l: r['tt'][l]['auroc'] for l in SEVEN})
    # Since 23 Dec the paper's numbers come from per-claim scores (results/scores/, see scores/SOURCES.json):
    # when that folder exists, every method's AUROCs are recomputed from the scores themselves.
    SRC = os.path.join(res, 'scores', 'SOURCES.json')
    if os.path.exists(SRC):
        import numpy as np
        from sklearn.metrics import roc_auc_score
        src = json.load(open(SRC, encoding='utf-8'))
        sd = os.path.join(res, 'scores')
        for m in MODELS:
            r = np.load(os.path.join(sd, src['rosh'][m]), allow_pickle=True)
            y = r['y'][r['te']] if len(r['y']) != len(r['te']) else r['y']
            au = lambda s: float(roc_auc_score(y, s))
            rows['rosh'][m] = dict(en=au(r['base_te_en']), b={l: au(r[f'base_te_{l}']) for l in SEVEN},
                                   a={l: au(r[f'd3_te_{l}']) for l in SEVEN})
            o = np.load(os.path.join(sd, src['orbit'][m]), allow_pickle=True)
            assert np.array_equal(o['te'], r['te'])
            rows['orbit'][m] = dict(en=au(o['base_te_en']), b={l: au(o[f'base_te_{l}']) for l in SEVEN},
                                    a={l: au(o[f'{src["orbit_key"][m]}_te_{l}']) for l in SIX},
                                    a7={l: au(o[f'orbit_te_{l}']) for l in SEVEN})
            n = np.load(os.path.join(sd, src['nllb'][m]), allow_pickle=True)
            assert np.array_equal(n['te'], r['te'])
            rows['nllb'][m] = dict(en=au(n['orig_en']), b={l: au(n[f'orig_{l}']) for l in SEVEN},
                                   a={l: au(n[f'tt_{l}']) for l in SEVEN})
        V['source'] = 'per-claim scores'
        # recipes of those runs: is a layer chosen in a later round shallower than an earlier one?
        cnt = 0
        for m in MODELS:
            rf = src['rosh'][m].replace('scores_', 'lookup_').replace('.npz', '.json')
            d = json.load(open(os.path.join(sd, rf), encoding='utf-8'))
            for l in SIX:
                lay = [e['layer'] for e in d['lookup'][l]]
                cnt += any(lay[j] < max(lay[:j]) for j in range(1, len(lay)))
        V['later_shallower'] = cnt
    V['rows'] = rows

    def closed(meth, langs, akey='a'):
        R = rows[meth]
        gb = sum(R[m]['en'] - mean(R[m]['b'][l] for l in langs) for m in MODELS)
        ga = sum(max(R[m]['en'] - mean(R[m][akey][l] for l in langs), 0) for m in MODELS)
        return 1 - ga / gb

    for meth in rows:
        V[f'closed.{meth}'] = closed(meth, SIX)
        V[f'lowered.{meth}'] = sum(1 for m in MODELS for l in SIX if rows[meth][m]['a'][l] - rows[meth][m]['b'][l] < -0.01)
        V[f'worst.{meth}'] = min(rows[meth][m]['a'][l] - rows[meth][m]['b'][l] for m in MODELS for l in SIX)
        V[f'gain.{meth}'] = {m: mean(rows[meth][m]['a'][l] for l in SIX) - mean(rows[meth][m]['b'][l] for l in SIX) for m in MODELS}
    V['closed_ar.rosh'] = closed('rosh', SEVEN)
    V['closed_ar.nllb'] = closed('nllb', SEVEN)
    V['closed_ar.orbit'] = closed('orbit', SEVEN, 'a7')
    R = rows['rosh']
    V['gap_before'] = {m: R[m]['en'] - mean(R[m]['b'][l] for l in SIX) for m in MODELS}
    V['en'] = {m: R[m]['en'] for m in MODELS}
    m7 = R['mistral7b']
    V.update({'m7.en': m7['en'], 'm7.pt_before': m7['b']['pt'], 'm7.pt_after': m7['a']['pt'],
              'm7.nonen_before': mean(m7['b'][l] for l in SIX), 'm7.nonen_after': mean(m7['a'][l] for l in SIX)})
    V['m7.gap_before'] = m7['en'] - V['m7.nonen_before']
    V['m7.gap_after'] = m7['en'] - V['m7.nonen_after']
    # same starting point: unmodified AUROCs of the three runs, English included
    V['same_start'] = max(abs(x - y) for m in MODELS
                          for x, y in [(rows[p][m]['en'], rows[q][m]['en']) for p in rows for q in rows]
                          + [(rows[p][m]['b'][l], rows[q][m]['b'][l]) for p in rows for q in rows for l in SIX])
    # probe (probe_compare: per_lang.<l>.probe_best, .baseline)
    P = {m: L(f'probe_compare_{m}.json')['per_lang'] for m in MODELS}
    ep = mean(P[m]['en']['probe_best'] for m in MODELS); eb = mean(P[m]['en']['baseline'] for m in MODELS)
    npb = mean(mean(P[m][l]['probe_best'] for l in SIX) for m in MODELS)
    nb = mean(mean(P[m][l]['baseline'] for l in SIX) for m in MODELS)
    V.update({'probe.en_probe': ep, 'probe.en_answer': eb, 'probe.nonen_probe': npb, 'probe.nonen_answer': nb,
              'probe.probe_gap': ep - npb, 'probe.answer_gap': eb - nb, 'probe.ratio_best': (ep - npb) / (eb - nb),
              'm7.pt_probe': P['mistral7b']['pt']['probe_best'], 'm7.en_probe': P['mistral7b']['en']['probe_best']})
    V['probe.recoverable_best'] = 1 - V['probe.ratio_best']
    V['probe.nonen_probe_by_model'] = {m: mean(P[m][l]['probe_best'] for l in SIX) for m in MODELS}
    V['probe.en_answer_by_model'] = {m: P[m]['en']['baseline'] for m in MODELS}
    # probe share of the answer gap per model (per-language best layers), and at fixed depths with no choice
    V['probe.share_by_model'] = {m: (P[m]['en']['probe_best'] - mean(P[m][l]['probe_best'] for l in SIX))
                                    / (P[m]['en']['baseline'] - mean(P[m][l]['baseline'] for l in SIX)) for m in MODELS}
    PC = {m: L(f'probe_compare_{m}.json') for m in MODELS}

    def share_at(layer_of):                     # layer_of(m) -> candidate layer used for every language of m
        pg = mean(P[m]['en']['probe_by_layer'][str(layer_of(m))]
                  - mean(P[m][l]['probe_by_layer'][str(layer_of(m))] for l in SIX) for m in MODELS)
        return pg / (eb - nb)

    def nearest(frac):
        return lambda m: min(PC[m]['candidates'], key=lambda k: (abs(k - frac * PC[m]['L']), k))
    fixed = [share_at(nearest(f / 100)) for f in range(50, 81)]
    V['probe.fixed_min_50_80'], V['probe.fixed_max_50_80'] = min(fixed), max(fixed)
    V['probe.fixed_40'] = share_at(nearest(0.40))
    V['probe.en_best_layer'] = share_at(lambda m: P[m]['en']['probe_best_layer'])
    # KLAR without Arabic (klar_bootstrap_noar.json, accuracy gain in points, mean of three 8B models)
    if os.path.exists(os.path.join(res, 'klar_bootstrap_noar.json')):
        K = L('klar_bootstrap_noar.json')['acc/mean of 3 models']
        V.update({f'klar.{k}': K[k]['gain'] for k in ('rosh', 'orbit', 'nllb')})
        V.update({f'klar.{k}.ci': K[k]['ci'] for k in ('rosh', 'orbit', 'nllb')})
        V['klar.diff'] = K['rosh_minus_orbit']['diff']; V['klar.diff.ci'] = K['rosh_minus_orbit']['ci']
        KL = L('klar_bootstrap_noar.json')['acc/llama31_8b']
        V['klar.llama31.rosh'], V['klar.llama31.orbit'] = KL['rosh']['gain'], KL['orbit']['gain']
        V['klar.leaders'] = {m: max(('rosh', 'orbit', 'nllb'), key=lambda k: L('klar_bootstrap_noar.json')[f'acc/{m}'][k]['gain'])
                             for m in ('qwen3_8b', 'llama31_8b', 'aya_8b')}
    # controls: at three layers (arms_<m>_d3.json, the main depth) when present, else depth 2 (arms_<m>.json)
    arms, per = {}, {}
    g = lambda v: v['auroc'] if isinstance(v, dict) else v
    d3 = os.path.exists(os.path.join(res, f'arms_{MODELS[0]}_d3.json'))
    for m in MODELS:
        A = L(f'arms_{m}_d3.json' if d3 else f'arms_{m}.json')['arms']
        per[m] = {}
        for l in SIX:
            for arm, v in A[l].items():
                if isinstance(v, (int, float)) or (isinstance(v, dict) and 'auroc' in v):
                    arms.setdefault(arm, []).append(g(v))
                    per[m].setdefault(arm, []).append(g(v))
        per[m] = {k: mean(v) for k, v in per[m].items()}
    C = {k: mean(v) for k, v in arms.items() if len(v) == len(MODELS) * len(SIX)}
    V.update({f'controls.{k}': v for k, v in C.items()})
    V['controls.depth'] = 3 if d3 else 2
    V['controls.per_model'] = per
    V['controls.shift_share'] = (C['shift'] - C['baseline']) / (C['shift_rot'] - C['baseline'])
    V['controls.rotate_share'] = (C['rotate'] - C['baseline']) / (C['shift_rot'] - C['baseline'])
    # results section: per-model gaps and gains, per-pair changes, and the bootstrap intervals (boot_final.json)
    Rr = rows['rosh']
    V['gap_after.rosh'] = {m: Rr[m]['en'] - mean(Rr[m]['a'][l] for l in SIX) for m in MODELS}
    V['delta'] = {meth: {(m, l): rows[meth][m]['a'][l] - rows[meth][m]['b'][l] for m in MODELS for l in SIX} for meth in rows}
    V['start_diff'] = {(m, l): max(abs(rows[p][m]['b'][l] - rows[q][m]['b'][l]) for p in rows for q in rows)
                       for m in MODELS for l in SIX}
    V['start_diff_en'] = {m: max(abs(rows[p][m]['en'] - rows[q][m]['en']) for p in rows for q in rows) for m in MODELS}
    if os.path.exists(os.path.join(res, 'boot_final.json')):
        Bc = L('boot_final.json')['claims']
        for k, v in Bc.items():
            for part in ('point', 'lo', 'hi'):
                V[f'boot.{k}.{part}'] = v[part]
    # why three layers (26 Dec 2026): fold-B gain of each greedy round, from the RoSh runs' own scores (perlang_full/depth_foldB.json)
    DP = os.path.join(res, 'perlang_full', 'depth_foldB.json')
    if os.path.exists(DP):
        V['depth.share'] = json.load(open(DP, encoding='utf-8'))['mean_shares']
    # every ORBIT setting against RoSh: src/paper/orbit_ladder.py -> perlang_full/orbit_ladder_numbers.json
    LP = os.path.join(res, 'perlang_full', 'orbit_ladder_numbers.json')
    if os.path.exists(LP):
        Lad = json.load(open(LP, encoding='utf-8')); Mt = Lad['methods']
        for me in ('perlang', 'grid', 'orbit', 'rosh'):
            V[f'ladder.{me}.closed'] = Mt[me]['closed'] / 100
            V[f'ladder.{me}.closed_lo'], V[f'ladder.{me}.closed_hi'] = (x / 100 for x in Mt[me]['closed_ci'])
            V[f'ladder.{me}.lowered'] = Mt[me]['lowered']
            V[f'ladder.{me}.gain'] = Lad['per_model_gain'][me]
        dd = Lad['diff']['rosh-perlang']
        V['ladder.diff.closed'] = dd['closed'] / 100; V['ladder.diff.lo'], V['ladder.diff.hi'] = (x / 100 for x in dd['closed_ci'])
        V['ladder.lowered_pairs.perlang'] = Lad['lowered_pairs']['perlang']
        I = Lad['info']
        V['ladder.perlang_lams'] = sorted({x for m in I for x in I[m]['perlang_lams']})
        V['ladder.settings_perlang'] = [min(I[m]['settings_perlang'][0] for m in I), max(I[m]['settings_perlang'][1] for m in I)]
        V['ladder.settings_rosh'] = [min(I[m]['settings_rosh'] for m in I), max(I[m]['settings_rosh'] for m in I)]
    return V


def _plain(x):
    if isinstance(x, dict):
        return {(' '.join(map(str, k)) if isinstance(k, tuple) else str(k)): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    try:
        return float(x) if not isinstance(x, (str, int, bool)) else x
    except (TypeError, ValueError):
        return str(x)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    res = args[0] if args else 'paper_results'
    V = compute_all(res)
    V.pop('rows', None)
    out = os.path.join(res, 'paper_numbers.json')
    json.dump(_plain(V), open(out, 'w', encoding='utf-8'), indent=1, sort_keys=True)
    print(f"gap closed (six languages): RoSh {100 * V['closed.rosh']:.0f}%, ORBIT {100 * V['closed.orbit']:.0f}%, "
          f"NLLB {100 * V['closed.nllb']:.0f}%; lowered pairs {V['lowered.rosh']} / {V['lowered.orbit']} / {V['lowered.nllb']}")
    if 'boot.rosh/closed.lo' in V:
        print('95% intervals (claims): ' + ', '.join(f"{k} [{100 * V[f'boot.{k}/closed.lo']:.0f}, {100 * V[f'boot.{k}/closed.hi']:.0f}]"
                                                   for k in ('rosh', 'orbit', 'nllb')))
    if 'ladder.perlang.closed' in V:
        print(f"ORBIT: own grid {100 * V['ladder.grid.closed']:.0f}%, per model {100 * V['ladder.orbit.closed']:.0f}%, "
              f"per language {100 * V['ladder.perlang.closed']:.0f}%")
    print(f"probe gap {V['probe.probe_gap']:.3f} = {100 * V['probe.ratio_best']:.0f}% of the answer gap {V['probe.answer_gap']:.3f}")
    print('wrote', out)
    if '--show' in sys.argv:
        for k in sorted(V):
            if not isinstance(V[k], dict):
                print(k, V[k])

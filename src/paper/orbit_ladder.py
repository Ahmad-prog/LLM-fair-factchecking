"""Every ORBIT setting against RoSh (held-out half, six languages): Section 5.2 and the appendix table.
Methods: rosh; grid = ORBIT within its own grid (lambda <= 0.5, one layer + lambda per model chosen on the six languages);
orbit = the main baseline (one choice per model, lambda up to 500; Table 1); perlang = a layer + lambda per language
(full per-language search, orbit_perlang_full). Each against the unmodified scores of its own run; gap closed = Eq. closed.
Paired bootstrap over claims (B resamples, seed 0). Writes orbit_ladder_numbers.json.
Usage: python src/paper/orbit_ladder.py paper_results paper_results/perlang_full/orbit_ladder_numbers.json [B]"""
import json, sys, os, numpy as np
R = sys.argv[1]; OUTF = sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
D, PD = os.path.join(R, 'scores'), os.path.join(R, 'perlang_full')
SRC = json.load(open(os.path.join(D, 'SOURCES.json'), encoding='utf-8'))
M = ['llama3b', 'mistral7b', 'gemma9b', 'mistral24b', 'gemma27b', 'qwen32b', 'llama70b', 'deepseek67b']
SIX = ['pt', 'pl', 'de', 'zh', 'ru', 'tr']
GRID6 = {'mistral7b', 'gemma9b', 'qwen32b'}     # their earlier grid choice used seven languages; rescored on six (gridnoar)
def auc_rows(S, Y):
    r = np.argsort(np.argsort(S, axis=1, kind='mergesort'), axis=1) + 1
    p = Y.sum(1); n = Y.shape[1] - p
    return ((r * Y).sum(1) - p * (p + 1) / 2) / (p * n)
def auc(s, y): return float(auc_rows(s[None], y[None])[0])
data, info = {}, {}
for m in M:
    Rr = np.load(os.path.join(D, SRC['rosh'][m])); O = np.load(os.path.join(D, SRC['orbit'][m])); k = SRC['orbit_key'][m]
    F = np.load(os.path.join(PD, f'orbit_scores_{m}_perlang.npz'))
    G = np.load(os.path.join(PD, f'orbit_scores_{m}_gridnoar.npz')) if m in GRID6 else O
    gk = 'orbit_grid_noar' if m in GRID6 else 'orbit_grid'
    te = Rr['te']
    for z in (O, F, G): assert np.array_equal(z['te'], te), m
    y = (Rr['y'][te] if len(Rr['y']) > len(te) else Rr['y']).astype(int)
    d = dict(rosh_en=Rr['base_te_en'], orbit_en=O['base_te_en'], perlang_en=F['base_te_en'], grid_en=G['base_te_en'])
    for l in SIX:
        d[f'rosh_b_{l}'], d[f'rosh_a_{l}'] = Rr[f'base_te_{l}'], Rr[f'd3_te_{l}']
        d[f'orbit_b_{l}'], d[f'orbit_a_{l}'] = O[f'base_te_{l}'], O[f'{k}_te_{l}']
        d[f'perlang_b_{l}'], d[f'perlang_a_{l}'] = F[f'base_te_{l}'], F[f'orbit_perlang_full_te_{l}']
        d[f'grid_b_{l}'], d[f'grid_a_{l}'] = G[f'base_te_{l}'], G[f'{gk}_te_{l}']
        # the reruns reproduce the reported run: unmodified and per-model ORBIT within 0.001 AUROC (stated in the appendix)
        for z, kk in ((F, k), (G, k)):
            assert abs(auc(z[f'base_te_{l}'], y) - auc(O[f'base_te_{l}'], y)) < 1e-3, (m, l, 'unmodified')
            assert abs(auc(z[f'{kk}_te_{l}'], y) - auc(O[f'{kk}_te_{l}'], y)) < 1e-3, (m, l, 'per-model ORBIT')
    data[m] = d
    J = json.load(open(os.path.join(PD, f'orbit_{m}_perlang.json'), encoding='utf-8'))
    ch = J['choice']['orbit_perlang_full']
    nset = [sum(1 for v in J['search'].values() if l in v) for l in SIX]
    gj = json.load(open(os.path.join(PD, f'orbit_{m}_gridnoar.json'), encoding='utf-8'))['choice']['orbit_grid_noar'] if m in GRID6 else J['choice']['orbit_grid']
    lk = json.load(open(os.path.join(R, f'lookup_{m}.json'), encoding='utf-8'))
    info[m] = dict(perlang_lams=sorted({ch[l]['lam'] for l in SIX}), perlang_choice={l: [ch[l]['layer'], ch[l]['lam']] for l in SIX},
                   settings_perlang=[min(nset), max(nset)], settings_rosh=3 * len(lk['candidates']) - 3,
                   grid_choice=[gj['layer'], gj['lam']])
y = (np.load(os.path.join(D, SRC['rosh'][M[0]]))['y'][np.load(os.path.join(D, SRC['rosh'][M[0]]))['te']]).astype(int)
n = len(y); METH = ['rosh', 'grid', 'orbit', 'perlang']
def stats(idx):
    b = idx.shape[0]; Y = y[idx]; out = {}
    acc = {me: dict(gb=np.zeros(b), ga=np.zeros(b), low=np.zeros(b), gain=np.zeros(b)) for me in METH}; per = {}
    for m in M:
        d = data[m]
        for me in METH:
            en = auc_rows(d[f'{me}_en'][idx], Y)
            bs = np.stack([auc_rows(d[f'{me}_b_{l}'][idx], Y) for l in SIX]); as_ = np.stack([auc_rows(d[f'{me}_a_{l}'][idx], Y) for l in SIX])
            acc[me]['gb'] += en - bs.mean(0); acc[me]['ga'] += np.maximum(en - as_.mean(0), 0)
            acc[me]['low'] += ((as_ - bs) < -0.01).sum(0); acc[me]['gain'] += (as_.mean(0) - bs.mean(0)) / len(M)
            per[(m, me)] = (as_.mean(0) - bs.mean(0), as_ - bs)
    for me in METH:
        out[me] = dict(closed=100 * (1 - acc[me]['ga'] / acc[me]['gb']), lowered=acc[me]['low'], gain=acc[me]['gain'])
    return out, per
full, per = stats(np.arange(n)[None])
res = {'B': B, 'methods': {}, 'per_model_gain': {}, 'lowered_pairs': {}, 'diff': {}, 'info': info}
for me in METH:
    res['methods'][me] = {q: float(full[me][q][0]) for q in ('closed', 'lowered', 'gain')}
    res['per_model_gain'][me] = {m: float(per[(m, me)][0][0]) for m in M}
    res['lowered_pairs'][me] = [[m, SIX[j], float(per[(m, me)][1][j, 0])] for m in M for j in range(6) if per[(m, me)][1][j, 0] < -0.01]
rng = np.random.RandomState(0); acc = {}
for s in range(0, B, 1000):
    r, _ = stats(rng.randint(0, n, size=(min(1000, B - s), n)))
    for me in METH:
        for q in ('closed', 'lowered', 'gain'): acc.setdefault((me, q), []).append(r[me][q])
acc = {k: np.concatenate(v) for k, v in acc.items()}
for me in METH:
    for q in ('closed', 'lowered'):
        res['methods'][me][q + '_ci'] = [float(np.percentile(acc[(me, q)], 2.5)), float(np.percentile(acc[(me, q)], 97.5))]
for a, b_ in (('rosh', 'perlang'), ('rosh', 'orbit'), ('perlang', 'orbit'), ('rosh', 'grid')):
    dd = acc[(a, 'closed')] - acc[(b_, 'closed')]; dg = acc[(a, 'gain')] - acc[(b_, 'gain')]
    res['diff'][f'{a}-{b_}'] = dict(closed=res['methods'][a]['closed'] - res['methods'][b_]['closed'],
                                   closed_ci=[float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))], share_not_better=float(np.mean(dd <= 0)),
                                   gain=res['methods'][a]['gain'] - res['methods'][b_]['gain'], gain_ci=[float(np.percentile(dg, 2.5)), float(np.percentile(dg, 97.5))])
json.dump(res, open(OUTF, 'w', encoding='utf-8'), indent=1)
for me in METH: print(me, {q: (round(v, 4) if isinstance(v, float) else [round(x, 2) for x in v]) for q, v in res['methods'][me].items()})
for k, v in res['diff'].items(): print(k, {q: (round(x, 4) if isinstance(x, float) else [round(z, 2) for z in x]) for q, x in v.items()})
print('lowered pairs:', res['lowered_pairs'])
print('info:', json.dumps(info))

"""Builds every table of the appendix from the result files, and the numbers the prose uses.
Usage: python src/paper/appendix_tables.py paper_results data/bm8_parallel.json <outdir>
Writes <outdir>/tab_<name>.tex and <outdir>/appendix_numbers.json. Six languages (no Arabic) throughout."""
import json, os, sys, collections, re
import numpy as np
from sklearn.metrics import roc_auc_score

REP, DATA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
SC = os.path.join(REP, 'scores')
src = json.load(open(os.path.join(SC, 'SOURCES.json')))
MODELS = ['llama3b', 'mistral7b', 'gemma9b', 'mistral24b', 'gemma27b', 'qwen32b', 'llama70b', 'deepseek67b']
NAME = dict(llama3b='Llama-3.2-3B', mistral7b='Mistral-7B', gemma9b='Gemma-2-9B', mistral24b='Mistral-Small-24B',
            gemma27b='Gemma-2-27B', qwen32b='Qwen2.5-32B', llama70b='Llama-3.3-70B', deepseek67b='DeepSeek-67B')
SHORT = dict(llama3b='Llama-3B', mistral7b='Mistral-7B', gemma9b='Gemma-9B', mistral24b='Mistral-24B',
             gemma27b='Gemma-27B', qwen32b='Qwen-32B', llama70b='Llama-70B', deepseek67b='DeepSeek-67B')
SIX = ['pt', 'pl', 'de', 'zh', 'ru', 'tr']
LANG = dict(pt='Portuguese', pl='Polish', de='German', zh='Chinese', ru='Russian', tr='Turkish')
N = {}
f3 = lambda x: f'{x:.3f}'
def W(name, s):
    open(os.path.join(OUT, f'tab_{name}.tex'), 'w', encoding='utf-8', newline='\n').write(s.strip() + '\n')
J = lambda p: json.load(open(p, encoding='utf-8'))

# ---------------- per-claim scores ----------------
data = {}
for m in MODELS:
    r = np.load(os.path.join(SC, src['rosh'][m])); o = np.load(os.path.join(SC, src['orbit'][m]))
    n = np.load(os.path.join(SC, src['nllb'][m]))
    te = r['te']; assert (o['te'] == te).all() and (n['te'] == te).all()
    k = src['orbit_key'][m]
    data[m] = dict(y=r['y'][te], te=te,
        rosh=(r['base_te_en'], {l: r[f'base_te_{l}'] for l in SIX}, {l: r[f'd3_te_{l}'] for l in SIX}),
        orbit=(o['base_te_en'], {l: o[f'base_te_{l}'] for l in SIX}, {l: o[f'{k}_te_{l}'] for l in SIX}),
        nllb=(n['orig_en'], {l: n[f'orig_{l}'] for l in SIX}, {l: n[f'tt_{l}'] for l in SIX}))
TE = data['mistral7b']['te']

def aurocs(mask=None):
    A = {}
    for m in MODELS:
        y = data[m]['y']; mk = np.ones(len(y), bool) if mask is None else mask
        au = lambda s: float(roc_auc_score(y[mk], s[mk]))
        for meth in ['rosh', 'orbit', 'nllb']:
            en, b, a = data[m][meth]
            A[(meth, m)] = dict(en=au(en), b={l: au(b[l]) for l in SIX}, a={l: au(a[l]) for l in SIX})
    return A
def summary(A):
    out = {}
    for meth in ['rosh', 'orbit', 'nllb']:
        gb = ga = 0; low = 0
        for m in MODELS:
            R = A[(meth, m)]; g0 = R['en'] - np.mean(list(R['b'].values())); g1 = R['en'] - np.mean(list(R['a'].values()))
            gb += g0; ga += max(g1, 0); low += sum(R['a'][l] - R['b'][l] < -0.01 for l in SIX)
        out[meth] = dict(closed=1 - ga / gb, lowered=int(low))
    return out
A = aurocs()
S_all = summary(A)
def closed_with_start(meth, start, m0='llama3b'):
    """Share closed by meth when model m0 starts from the unmodified scores of another method's run."""
    gb = ga = 0
    for m in MODELS:
        R = A[(meth, m)]; S = A[(start, m)] if m == m0 else R
        gb += S['en'] - np.mean(list(S['b'].values())); ga += max(S['en'] - np.mean(list(R['a'].values())), 0)
    return 1 - ga / gb
N['rosh_closed_orbit_start'] = round(closed_with_start('rosh', 'orbit') * 100, 1)
N['all'] = {k: dict(closed=round(v['closed'] * 100, 1), lowered=v['lowered']) for k, v in S_all.items()}

# ---------------- per-language table ----------------
def perlang_block(models):
    rows = []
    for m in models:
        for j, l in enumerate(SIX):
            base = A[('rosh', m)]['b'][l]
            vals = {meth: A[(meth, m)]['a'][l] for meth in ['rosh', 'orbit', 'nllb']}
            best = max(vals.values())
            cell = []
            for meth in ['rosh', 'orbit', 'nllb']:
                v = vals[meth]; s = f3(v)
                if f3(v) == f3(best): s = r'\textbf{' + s + '}'
                if v - A[(meth, m)]['b'][l] < -0.01: s += r'$^{\dagger}$'
                cell.append(s)
            lead = SHORT[m] if j == 0 else ''
            rows.append(f'{lead} & {l.upper()} & {f3(base)} & ' + ' & '.join(cell) + r' \\')
        rows.append(r'\midrule' if m != models[-1] else '')
    return '\n'.join(r for r in rows if r)
lowered_marks = {meth: [(m, l) for m in MODELS for l in SIX if A[(meth, m)]['a'][l] - A[(meth, m)]['b'][l] < -0.01] for meth in ['rosh', 'orbit', 'nllb']}
N['lowered_pairs'] = {k: [f'{SHORT[m]} {l}' for m, l in v] for k, v in lowered_marks.items()}
N['rosh_raised'] = sum(A[('rosh', m)]['a'][l] > A[('rosh', m)]['b'][l] for m in MODELS for l in SIX)
head = r'''\begin{tabular}{@{}ll cccc@{}}
\toprule
Model & & Unmod. & \textsc{RoSh} & ORBIT & NLLB \\
\midrule'''
W('perlang', r'''\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
''' + head + '\n' + perlang_block(MODELS[:4]) + r'''
\bottomrule
\end{tabular}\hfill
''' + head + '\n' + perlang_block(MODELS[4:]) + r'''
\bottomrule
\end{tabular}
\caption{Held-out AUROC for every model and language, unmodified (from the \textsc{RoSh} run) and after each method. Bold: the best of the three methods. $^{\dagger}$: lowered, that is more than 0.01 below the unmodified AUROC of the method's own run (Section~\ref{sec:baselines}). Language codes: PT Portuguese, PL Polish, DE German, ZH Chinese, RU Russian, TR Turkish.}
\label{tab:perlang}
\end{table*}''')

# ---------------- same starting point ----------------
rows = []; worst_all = []
for m in MODELS:
    pairs = [('en', A[(meth, m)]['en']) for meth in ['rosh', 'orbit', 'nllb']]
    diffs = {}
    for l in ['en'] + SIX:
        v = [A[(meth, m)]['en'] if l == 'en' else A[(meth, m)]['b'][l] for meth in ['rosh', 'orbit', 'nllb']]
        diffs[l] = max(v) - min(v)
    l_w = max(diffs, key=diffs.get); worst_all.append((diffs[l_w], m, l_w))
    nonen = [np.mean([A[(meth, m)]['b'][l] for l in SIX]) for meth in ['rosh', 'orbit', 'nllb']]
    rows.append(f'{SHORT[m]} & ' + ' & '.join(f3(x) for x in nonen) + (f' & {diffs[l_w]:.4f} ({l_w.upper()}) \\\\' if diffs[l_w] >= 5e-5 else ' & 0 \\\\'))
N['llama3b_start'] = {l: [round(A[(meth, 'llama3b')]['b'][l], 4) for meth in ['rosh', 'orbit', 'nllb']] for l in ('tr', 'pl')}
N['same_start'] = sorted(((round(d, 4), SHORT[m], l) for d, m, l in worst_all), reverse=True)[:3]
W('samestart', r'''\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}l ccc c@{}}
\toprule
& \multicolumn{3}{c}{Unmodified mean} & Largest \\
\cmidrule(lr){2-4}
Model & \textsc{RoSh} & ORBIT & NLLB & difference \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\caption{The unmodified model as scored in each method's run: mean AUROC over the six non-English languages. Largest difference: the largest spread of the three runs' unmodified AUROCs over English and the six languages, with the language where it occurs.}
\label{tab:samestart}
\end{table}''')

# ---------------- overlap and subsets ----------------
Dset = J(DATA)
obj = lambda c: c['answer_en'] if c['label'] == 1 else c['distractor_en']
TR = np.load(os.path.join(SC, src['rosh']['mistral7b']))['tr']
fit_subj = {Dset[i]['subject'] for i in TR}
fit_pairs = {(Dset[i]['subject'], obj(Dset[i])) for i in TR}
pair_share = np.array([(Dset[i]['subject'], obj(Dset[i])) in fit_pairs or (obj(Dset[i]), Dset[i]['subject']) in fit_pairs for i in TE])
subj_share = np.array([Dset[i]['subject'] in fit_subj for i in TE])
by = collections.defaultdict(list)
for c in Dset: by[c['en']].append(c['id'])
dups = {t: v for t, v in by.items() if len(v) > 1}
TES, TRS = set(TE.tolist()), set(TR.tolist())
both = [t for t, v in dups.items() if len({Dset[i]['label'] for i in v}) > 1]
straddle = [t for t, v in dups.items() if any(i in TES for i in v) and any(i in TRS for i in v)]
N['overlap'] = dict(dup_texts=len(dups), dup_rows=sum(map(len, dups.values())), dup_both_labels=len(both),
                    dup_straddle=len(straddle), dup_straddle_both=len(set(straddle) & set(both)),
                    held_subject_share=int(subj_share.sum()), held_pair_share=int(pair_share.sum()),
                    held_unseen=int((~subj_share).sum()), subjects_heldout=len({Dset[i]['subject'] for i in TE}),
                    pair_share_includes_straddling_dups=bool(all(pair_share[list(TE).index(i)] for t in straddle for i in dups[t] if i in TES and t in both)))
sub = {}
for name, mask in [('all', None), ('no_pair', ~pair_share), ('unseen', ~subj_share)]:
    sub[name] = summary(aurocs(mask)); sub[name]['n'] = int(len(TE) if mask is None else mask.sum())
N['subsets'] = {k: {kk: (dict(closed=round(vv['closed'] * 100, 1), lowered=vv['lowered']) if isinstance(vv, dict) else vv) for kk, vv in v.items()} for k, v in sub.items()}
lab = dict(all='All held-out claims', no_pair='Without the 31 sharing a subject--object pair', unseen='Subject not in the fit half')
rows = [f"{lab[k]} & {sub[k]['n']} & " + ' & '.join(f"{round(sub[k][meth]['closed'] * 100):.0f}\\% ({sub[k][meth]['lowered']})" for meth in ['rosh', 'orbit', 'nllb']) + r' \\' for k in ['all', 'no_pair', 'unseen']]
W('overlap', r'''\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}p{0.34\columnwidth} c ccc@{}}
\toprule
Held-out claims & $n$ & \textsc{RoSh} & ORBIT & NLLB \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\caption{Share of the gap closed (Eq.~\eqref{eq:closed}) and, in brackets, lowered model--language pairs, recomputed on subsets of the held-out half. Every map and setting is the one fitted on the full fit half.}
\label{tab:overlap}
\end{table}''')

# ---------------- statistics: claims vs subjects ----------------
B = J(os.path.join(REP, 'boot_final.json'))
def ci(kind, key, scale=100, nd=0):
    d = B[kind][key]; fmt = (lambda x: f'{x * scale:.{nd}f}')
    return fmt(d['point']), f"[{fmt(d['lo'])}, {fmt(d['hi'])}]"
rows = []
for key, label, sc in [('rosh/closed', r'Gap closed, \textsc{RoSh} (\%)', 100), ('orbit/closed', r'Gap closed, ORBIT (\%)', 100),
                       ('nllb/closed', r'Gap closed, NLLB (\%)', 100), ('rosh_minus_orbit/closed', r'\textsc{RoSh} $-$ ORBIT', 100),
                       ('rosh_minus_nllb/closed', r'\textsc{RoSh} $-$ NLLB', 100), ('rosh/lowered', r'Lowered, \textsc{RoSh}', 1),
                       ('orbit/lowered', 'Lowered, ORBIT', 1), ('nllb/lowered', 'Lowered, NLLB', 1)]:
    p, c1 = ci('claims', key, sc); _, c2 = ci('subjects', key, sc)
    rows.append(f'{label} & {p} & {c1} & {c2} \\\\')
N['stats'] = {kind: {k: [round(B[kind][k][x] * (100 if 'closed' in k else 1), 1) for x in ('point', 'lo', 'hi')] for k in B[kind] if '/gain/' not in k and 'gap_before' not in k} for kind in ('claims', 'subjects')}
N['stats']['p'] = {kind: {k: v for k, v in B[kind][k2].items() if k.startswith('p_') for k2 in [k2]} for kind in ('claims', 'subjects') for k2 in []}
N['stats']['p'] = {kind: {k2: {k: v for k, v in B[kind][k2].items() if k.startswith('p_')} for k2 in ('rosh_minus_orbit/closed', 'rosh_minus_nllb/closed')} for kind in ('claims', 'subjects')}
W('stats', r'''\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}l c cc@{}}
\toprule
& & \multicolumn{2}{c}{95\% interval, resampling} \\
\cmidrule(lr){3-4}
Quantity & Value & claims & subjects \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\caption{Paired bootstrap intervals (10{,}000 resamples) over the 750 held-out claims and over their 431 subjects. \textsc{RoSh} $-$ ORBIT and \textsc{RoSh} $-$ NLLB: difference in the share of the gap closed, in percentage points.}
\label{tab:stats}
\end{table}''')

# ---------------- the fitted map: rotation check ----------------
mp = []
N['map'] = {}
for m in ['llama3b', 'gemma9b']:
    d = J(os.path.join(REP, 'estimator_check', f'estimator_check_{m}.json'))
    E = d['estimators']; out = {}
    for est in ['svd', 'closest']:
        rows_ = [v for l in SIX for v in E[est]['diag'][l].values()]
        out[est] = dict(refl=sum(v['det'] == -1 for v in rows_), n=len(rows_), rmi=np.mean([v['r_minus_i_fro'] for v in rows_]),
                        rank=np.mean([v['rank'] for v in rows_]), out_max=max(v['out_of_span_share_mean'] for v in rows_),
                        out_mean=np.mean([v['out_of_span_share_mean'] for v in rows_]), rand=rows_[0]['random_ref'],
                        auroc=np.mean([E[est]['per_lang'][l]['auroc'] for l in SIX]))
    base6 = np.mean([d['baseline_per_lang'][l] for l in SIX])
    cur = J(os.path.join(SC, src['rosh'][m].replace('scores_', 'lookup_').replace('.npz', '.json')))
    same = [l for l in SIX if d['recipe'][l] == [e['layer'] for e in cur['lookup'][l]]]
    s, c = out['svd'], out['closest']
    N['map'][m] = dict(refl=f"{s['refl']}/{s['n']}", refl_canon=f"{c['refl']}/{c['n']}", rank=round(s['rank']), rmi=round(s['rmi'], 1),
                       rmi_canon=round(c['rmi'], 1), rand=round(s['rand'], 1), out_max_pct=round(s['out_max'] * 100, 1),
                       out_mean_pct=round(s['out_mean'] * 100, 1), auroc=round(s['auroc'], 4), auroc_canon=round(c['auroc'], 4),
                       diff=round(c['auroc'] - s['auroc'], 4), base=round(base6, 4), gain=round(s['auroc'] - base6, 3),
                       same_stacks=len(same), stacks=d['recipe'])
    mp.append(f"{NAME[m]} & {round(s['rank'])} & {s['refl']} / {c['refl']} & {s['rmi']:.1f} / {c['rmi']:.1f} & {s['rand']:.1f} & {s['out_max'] * 100:.1f}\\% & {s['auroc']:.4f} / {c['auroc']:.4f} \\\\")
W('map', r'''\begin{table*}[t]
\centering
\footnotesize
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l c c c c c c@{}}
\toprule
Model & rank of $A^\top B$ & reflections & $\lVert R - I\rVert_F$ & $\sqrt{2d}$ & largest out-of-span share & non-English AUROC \\
\midrule
''' + '\n'.join(mp) + r'''
\bottomrule
\end{tabular}}
\caption{The default solution against the proper rotation closest to the identity, over the 18 maps of each model (six languages, three layers). Pairs are default / closest. Rank: mean numerical rank. Reflections: maps with determinant $-1$. $\sqrt{2d}$ is $\lVert R - I\rVert_F$ for a random rotation, for reference. Out-of-span share: the part of a centred held-out state's squared norm outside the span of the fitting states, averaged over claims, at the worst layer.}
\label{tab:map}
\end{table*}''')

# ---------------- models and chosen layers ----------------
PREC = dict(llama3b='float16', mistral7b='float16', gemma9b='bfloat16', mistral24b='float16', gemma27b='bfloat16',
            qwen32b='float16', llama70b='4-bit (pre-quantised)', deepseek67b='4-bit (at load)')
rows = []; lrows = []; cands = {}
for m in MODELS:
    d = J(os.path.join(SC, src['rosh'][m].replace('scores_', 'lookup_').replace('.npz', '.json')))
    c = d['candidates']; cands[m] = len(c)
    rows.append(f"{NAME[m]} & \\texttt{{{d['model']}}} & {d['L']} & {d['hidden']:,} & {PREC[m]} & {len(c)} ({c[0]}--{c[-1]}, every {d['step']}) \\\\".replace(',', '{,}', 1) if d['hidden'] >= 1000 else '')
    lrows.append(f"{NAME[m]} & {d['L']} & " + ' & '.join(', '.join(str(e['layer']) for e in d['lookup'][l]) for l in SIX) + r' \\')
N['candidates'] = [min(cands.values()), max(cands.values())]
W('models', r'''\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l l c c l l@{}}
\toprule
Model & Checkpoint (Hugging Face) & Layers & Width $d$ & Precision & Candidate layers \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}}
\caption{The eight models. Candidate layers: their number, the first and last, and the stride (Section~\ref{sec:method}).}
\label{tab:models}
\end{table*}''')
W('layers', r'''\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}l c cccccc@{}}
\toprule
Model & Layers & PT & PL & DE & ZH & RU & TR \\
\midrule
''' + '\n'.join(lrows) + r'''
\bottomrule
\end{tabular}
\caption{The three layers \textsc{RoSh} selects for each language, in the order the search chose them (counting from 0).}
\label{tab:layers}
\end{table*}''')

# ---------------- ORBIT choices ----------------
rows = []; N['orbit'] = {}
for m in MODELS:
    o = J(os.path.join(REP, f'orbit_{m}.json')); k = src['orbit_key'][m]; ch = o['choice'][k]
    tried = sorted(set(o['lams']) | set(o.get('lams_extended', [])))
    N['orbit'][m] = dict(layer=ch['layer'], lam=ch['lam'], n_layers=len(o['layers']), max_tried=max(tried), at_edge=ch['lam'] >= max(tried))
    lam = f"{ch['lam']:g}" + (r'$^{*}$' if ch['lam'] >= max(tried) else '')
    rows.append(f"{SHORT[m]} & {len(o['layers'])} & {ch['layer']} of {o['L']} & {lam} & {max(tried):g} \\\\")
W('orbit', r'''\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}l c c c c@{}}
\toprule
Model & Searched & Layer & $\lambda$ & Largest $\lambda$ \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\caption{ORBIT's choice per model on fold B: the number of layers searched, the chosen layer (counting from 0) and strength $\lambda$, and the largest strength tried. $^{*}$: the chosen strength is the largest tried.}
\label{tab:orbit}
\end{table}''')

# ---------------- controls at three layers ----------------
ARMS = [('shift_rot', r'\textsc{RoSh}'), ('baseline', 'unmodified'), ('shift', 'shift only'), ('rotate', 'rotation only'),
        ('linear', 'free linear map'), ('misaligned', 'wrong pairs'), ('random_rot', 'random rotation'),
        ('random_shift', 'random shift'), ('random_shift_rot', 'random shift and rotation'), ('wrong_lang', "another language's map"),
        ('wrong_layer', 'right map, wrong layers'), ('EN', 'English, unmodified'), ('reverse', 'inverse map, on English'),
        ('en_en', 'English fitted to itself'), ('en_scramble', 'English, wrong pairs')]
T = {}
for m in MODELS:
    a = J(os.path.join(REP, f'arms_{m}_d3.json'))
    T[m] = {arm: np.mean([a['arms'][l][arm]['auroc'] for l in SIX]) for arm, _ in ARMS if arm != 'EN'}
    T[m]['EN'] = a['en']['auroc']
    T[m]['_from'] = {l: a['arms'][l].get('wrong_lang_from') for l in SIX}
fails = []
rows = []
for arm, lab_ in ARMS:
    cells = []
    for m in MODELS:
        v = T[m][arm]; s = f3(v)
        if arm in ('reverse', 'en_en', 'en_scramble'): bad = f3(v) > f3(T[m]['EN'])
        elif arm in ('shift_rot', 'baseline', 'EN'): bad = False
        else: bad = f3(v) >= f3(T[m]['shift_rot'])
        if bad: s += r'$^{*}$'; fails.append((arm, SHORT[m], round(v - (T[m]['EN'] if arm in ('reverse', 'en_en', 'en_scramble') else T[m]['shift_rot']), 4)))
        if arm == 'shift_rot': s = r'\textbf{' + s + '}'
        cells.append(s)
    meanv = np.mean([T[m][arm] for m in MODELS])
    mean_s = r'\textbf{' + f3(meanv) + '}' if arm == 'shift_rot' else f3(meanv)
    rows.append(f'{lab_} & ' + ' & '.join(cells) + f' & {mean_s} \\\\' + (r' \midrule' if arm in ('baseline', 'wrong_layer') else ''))
_cm = {arm: float(np.mean([T[m][arm] for m in MODELS])) for arm, _ in ARMS}
N['controls'] = dict(mean={arm: round(float(np.mean([T[m][arm] for m in MODELS])), 3) for arm, _ in ARMS}, fails=fails,
                     share={arm: round(100 * (_cm[arm] - _cm['baseline']) / (_cm['shift_rot'] - _cm['baseline']), 1) for arm in ('shift', 'rotate', 'wrong_lang')},
                     wrong_lang_from=T['llama3b']['_from'])
W('controls', r'''\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l cccccccc c@{}}
\toprule
Arm & ''' + ' & '.join(SHORT[m] for m in MODELS) + r''' & Mean \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}}
\caption{Every control at three layers per language: held-out AUROC, mean over the six languages. The arms above the second rule are scored on the non-English claims and compared with \textsc{RoSh} in the same run; the last four are scored on the English claims and compared with the unmodified English AUROC. $^{*}$: the arm is not below its reference.}
\label{tab:controls}
\end{table*}''')

# ---------------- KLAR ----------------
K = J(os.path.join(REP, 'klar_bootstrap_noar.json'))
KN = dict(qwen3_8b='Qwen3-8B', llama31_8b='Llama-3.1-8B', aya_8b='Aya-Expanse-8B')
KD = os.path.join(REP, 'klar')
rows = []; N['klar'] = {}
fmt = lambda g, c: f'{g:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]'
for t in ['qwen3_8b', 'llama31_8b', 'aya_8b']:
    r = J(os.path.join(KD, f'rosh_klar_{t}_last_preds.json')); b = r['before']['acc']
    en = b['en'] * 100; base = np.mean([b[l] for l in K['langs']]) * 100
    k = K[f'acc/{t}']
    N['klar'][t] = dict(model=r['model'], en=round(en, 2), base=round(base, 2), n_test=r['n_test'],
                        **{meth: round(k[meth]['gain'], 2) for meth in ['rosh', 'orbit', 'nllb']})
    rows.append(f"{KN[t]} & {en:.1f} & {base:.1f} & " + ' & '.join(fmt(k[meth]['gain'], k[meth]['ci']) for meth in ['rosh', 'orbit', 'nllb']) + f" & {fmt(k['rosh_minus_orbit']['diff'], k['rosh_minus_orbit']['ci'])} \\\\")
k = K['acc/mean of 3 models']
rows.append(r'\midrule' + '\n' + 'Mean & & & ' + ' & '.join(fmt(k[meth]['gain'], k[meth]['ci']) for meth in ['rosh', 'orbit', 'nllb']) + f" & {fmt(k['rosh_minus_orbit']['diff'], k['rosh_minus_orbit']['ci'])} \\\\")
arf = J(os.path.join(KD, 'ar_format_split.json'))
N['klar']['arabic_cue_before_share'] = round(arf['share_cue_before_all'] * 100, 1)
W('klar', r'''\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l cc cccc@{}}
\toprule
& \multicolumn{2}{c}{Unmodified accuracy} & \multicolumn{4}{c}{Change in non-English accuracy (points) [95\% interval]} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-7}
Model & English & non-English & \textsc{RoSh} & ORBIT & NLLB & \textsc{RoSh} $-$ ORBIT \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}}
\caption{KLAR, held-out half, accuracy in \% averaged over Dutch, Russian and Chinese. Intervals: paired bootstrap over questions (10{,}000 resamples).}
\label{tab:klar}
\end{table*}''')

json.dump(N, open(os.path.join(OUT, 'appendix_numbers.json'), 'w', encoding='utf-8'), indent=1, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
print(json.dumps({k: N[k] for k in ['all', 'lowered_pairs', 'rosh_raised', 'same_start', 'overlap', 'subsets', 'candidates', 'orbit']}, indent=0, default=str)[:4000])
print('controls fails', N['controls']['fails']); print('map', {m: {k: v for k, v in N['map'][m].items() if k != 'stacks'} for m in N['map']}); print('klar', N['klar'])

"""Table 1 (main results) from the per-claim scores and boot_final.json. Prints the LaTeX table and writes
<out.json> with every number the results section uses (input of fig_gaps.py).
usage: python src/paper/main_table.py paper_results [results_numbers.json] > table.tex"""
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
R = sys.argv[1]; SD = os.path.join(R, 'scores')
M = ['llama3b', 'mistral7b', 'gemma9b', 'mistral24b', 'gemma27b', 'qwen32b', 'llama70b', 'deepseek67b']
NAME = dict(llama3b='Llama-3.2-3B', mistral7b='Mistral-7B', gemma9b='Gemma-2-9B', mistral24b='Mistral-Small-24B',
            gemma27b='Gemma-2-27B', qwen32b='Qwen2.5-32B', llama70b='Llama-3.3-70B', deepseek67b='DeepSeek-67B')
S6 = ['pt', 'pl', 'de', 'zh', 'ru', 'tr']
src = json.load(open(os.path.join(SD, 'SOURCES.json')))
B = json.load(open(os.path.join(R, 'boot_final.json')))
out = {}
T = {}
for m in M:
    r = np.load(os.path.join(SD, src['rosh'][m]), allow_pickle=True)
    y = r['y'][r['te']] if len(r['y']) != len(r['te']) else r['y']
    au = lambda s: float(roc_auc_score(y, s))
    o = np.load(os.path.join(SD, src['orbit'][m]), allow_pickle=True)
    n = np.load(os.path.join(SD, src['nllb'][m]), allow_pickle=True)
    ok = src['orbit_key'][m]
    T[m] = dict(en=au(r['base_te_en']),
                before=np.mean([au(r[f'base_te_{l}']) for l in S6]),
                rosh=np.mean([au(r[f'd3_te_{l}']) for l in S6]),
                orbit=np.mean([au(o[f'{ok}_te_{l}']) for l in S6]),
                nllb=np.mean([au(n[f'tt_{l}']) for l in S6]),
                before_orbit=np.mean([au(o[f'base_te_{l}']) for l in S6]),
                before_nllb=np.mean([au(n[f'orig_{l}']) for l in S6]))
mean = {k: float(np.mean([T[m][k] for m in M])) for k in T[M[0]]}
f3 = lambda v: f'{v:.3f}'
lines = [r'\begin{table}[t]', r'\centering', r'\small', r'\setlength{\tabcolsep}{4pt}',
         r'\resizebox{\columnwidth}{!}{%', r'\begin{tabular}{@{}lccccc@{}}', r'\toprule',
         r' & & \multicolumn{4}{c}{Non-English mean} \\ \cmidrule(l){3-6}',
         r'Model & English & Unmod. & \textsc{RoSh} & ORBIT & NLLB \\', r'\midrule']
for m in M + ['mean']:
    t = T[m] if m != 'mean' else mean
    best = max(('rosh', 'orbit', 'nllb'), key=lambda k: round(t[k], 3))
    cells = [f3(t['en']), f3(t['before'])] + [(r'\textbf{' + f3(t[k]) + '}') if round(t[k], 3) == round(t[best], 3) else f3(t[k])
                                               for k in ('rosh', 'orbit', 'nllb')]
    if m == 'mean':
        lines.append(r'\midrule')
    lines.append(f"{NAME.get(m, 'Mean')} & " + ' & '.join(cells) + r' \\')
c = B['claims']
pc = lambda k: f"{100 * c[k]['point']:.0f} [{100 * c[k]['lo']:.0f}, {100 * c[k]['hi']:.0f}]"
ic = lambda k: f"{c[k]['point']:.0f} [{c[k]['lo']:.0f}, {c[k]['hi']:.0f}]"
lines += [r'\midrule',
          r'\multicolumn{3}{@{}l}{Gap closed (\%)} & ' + ' & '.join(pc(f'{k}/closed') for k in ('rosh', 'orbit', 'nllb')) + r' \\',
          r'\multicolumn{3}{@{}l}{Lowered pairs (of 48)} & ' + ' & '.join(ic(f'{k}/lowered') for k in ('rosh', 'orbit', 'nllb')) + r' \\',
          r'\bottomrule', r'\end{tabular}}',
          r'\caption{Held-out AUROC of each model on the English claims and averaged over the six other languages, '
          r"unmodified and after each method; English is never modified. The three runs' unmodified scores agree within "
          r"0.001 except two pairs of Llama-3.2-3B (Section~\ref{sec:baselines}); the \textsc{RoSh} run's are shown. Bold: "
          r'the best non-English mean per row. Gap closed: Eq.~\eqref{eq:closed} over the eight models; lowered: '
          r'model--language pairs whose AUROC falls by more than 0.01. Brackets: 95\% paired bootstrap intervals over '
          r'the 750 held-out claims. Appendix~\ref{app:perlang} gives every language.}',
          r'\label{tab:main}', r'\end{table}']
print('\n'.join(lines))
out['table'] = {m: {k: float(v) for k, v in T[m].items()} for m in M}
out['mean'] = mean
gapb = {m: T[m]['en'] - T[m]['before'] for m in M}
out['gap_before'] = gapb
out['gap_after_rosh'] = {m: T[m]['en'] - T[m]['rosh'] for m in M}
out['gain'] = {k: {m: T[m][k] - T[m][('before' if k == 'rosh' else 'before_' + k)] for m in M} for k in ('rosh', 'orbit', 'nllb')}
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else 'results_numbers.json', 'w'), indent=1)

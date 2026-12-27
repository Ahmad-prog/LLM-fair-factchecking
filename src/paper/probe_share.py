"""Appendix table: the probe gap as a share of the answer gap, per model, at the per-language best
layers and at fixed depths, from paper_results/probe_compare_<m>.json (same definitions as
Section 3 and paper_numbers.py: share = probe gap / answer gap; the mean row is the mean probe gap over the mean
answer gap, as in Section 3; a fixed depth uses the candidate layer nearest to that fraction of L).
Usage: python src/paper/probe_share.py paper_results <out_dir>
Writes <frag_dir>/tab_probeshare.tex and <frag_dir>/probeshare_numbers.json."""
import json, sys, os
from statistics import mean

REP, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
M = [('llama3b', 'Llama-3.2-3B'), ('mistral7b', 'Mistral-7B'), ('gemma9b', 'Gemma-2-9B'),
     ('mistral24b', 'Mistral-Small-24B'), ('gemma27b', 'Gemma-2-27B'), ('qwen32b', 'Qwen2.5-32B'),
     ('llama70b', 'Llama-3.3-70B'), ('deepseek67b', 'DeepSeek-67B')]
SIX = ['pt', 'pl', 'de', 'zh', 'ru', 'tr']
DEPTHS = [0.4, 0.5, 0.6, 0.7, 0.8]

D = {m: json.load(open(os.path.join(REP, f'probe_compare_{m}.json'), encoding='utf-8')) for m, _ in M}


def nearest(m, f):
    return min(D[m]['candidates'], key=lambda k: (abs(k - f * D[m]['L']), k))


def gaps(m, layer=None):
    """(probe gap, answer gap); layer=None reads each language at its own best layer."""
    P = D[m]['per_lang']
    pv = (lambda l: P[l]['probe_best']) if layer is None else (lambda l: P[l]['probe_by_layer'][str(layer)])
    return pv('en') - mean(pv(l) for l in SIX), P['en']['baseline'] - mean(P[l]['baseline'] for l in SIX)


rows, num = [], {'models': {}}
cols = {'best': lambda m: None, 'enbest': lambda m: D[m]['per_lang']['en']['probe_best_layer']}
cols.update({f'd{int(f * 100)}': (lambda f: (lambda m: nearest(m, f)))(f) for f in DEPTHS})
order = ['best'] + [f'd{int(f * 100)}' for f in DEPTHS] + ['enbest']
for m, name in M:
    P = D[m]['per_lang']
    pg, ag = gaps(m)
    sh = {c: gaps(m, cols[c](m))[0] / ag for c in order}
    nep = mean(P[l]['probe_best'] for l in SIX); ena = P['en']['baseline']
    num['models'][m] = {'answer_gap': ag, 'probe_gap': pg, 'share': sh, 'nonen_probe': nep, 'en_answer': ena}
    cells = [f'{ag:.3f}', f'{pg:.3f}'] + [f'{100 * sh[c]:.0f}' for c in order] + [f'{nep:.3f}', f'{ena:.3f}']
    rows.append(f"{name} & {' & '.join(cells)} \\\\")

# mean row: mean probe gap over mean answer gap, per column (as in Section 3)
AG = mean(num['models'][m]['answer_gap'] for m, _ in M)
mean_sh = {c: mean(gaps(m, cols[c](m))[0] for m, _ in M) / AG for c in order}
PG = mean(num['models'][m]['probe_gap'] for m, _ in M)
NEP = mean(num['models'][m]['nonen_probe'] for m, _ in M); ENA = mean(num['models'][m]['en_answer'] for m, _ in M)
num['mean'] = {'answer_gap': AG, 'probe_gap': PG, 'share': mean_sh, 'nonen_probe': NEP, 'en_answer': ENA}
fixed = [mean(gaps(m, nearest(m, f / 100))[0] for m, _ in M) / AG for f in range(50, 81)]
num['mean']['fixed_50_80'] = [min(fixed), max(fixed)]
mcells = [f'{AG:.3f}', f'{PG:.3f}'] + [f'{100 * mean_sh[c]:.0f}' for c in order] + [f'{NEP:.3f}', f'{ENA:.3f}']

tex = r'''\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}l cc c ccccc c cc@{}}
\toprule
 & & & \multicolumn{7}{c}{Probe gap as a share of the answer gap (\%)} & & \\ \cmidrule(lr){4-10}
 & Answer & Probe & Per-language & \multicolumn{5}{c}{Fixed depth} & English-best & Non-English & English \\ \cmidrule(lr){5-9}
Model & gap & gap & best layers & 40\% & 50\% & 60\% & 70\% & 80\% & layer & probe & answer \\
\midrule
''' + '\n'.join(rows) + r'''
\midrule
Mean & ''' + ' & '.join(mcells) + r''' \\
\bottomrule
\end{tabular}
\caption{The probe gap by model (Section~\ref{sec:probe}). Probe gap: English probe AUROC minus the mean over the six other languages, with each language read at its own best layer (chosen on held-out scores). The share columns divide a probe gap by the answer gap: at the per-language best layers, at the candidate layer nearest to a fixed fraction of the depth (no choice), and at the layer where the model's English probe is best. A share above 100 means the probe loses more than the answer outside English; where the answer gap is as small as Qwen2.5-32B's (0.005), shares are noisy. Mean row: the mean probe gap over the mean answer gap. Last two columns: the non-English probe at the per-language best layers, and the English answer. Answer gaps come from the probe runs; they match Table~\ref{tab:main} within 0.001 except on Llama-3.2-3B (0.081 against 0.074), whose chat template writes the run date into the prompt (Appendix~\ref{app:baselines}).}
\label{tab:probeshare}
\end{table*}
'''
open(os.path.join(OUT, 'tab_probeshare.tex'), 'w', encoding='utf-8', newline='\n').write(tex)
json.dump(num, open(os.path.join(OUT, 'probeshare_numbers.json'), 'w', encoding='utf-8', newline='\n'), indent=1)
print('mean shares', {c: round(100 * v, 1) for c, v in mean_sh.items()}, 'fixed 50-80', [round(100 * x, 1) for x in fixed and num['mean']['fixed_50_80']])
for m, _ in M:
    x = num['models'][m]
    print(m, 'share best %.0f' % (100 * x['share']['best']), 'nonen probe %.3f > en answer %.3f: %s' % (x['nonen_probe'], x['en_answer'], x['nonen_probe'] > x['en_answer']))

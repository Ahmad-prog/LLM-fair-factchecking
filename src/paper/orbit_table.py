"""Appendix table: every ORBIT setting against RoSh, from orbit_ladder_numbers.json.
Usage: python src/paper/orbit_table.py paper_results/perlang_full/orbit_ladder_numbers.json <out_dir>   (writes tab_orbitladder.tex)"""
import json, sys, os
N = json.load(open(sys.argv[1], encoding='utf-8')); OUT = sys.argv[2]
M = [('llama3b', 'Llama-3B'), ('mistral7b', 'Mistral-7B'), ('gemma9b', 'Gemma-9B'), ('mistral24b', 'Mistral-24B'),
     ('gemma27b', 'Gemma-27B'), ('qwen32b', 'Qwen-32B'), ('llama70b', 'Llama-70B'), ('deepseek67b', 'DeepSeek-67B')]
COLS = ['grid', 'orbit', 'perlang', 'rosh']
def g(x): return f'{x:+.3f}'.replace('+', '$+$').replace('-', '$-$') if abs(x) >= 0.0005 else '0.000'
def lam(v): return ('%g' % v)
rows = []
for m, name in M:
    gains = [N['per_model_gain'][c][m] for c in COLS]
    best = max(gains)
    cells = [(r'\textbf{' + g(x) + '}') if abs(x - best) < 5e-4 else g(x) for x in gains]
    I = N['info'][m]; ls = I['perlang_lams']
    rng = lam(ls[0]) if len(ls) == 1 else f'{lam(ls[0])}--{lam(ls[-1])}'
    rows.append(f"{name} & {' & '.join(cells)} & {rng} & {I['settings_perlang'][0]}--{I['settings_perlang'][1]} & {I['settings_rosh']} \\\\")
def cl(c):
    x = N['methods'][c]; return f"{x['closed']:.0f} [{x['closed_ci'][0]:.0f}, {x['closed_ci'][1]:.0f}]"
def lo(c): return f"{N['methods'][c]['lowered']:.0f}"
tex = r'''\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l cccc c cc@{}}
\toprule
 & \multicolumn{3}{c}{ORBIT} & & & \multicolumn{2}{c}{Settings compared per language} \\ \cmidrule(lr){2-4}\cmidrule(l){7-8}
Model & Own grid & Per model & Per language & \textsc{RoSh} & Strengths (per language) & ORBIT per language & \textsc{RoSh} \\
\midrule
''' + '\n'.join(rows) + r'''
\midrule
Gap closed (\%) & ''' + ' & '.join(cl(c) for c in COLS) + r''' & & & \\
Lowered pairs (of 48) & ''' + ' & '.join(lo(c) for c in COLS) + r''' & & & \\
\bottomrule
\end{tabular}}
\caption{Every ORBIT setting against \textsc{RoSh} on the held-out half: gain in mean non-English AUROC over the unmodified model of each method's own run (bold: the largest per row), the share of the gap closed (Eq.~\eqref{eq:closed}; 95\% paired bootstrap intervals over claims) and the lowered model--language pairs. Own grid: one layer and one strength per model, with strengths from ORBIT's grid of 0.05 to 0.5 only (the ORBIT paper uses 0.05). Per model: the main baseline of Table~\ref{tab:main}, strengths up to 500. Per language: a layer and a strength for each language, strengths up to 500; the strengths column gives the range of its choices. Settings compared: candidate settings scored on fold B for each language, layer and strength for ORBIT, layer for \textsc{RoSh}.}
\label{tab:orbitladder}
\end{table*}'''
open(os.path.join(OUT, 'tab_orbitladder.tex'), 'w', encoding='utf-8', newline='\n').write(tex + '\n')
print('written')

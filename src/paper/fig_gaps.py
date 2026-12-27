"""Figure: each model's gap before and after RoSh, ORBIT and NLLB (held-out half, six languages).
Usage: python src/paper/fig_gaps.py paper_results/boot_final.json fig_gaps.pdf
Data: boot_final.json 'table' (the numbers behind Table 1 and Eq. closed). Gap = English AUROC minus
the mean AUROC over the six non-English languages, each method against its own run (as in Eq. closed);
'unmodified' is the RoSh run's, as in Table 1. Palette: dataviz default slots 1-3 (validated all-pairs);
shapes differ so the figure reads without colour (orange and aqua are below 3:1 contrast: legend kept).
"""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T = json.load(open(sys.argv[1], encoding='utf-8'))['table']
MODELS = [('llama3b', 'Llama-3.2-3B'), ('mistral7b', 'Mistral-7B'), ('gemma9b', 'Gemma-2-9B'),
          ('mistral24b', 'Mistral-Small-24B'), ('gemma27b', 'Gemma-2-27B'), ('qwen32b', 'Qwen2.5-32B'),
          ('llama70b', 'Llama-3.3-70B'), ('deepseek67b', 'DeepSeek-67B')]
SIX = ['pt', 'pl', 'de', 'zh', 'ru', 'tr']

def gap(meth, m, when):
    return T[f'{meth}/{m}/en'] - sum(T[f'{meth}/{m}/{when}/{l}'] for l in SIX) / 6

rows = sorted(MODELS, key=lambda x: gap('rosh', x[0], 'before'))   # largest gap on top
STY = [('rosh', 'RoSh', '#257de0', 'o', 3, 0.0), ('orbit', 'ORBIT', '#f47230', 's', 2, 0.22), ('nllb', 'NLLB', '#00b894', '^', 2, -0.22)]
# each method sits slightly above or below its row, so equal values (Llama-3.2-3B: RoSh 0.030, NLLB 0.030) stay visible

plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.edgecolor': '#999999', 'axes.linewidth': 0.6, 'xtick.color': '#444444', 'ytick.color': '#191919',
                     'xtick.major.width': 0.6, 'ytick.major.size': 0})
fig, ax = plt.subplots(figsize=(3.03, 2.25))
ax.axvline(0, color='#666666', lw=0.8, zorder=1)
ax.grid(axis='x', color='#e6e6e6', lw=0.5, zorder=0)
out = {}
for y, (m, name) in enumerate(rows):
    b = gap('rosh', m, 'before')
    after = {k: gap(k, m, 'after') for k, *_ in STY}
    ax.scatter([b], [y], s=26, facecolor='white', edgecolor='#666666', lw=1.0, zorder=3)
    for k, lab, c, mk, z, dy in STY:
        ax.plot([b, after[k]], [y, y + dy], color='#d0d0d0', lw=0.6, zorder=1)
        ax.scatter([after[k]], [y + dy], s=26 if mk != '^' else 30, color=c, marker=mk, edgecolor='white', lw=0.6, zorder=2 + z)
    out[name] = dict(before=round(b, 4), **{k: round(v, 4) for k, v in after.items()})
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([n for _, n in rows])
ax.set_ylim(-0.6, len(rows) - 0.35)
ax.set_xlim(-0.02, 0.118)
ax.set_xticks([0, 0.025, 0.05, 0.075, 0.1])
ax.set_xticklabels(['0', '0.025', '0.050', '0.075', '0.100'])
ax.set_xlabel('Gap: English AUROC minus non-English mean', color='#191919')
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
h = [plt.Line2D([], [], ls='', marker='o', ms=4.6, mfc='white', mec='#666666', mew=1.0, label='Unmodified')]
h += [plt.Line2D([], [], ls='', marker=mk, ms=4.8, color=c, mec='white', mew=0.5, label=lab) for k, lab, c, mk, z, dy in STY]
ax.legend(handles=h, loc='lower right', frameon=False, fontsize=7, handletextpad=0.2, borderaxespad=0.2,
          labelspacing=0.35, ncol=1)
ax.text(0.001, len(rows) - 0.42, 'English level', fontsize=6.5, color='#666666', ha='left', va='bottom')
fig.tight_layout(pad=0.2)
fig.savefig(sys.argv[2], bbox_inches='tight', pad_inches=0.02)
fig.savefig(sys.argv[2].replace('.pdf', '.png'), dpi=200, bbox_inches='tight', pad_inches=0.02)
print(json.dumps(out, indent=0))

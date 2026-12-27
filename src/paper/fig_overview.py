"""Figure 1: overview of RoSh, fit stage and test stage (a schematic; no data points are drawn).
Usage: python src/paper/fig_overview.py fig_overview.pdf
Real details only: Mistral-7B (32 layers, 0-31), Portuguese, the three layers RoSh selects for it
(18, 16, 12 in the order chosen; Table tab:layers), folds of 375, and a held-out claim of the data
(bm8_parallel.json id 1420, "Laos compartilha fronteira com Camboja.", true). No score is shown:
the paper measures AUROC, not single verdicts.
"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, BLUE_T, INK, INK2, GRAY_F, GRAY_E = '#257de0', '#e3eefb', '#191919', '#555555', '#f4f4f4', '#9a9a9a'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
                     'mathtext.bf': 'Arial:bold'})
W, H = 6.3, 2.05
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

def box(x, y, w, h, text, fill=GRAY_F, edge=GRAY_E, color=INK, size=6.8, weight='normal', lw=0.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.05', fc=fill, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', color=color, fontsize=size, weight=weight,
            linespacing=1.25)
    return (x, y, w, h)

def arrow(x0, y0, x1, y1, color=INK2, ls='-', lw=0.8, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}'))

# ---------------- (a) fit ----------------
FS = 6.3
ax.text(0.05, 1.95, '(a) Fit, once per language, on the 750 fit claims (here Mistral-7B, Portuguese)', fontsize=7.2,
        weight='bold', color=INK, va='center')
ya, ha = 1.22, 0.56
spec = [(1.06, '750 fit claims,\nPortuguese + English,\ntwo folds of 375', {}),
        (1.08, 'Frozen model:\nstate $h$ at the answer\nposition, every\ncandidate layer', {}),
        (1.04, 'Fit on fold A:\nmeans $\\mu_{pt}$, $\\mu_{en}$,\nrotation $R = UV^{\\top}$\n(Procrustes)', dict(fill=BLUE_T, edge=BLUE)),
        (1.04, 'Score by AUROC\non fold B; keep the\nbest layer, refit\non all 750', {}),
        (1.04, 'After three rounds:\nPortuguese layers\n18, 16, 12', dict(fill=BLUE, edge=BLUE, color='white', weight='bold'))]
gap = (W - 0.1 - sum(w for w, *_ in spec)) / (len(spec) - 1)
A = []; x = 0.05
for w, t, kw in spec:
    A.append(box(x, ya, w, ha, t, size=FS, **kw)); x += w + gap
for (x0, y0, w0, h0), (x1, *_) in zip(A[:-1], A[1:]):
    arrow(x0 + w0 + 0.03, y0 + h0 / 2, x1 - 0.03, y0 + h0 / 2)
# repeat: the next round searches again with the chosen maps in place
a3, a4 = A[2], A[3]
arrow(a4[0] + a4[2] / 2, ya - 0.03, a3[0] + a3[2] / 2, ya - 0.03, rad=-0.25)
ax.text(a4[0] + a4[2] / 2 + 0.08, ya - 0.12, 'repeat with the chosen\nmaps in place', fontsize=5.9,
        color=INK2, ha='left', va='center', linespacing=1.1)

# ---------------- (b) test ----------------
ax.text(0.05, 0.9, "(b) Test: the claim's language selects its three layers; one forward pass of the frozen model",
        fontsize=7.2, weight='bold', color=INK, va='center')
yb, hb = 0.06, 0.44
box(0.05, yb, 1.2, hb, '\u201cLaos compartilha\nfronteira com Camboja.\u201d\nheld-out claim, pt', size=FS)
chain = [('Layers\n0–11', 0.44, 0), ('12', 0.4, 1), ('13–15', 0.42, 0), ('16', 0.4, 1), ('17', 0.3, 0),
         ('18', 0.4, 1), ('Layers\n19–31', 0.46, 0), ('Output head\n$s = z_{TRUE} - z_{FALSE}$', 1.16, 0)]
x = 1.25 + 0.17; prev = (1.25, yb + hb / 2); rosh_x = []
for text, w, is_rosh in chain:
    arrow(prev[0] + 0.03, prev[1], x - 0.03, yb + hb / 2)
    if is_rosh:
        box(x, yb, w, hb, f'{text}\nRoSh', fill=BLUE, edge=BLUE, color='white', weight='bold', size=FS)
        rosh_x.append(x + w / 2)
    else:
        box(x, yb, w, hb, text, size=FS)
    prev = (x + w, yb + hb / 2); x += w + 0.12
# the edit applied at each RoSh layer
ly = yb + hb + 0.1
ax.plot([rosh_x[0], rosh_x[-1]], [ly, ly], color=BLUE, lw=0.7)
for rx in rosh_x:
    ax.plot([rx, rx], [yb + hb + 0.015, ly], color=BLUE, lw=0.7)
ax.text((rosh_x[0] + rosh_x[-1]) / 2, ly + 0.1, 'at the answer position:  $h \\leftarrow (h - \\mu_{pt})\\,R + \\mu_{en}$'
        ',  no weight changed', fontsize=6.5, color=INK, ha='center', va='center')
fig.savefig(sys.argv[1])
fig.savefig(sys.argv[1].replace('.pdf', '.png'), dpi=220)
print('ok')

"""Why three layers (Section 4): how much of the fold-B gain each greedy round brings, per model and on average.
For each model, the unmodified fold-B AUROC (mean over the six languages) and the fold-B rank score after rounds 1, 2
and 3 of RoSh's layer search (lookup_<run>.json 'stages'); a round's increment is its score minus the previous one.
Usage: python src/paper/depth_foldB.py paper_results [paper_results/perlang_full/depth_foldB.json]"""
import json, os, sys
import numpy as np
R = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, 'perlang_full', 'depth_foldB.json')
SC = os.path.join(R, 'scores')
SRC = json.load(open(os.path.join(SC, 'SOURCES.json'), encoding='utf-8'))
M = ['llama3b', 'mistral7b', 'gemma9b', 'mistral24b', 'gemma27b', 'qwen32b', 'llama70b', 'deepseek67b']
SIX = ['pt', 'pl', 'de', 'zh', 'ru', 'tr']
mean = lambda x: sum(x) / len(x)


def auc(s, y):
    r = np.argsort(np.argsort(s, kind='mergesort')) + 1; p = y.sum(); n = len(y) - p
    return ((r * y).sum() - p * (p + 1) / 2) / (p * n)


agg = np.zeros(3); res = {}
for m in M:
    z = np.load(os.path.join(SC, SRC['rosh'][m]))
    r = json.load(open(os.path.join(SC, SRC['rosh'][m].replace('scores_', 'lookup_').replace('.npz', '.json')), encoding='utf-8'))
    tr = z['tr']; yall = z['y']; yt = (yall[tr] if len(yall) > len(tr) else yall).astype(int)
    B = np.arange(len(tr) // 2, len(tr))                       # fold B = second half of the fit half
    fb0 = mean([auc(z[f'base_tr_{l}'][B], yt[B]) for l in SIX])
    st = r['stages']; fb = [mean([st[f'stage{k}'][l]['rank_score'] for l in SIX]) for k in (1, 2, 3)]
    g = np.array([fb[0] - fb0, fb[1] - fb[0], fb[2] - fb[1]]); agg += g / len(M)
    res[m] = dict(foldB_unmod=fb0, foldB_rounds=fb, increments=g.tolist())
    print(f'{m:12s} unmod {fb0:.4f} rounds {[round(x, 4) for x in fb]} increments {np.round(g, 4).tolist()} '
          f'shares {np.round(100 * g / g.sum()).astype(int).tolist()}')
print('mean increments', np.round(agg, 4).tolist(), 'shares %', np.round(100 * agg / agg.sum(), 1).tolist())
json.dump(dict(per_model=res, mean_increments=agg.tolist(), mean_shares=(agg / agg.sum()).tolist()),
          open(OUT, 'w', encoding='utf-8'), indent=1)

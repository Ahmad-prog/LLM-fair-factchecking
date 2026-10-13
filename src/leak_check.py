"""Review M6: overlap between the fit and held-out halves of the paper's split (RandomState(0)), and the
RoSh gain on held-out claims whose subject never occurs in the fit half, from the split-0 re-run's
per-claim scores (results/scores_rs0_<m>.npz; seed 0 = the paper's split). 2,000 bootstrap resamples."""
import os, json, numpy as np
from sklearn.metrics import roc_auc_score as A
d = json.load(open('data/bm8_parallel.json', encoding='utf-8'))
N = len(d); perm = np.random.RandomState(0).permutation(N); tr, te = perm[:N // 2], perm[N // 2:]
subj = [x['subject'].strip().lower() for x in d]
obj = [(x['answer_en'] if x['label'] == 1 else x['distractor_en']).strip().lower() for x in d]
tr_s = {subj[i] for i in tr}
pairs = {(subj[i], obj[i]) for i in tr} | {(obj[i], subj[i]) for i in tr}
shared = np.array([subj[i] in tr_s for i in te])
pair = np.array([(subj[i], obj[i]) in pairs for i in te])
twins = sum(1 for i in te for j in tr if d[i]['bmlama_row'] == d[j]['bmlama_row'])
print(f'held-out {len(te)}: subject also in fit half {shared.sum()} ({shared.mean()*100:.0f}%); '
      f'same or reversed subject-object pair {pair.sum()}; same BMLAMA fact on both sides {twins}')
clean = ~shared
NE = ['pt', 'pl', 'de', 'ar', 'zh', 'ru', 'tr']
rs = np.random.RandomState(0)
rows = []
for m in ['llama3b', 'mistral7b', 'gemma9b', 'mistral24b', 'gemma27b', 'qwen32b', 'llama70b', 'deepseek67b']:
    f = f'results/scores_rs0_{m}.npz'
    if not os.path.exists(f):
        continue
    z = np.load(f)
    if 'd3_te_pt' not in z.files:
        continue
    assert (z['te'] == te).all()
    y = z['y'][te]

    def gain(ix):
        return np.mean([A(y[ix], z[f'd3_te_{l}'][ix]) - A(y[ix], z[f'base_te_{l}'][ix]) for l in NE])
    ia = np.arange(len(te)); ic = np.where(clean)[0]
    g_all, g_clean = gain(ia), gain(ic)
    bs = [gain(rs.choice(ic, len(ic))) for _ in range(2000)]
    rows.append((m, g_all, g_clean, np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    print(f'{m:12s} gain all {g_all:+.3f} | no shared subject (n={len(ic)}) {g_clean:+.3f} '
          f'[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]', flush=True)
if rows:
    print(f'mean over {len(rows)} models: all {np.mean([r[1] for r in rows]):+.3f} | '
          f'no shared subject {np.mean([r[2] for r in rows]):+.3f}')

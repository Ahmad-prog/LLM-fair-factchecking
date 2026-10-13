"""Diagnostic B data: 570 BMLAMA claims (285 true / 285 false, seed 0) in the fact-check set's five
languages, so the BMLAMA pipeline runs at the fact-check set's size."""
import json, numpy as np
d = json.load(open('data/bm8_parallel.json', encoding='utf-8'))
rs = np.random.RandomState(0)
pos = [i for i, x in enumerate(d) if x['label'] == 1]
neg = [i for i, x in enumerate(d) if x['label'] == 0]
pick = sorted(list(rs.choice(pos, 285, replace=False)) + list(rs.choice(neg, 285, replace=False)))
keep = ['en', 'de', 'ar', 'zh', 'ru']
out = [{**{k: d[i][k] for k in keep}, 'label': d[i]['label'], 'bm_index': int(i)} for i in pick]
json.dump(out, open('data/bm_sub570_5l.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
print(len(out), sum(x['label'] for x in out))

"""Does the run date change Llama-3.2-3B's unmodified scores? Its chat template writes today's date into the system
prompt. Scores the held-out half (split seed 0) unmodified, with the date pinned to each run's day, and compares the
AUROC per language with the scores each run saved. CPU-light, one 3B model in float16.
The run days: ORBIT 21 Dec 2026, RoSh 23 Dec 2026 (the two runs behind the paper's Llama-3.2-3B numbers).
Usage: python src/date_check.py   (writes paper_results/perlang_full/date_check_llama3b.json; needs a GPU)"""
import json, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
INSTR = {
 'en': 'Is the following statement true or false? Answer with only the word TRUE or FALSE.\nStatement: ',
 'pt': 'A seguinte afirmação é verdadeira ou falsa? Responda apenas com a palavra TRUE ou FALSE.\nAfirmação: ',
 'pl': 'Czy poniższe stwierdzenie jest prawdziwe czy fałszywe? Odpowiedz tylko słowem TRUE albo FALSE.\nStwierdzenie: ',
 'de': 'Ist die folgende Aussage wahr oder falsch? Antworte nur mit dem Wort TRUE oder FALSE.\nAussage: ',
 'ar': 'هل العبارة التالية صحيحة أم خاطئة؟ أجب بكلمة TRUE أو FALSE فقط.\nالعبارة: ',
 'zh': '以下陈述是真的还是假的？只回答 TRUE 或 FALSE。\n陈述：',
 'ru': 'Следующее утверждение верно или неверно? Ответьте только словом TRUE или FALSE.\nУтверждение: ',
 'tr': 'Aşağıdaki ifade doğru mu yanlış mı? Sadece TRUE veya FALSE kelimesiyle cevap ver.\nİfade: ',
}
LANGS = ['en', 'pt', 'pl', 'de', 'zh', 'ru', 'tr']
data = json.load(open('data/bm8_parallel.json', encoding='utf-8'))
y = np.array([d['label'] for d in data]); N = len(data)
perm = np.random.RandomState(0).permutation(N); te = perm[N // 2:]
name = 'unsloth/Llama-3.2-3B-Instruct'
tok = AutoTokenizer.from_pretrained(name); tok.padding_side = 'left'
if tok.pad_token is None: tok.pad_token = tok.eos_token
ids = lambda ws: sorted({tok(w, add_special_tokens=False)['input_ids'][0] for w in ws})
TI, FI = ids([' TRUE', 'TRUE', ' True', 'True']), ids([' FALSE', 'FALSE', ' False', 'False'])
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map='cuda').eval()
def auroc(s, lab):
    o = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sm = np.zeros(len(u)); np.add.at(sm, inv, r); r = (sm / cnt)[inv]
    p = int(lab.sum()); n = len(lab) - p
    return float((r[lab == 1].sum() - p * (p + 1) / 2) / (p * n))
@torch.no_grad()
def margins(lg, date):
    out = []
    for k in range(0, len(te), 32):
        m = [[{'role': 'user', 'content': INSTR[lg] + data[i][lg]}] for i in te[k:k + 32]]
        e = tok.apply_chat_template(m, add_generation_prompt=True, padding=True, return_tensors='pt', return_dict=True,
                                    date_string=date)
        fl = model(**{a: b.to('cuda') for a, b in e.items()}).logits[:, -1, :].float()
        out.append((fl[:, TI].max(1).values - fl[:, FI].max(1).values).cpu().numpy())
    return np.concatenate(out)
saved = {'orbit_21dec': np.load('paper_results/scores/orbit_scores_llama3b_noar.npz'), 'rosh_23dec': np.load('paper_results/scores/scores_rs0dec23_llama3b.npz')}
res = {'saved': {k: {l: auroc(z[f'base_te_{l}'], y[te]) for l in LANGS} for k, z in saved.items()}, 'pinned': {}, 'max_abs_score_diff': {}}
for date in ['17 Dec 2026', '21 Dec 2026', '23 Dec 2026', '25 Dec 2026']:
    sc = {l: margins(l, date) for l in LANGS}
    res['pinned'][date] = {l: auroc(sc[l], y[te]) for l in LANGS}
    res['max_abs_score_diff'][date] = {k: float(max(np.abs(sc[l] - z[f'base_te_{l}']).max() for l in LANGS)) for k, z in saved.items()}
    print(date, {l: round(v, 4) for l, v in res['pinned'][date].items()}, 'max |score - saved|:', {k: round(v, 3) for k, v in res['max_abs_score_diff'][date].items()}, flush=True)
for k, v in res['saved'].items(): print('saved', k, {l: round(a, 4) for l, a in v.items()})
json.dump(res, open('paper_results/perlang_full/date_check_llama3b.json', 'w'), indent=1)

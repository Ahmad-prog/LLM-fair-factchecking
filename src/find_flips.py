#!/usr/bin/env python3
"""Find claims the model judges correctly in English and wrongly in another language.

Same claim, same model, same weights - only the language of the prompt changes. Verdicts
are read at each language's median operating point, fitted on the training half, and only
the held-out half is searched, so these are the same items the headline numbers describe.

Writes results/flips_<tag>.json
"""
import os, json, argparse, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--data', default='data/bm8_parallel.json')
ap.add_argument('--bs', type=int, default=24)
ap.add_argument('--dtype', default='float16', choices=['float16', 'bfloat16'])
ap.add_argument('--load_4bit', action='store_true')
ap.add_argument('--no_remote_code', action='store_true')
args = ap.parse_args()

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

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

data = json.load(open(args.data, encoding='utf-8'))
LANGS = [k for k in INSTR if k in data[0]]
NONEN = [l for l in LANGS if l != 'en']
y = np.array([d['label'] for d in data])
N = len(data)
TRC = not args.no_remote_code


def load_tokenizer(name, trc):
    probe = [d[l] for l in LANGS for d in data[:1]]

    def roundtrips(t):
        try:
            return all(t.decode(t(x, add_special_tokens=False)['input_ids']).strip() == x.strip()
                       for x in probe)
        except Exception:
            return False

    t = AutoTokenizer.from_pretrained(name, trust_remote_code=trc)
    if roundtrips(t):
        return t
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast
    tf = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(name, 'tokenizer.json'),
        bos_token=getattr(t, 'bos_token', None), eos_token=getattr(t, 'eos_token', None),
        pad_token=getattr(t, 'pad_token', None) or getattr(t, 'eos_token', None))
    if tf.chat_template is None:
        tf.chat_template = t.chat_template
    if not roundtrips(tf):
        raise RuntimeError('no tokenizer round-trips this data')
    print(f'[{args.tag}] tokenizer fallback in use', flush=True)
    return tf


tok = load_tokenizer(args.model, TRC)
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
DT = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[args.dtype]
kw = dict(torch_dtype=DT, device_map='cuda', trust_remote_code=TRC)
if args.load_4bit:
    kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,
                                                   bnb_4bit_compute_dtype=DT,
                                                   bnb_4bit_quant_type='nf4')
model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
DEV = model.device


def ids_for(ws):
    out = []
    for w in ws:
        t = tok(w, add_special_tokens=False)['input_ids']
        if t:
            out.append(t[0])
    return sorted(set(out))


TRUE_IDS = ids_for([' TRUE', 'TRUE', ' True', 'True'])
FALSE_IDS = ids_for([' FALSE', 'FALSE', ' False', 'False'])


def chunks(s, b):
    for i in range(0, len(s), b):
        yield s[i:i + b]


def enc(st, lg):
    m = [[{'role': 'user', 'content': INSTR[lg] + s}] for s in st]
    e = tok.apply_chat_template(m, add_generation_prompt=True, padding=True,
                                return_tensors='pt', return_dict=True)
    return {k: v.to(DEV) for k, v in e.items()}


def mg(fl):
    fl = fl.float()
    return (fl[:, TRUE_IDS].max(1).values - fl[:, FALSE_IDS].max(1).values).cpu().numpy()


@torch.no_grad()
def margins(lg, idx):
    st = [data[i][lg] for i in idx]
    return np.concatenate([mg(model(**enc(c, lg)).logits[:, -1, :]) for c in chunks(st, args.bs)])


rng = np.random.RandomState(0)
perm = rng.permutation(N)
tr, te = perm[:N // 2], perm[N // 2:]

M_TR, M_TE = {}, {}
for lg in LANGS:
    M_TR[lg] = margins(lg, tr)
    M_TE[lg] = margins(lg, te)
    print(f'[{args.tag}] {lg} scored', flush=True)

THR = {lg: float(np.median(M_TR[lg])) for lg in LANGS}
V = {lg: (M_TE[lg] > THR[lg]).astype(int) for lg in LANGS}   # 1 = model says TRUE
RIGHT = {lg: (V[lg] == y[te]) for lg in LANGS}

flips = []
for pos, i in enumerate(te):
    if not RIGHT['en'][pos]:
        continue                       # English must be correct for this to be a flip
    wrong = [l for l in NONEN if not RIGHT[l][pos]]
    if not wrong:
        continue
    rec = dict(id=int(data[i]['id']), label=int(y[te][pos]),
               subject=data[i].get('subject'), answer_en=data[i].get('answer_en'),
               en_text=data[i]['en'], en_margin=float(M_TE['en'][pos]),
               n_wrong=len(wrong), wrong=[])
    for l in wrong:
        rec['wrong'].append(dict(lang=l, text=data[i][l],
                                 margin=float(M_TE[l][pos]),
                                 verdict='TRUE' if V[l][pos] else 'FALSE'))
    rec['en_verdict'] = 'TRUE' if V['en'][pos] else 'FALSE'
    # how far the two verdicts sit from their own decision thresholds: a big number means
    # the model was confident both times, in opposite directions
    rec['confidence_gap'] = float(min(abs(M_TE['en'][pos] - THR['en']),
                                      *[abs(M_TE[w['lang']][pos] - THR[w['lang']])
                                        for w in rec['wrong']]))
    flips.append(rec)

flips.sort(key=lambda r: (-r['n_wrong'], -r['confidence_gap']))
out = dict(model=args.model, tag=args.tag, n_test=len(te),
           thresholds=THR, n_flips=len(flips),
           en_acc=float(RIGHT['en'].mean()),
           per_lang_flip_rate={l: float((RIGHT['en'] & ~RIGHT[l]).mean()) for l in NONEN},
           flips=flips)
os.makedirs('results', exist_ok=True)
json.dump(out, open(f'results/flips_{args.tag}.json', 'w'), indent=1, ensure_ascii=False)
print(f'[{args.tag}] English correct on {RIGHT["en"].sum()}/{len(te)} held-out claims; '
      f'{len(flips)} of those flip in at least one other language', flush=True)
for l in NONEN:
    print(f'   {l}: {int((RIGHT["en"] & ~RIGHT[l]).sum())} flips', flush=True)

#!/usr/bin/env python3
"""Pivot NLLB baseline as in ORBIT (ICLR 2027, Sec. 5.1 and App. F.2): every non-English BMLAMA claim translated
back into English with NLLB-200 distilled 600M, beam search with 4 beams, repetition penalty 1.15, no repeated
trigram. ORBIT chunks long evidence passages into ~80-word pieces; our claims are one short sentence, so no chunking.
The model then judges the English translation with the English prompt (src/rb_score_bt.py --modes orig,tt).

Writes data/bm8_backtr600.json             1,500 dicts {lang: English translation} for pt pl de ar zh ru tr
       results/nllb600_backtr_quality.json  per language: exact match with the original English claim, mean chrF
"""
import os, re, json, argparse, collections
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

ap = argparse.ArgumentParser()
ap.add_argument('--bs', type=int, default=64)
args = ap.parse_args()

MT = 'facebook/nllb-200-distilled-600M'
CODES = {'pt': 'por_Latn', 'pl': 'pol_Latn', 'de': 'deu_Latn', 'ar': 'arb_Arab',
         'zh': 'zho_Hans', 'ru': 'rus_Cyrl', 'tr': 'tur_Latn'}
SRC, OUT, QOUT = 'data/bm8_parallel.json', 'data/bm8_backtr600.json', 'results/nllb600_backtr_quality.json'
tok = AutoTokenizer.from_pretrained(MT)
mt = AutoModelForSeq2SeqLM.from_pretrained(MT, torch_dtype=torch.float16).cuda().eval()
EN_ID = tok.convert_tokens_to_ids('eng_Latn')


@torch.no_grad()
def to_en(texts, code):
    tok.src_lang = code
    out = []
    for i in range(0, len(texts), args.bs):
        e = tok(texts[i:i + args.bs], return_tensors='pt', padding=True, truncation=True,
                max_length=512).to('cuda')
        g = mt.generate(**e, forced_bos_token_id=EN_ID, max_length=256, num_beams=4,
                        repetition_penalty=1.15, no_repeat_ngram_size=3)
        out += tok.batch_decode(g, skip_special_tokens=True)
    return out


def norm(s):
    return re.sub(r'[^\w\s]', '', s.lower()).split()


def chrf(hyp, ref, n=6, beta=2.0):
    hyp, ref = hyp.replace(' ', ''), ref.replace(' ', '')
    P, R = [], []
    for k in range(1, n + 1):
        h = collections.Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = collections.Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if not h or not r:
            continue
        m = sum((h & r).values())
        P.append(m / sum(h.values())); R.append(m / sum(r.values()))
    if not P:
        return 0.0
    p, r = sum(P) / len(P), sum(R) / len(R)
    return 0.0 if p + r == 0 else 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


data = json.load(open(SRC, encoding='utf-8'))
bt = [{} for _ in data]
for lg in CODES:
    for d, t in zip(bt, to_en([x[lg] for x in data], CODES[lg])):
        d[lg] = t
    print(f'{lg}: {bt[0][lg]!r} <- {data[0][lg]!r}', flush=True)
json.dump(bt, open(OUT + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
os.replace(OUT + '.tmp', OUT)
q = {lg: dict(exact=sum(norm(b[lg]) == norm(d['en']) for b, d in zip(bt, data)) / len(data),
              chrf=sum(chrf(b[lg], d['en']) for b, d in zip(bt, data)) / len(data)) for lg in CODES}
for lg, v in q.items():
    print(f'{lg}: exact {v["exact"]:.3f} chrF {v["chrf"]:.1f}', flush=True)
os.makedirs('results', exist_ok=True)
json.dump(dict(model=MT, decoding=dict(num_beams=4, repetition_penalty=1.15, no_repeat_ngram_size=3),
               quality=q), open(QOUT, 'w'), indent=1)
print('DONE', flush=True)

#!/usr/bin/env python3
"""Diagnostic A: apply recipes fitted on BMLAMA (results/lookup_rs0_<m>.npz, split seed 0) to the
fact-check claims without refitting, scored on the fact-check held-out half (same split as the
fc_* runs: RandomState(0), 285 / 285).

  base      no correction
  bm        BMLAMA recipe as fitted (layers, R and both means from BMLAMA)
  bm_fcmu   BMLAMA layers and R, means re-estimated on the fact-check FIT half (label-free)

Writes results/transfer_<tag>.json and results/scores_transfer_<tag>.npz."""
import os, json, argparse, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--recipe', required=True)
ap.add_argument('--data', default='data/fc_clean_multi.json')
ap.add_argument('--bs', type=int, default=16)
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
y = np.array([d['label'] for d in data]); N = len(data)
TRC = not args.no_remote_code

tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=TRC)
probe = [data[0][l] for l in LANGS]
if not all(tok.decode(tok(x, add_special_tokens=False)['input_ids']).strip() == x.strip() for x in probe):
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast
    t0 = tok
    tok = PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(args.model, 'tokenizer.json'),
                                  bos_token=t0.bos_token, eos_token=t0.eos_token,
                                  pad_token=t0.pad_token or t0.eos_token)
    if tok.chat_template is None:
        tok.chat_template = t0.chat_template
    print('tokenizer fallback', flush=True)
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
DT = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[args.dtype]
kw = dict(torch_dtype=DT, device_map='cuda', trust_remote_code=TRC)
if args.load_4bit:
    kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=DT,
                                                   bnb_4bit_quant_type='nf4')
model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
DEV = model.device


def ids_for(ws):
    return sorted({tok(w, add_special_tokens=False)['input_ids'][0] for w in ws
                   if tok(w, add_special_tokens=False)['input_ids']})


TRUE_IDS = ids_for([' TRUE', 'TRUE', ' True', 'True'])
FALSE_IDS = ids_for([' FALSE', 'FALSE', ' False', 'False'])


def enc(st, lg):
    m = [[{'role': 'user', 'content': INSTR[lg] + s}] for s in st]
    e = tok.apply_chat_template(m, add_generation_prompt=True, padding=True,
                                return_tensors='pt', return_dict=True)
    return {k: v.to(DEV) for k, v in e.items()}


def auroc(s, lab):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(lab, s))


_hooks, _state = [], {}


def _mk(layer):
    def hook(mod, i, o):
        R, ms, md = _state[layer]
        t = o[0] if isinstance(o, tuple) else o
        t = t.clone(); h = t[:, -1, :].float()
        t[:, -1, :] = (((h - ms) @ R) + md).to(t.dtype)
        return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
    return hook


def set_rots(stack):
    clear_rots()
    T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=DEV)
    for layer, (R, ms, md) in stack.items():
        _state[layer] = (T(R), T(ms), T(md))
        _hooks.append(model.model.layers[layer].register_forward_hook(_mk(layer)))


def clear_rots():
    while _hooks:
        _hooks.pop().remove()
    _state.clear()


@torch.no_grad()
def margins(lg, idx):
    out = []
    st = [data[i][lg] for i in idx]
    for i in range(0, len(st), args.bs):
        fl = model(**enc(st[i:i + args.bs], lg)).logits[:, -1, :].float()
        out.append((fl[:, TRUE_IDS].max(1).values - fl[:, FALSE_IDS].max(1).values).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def mean_at(lg, idx, layer):
    acc = []
    st = [data[i][lg] for i in idx]
    for i in range(0, len(st), args.bs):
        o = model(**enc(st[i:i + args.bs], lg), output_hidden_states=True)
        acc.append(o.hidden_states[layer + 1][:, -1, :].float().cpu().numpy())
    return np.concatenate(acc).mean(0)


rng = np.random.RandomState(0)
perm = rng.permutation(N)
tr, te = perm[:N // 2], perm[N // 2:]

z = np.load(args.recipe)
rec = {}
for k in z.files:
    lg, li, what = k.split('_', 2)
    rec.setdefault(lg, {}).setdefault(int(li), {})[what] = z[k].astype(np.float32)

res = dict(model=args.model, tag=args.tag, recipe=args.recipe, per_lang={})
SC = dict(te=te, y=y)
clear_rots()
SC['base_en'] = margins('en', te)
res['en'] = auroc(SC['base_en'], y[te])
for lg in NONEN:
    if lg not in rec:
        print(f'{lg}: no BMLAMA recipe, skipped', flush=True); continue
    layers = sorted(rec[lg])
    b = margins(lg, te)
    st_bm = {li: (rec[lg][li]['R'], rec[lg][li]['mu_src'], rec[lg][li]['mu_dst']) for li in layers}
    set_rots(st_bm); m_bm = margins(lg, te); clear_rots()
    # same layers and R; means from the fact-check fit half, estimated in forward order
    st_fc = {}
    for li in layers:
        set_rots(st_fc); ms = mean_at(lg, tr, li); clear_rots()
        md = mean_at('en', tr, li)
        st_fc[li] = (rec[lg][li]['R'], ms, md)
    set_rots(st_fc); m_fc = margins(lg, te); clear_rots()
    SC.update({f'base_{lg}': b, f'bm_{lg}': m_bm, f'bmfcmu_{lg}': m_fc})
    res['per_lang'][lg] = dict(layers=layers, base=auroc(b, y[te]), bm=auroc(m_bm, y[te]),
                               bm_fcmu=auroc(m_fc, y[te]))
    print(lg, res['per_lang'][lg], flush=True)
ls = list(res['per_lang'])
for v in ('base', 'bm', 'bm_fcmu'):
    res[f'mean_{v}'] = float(np.mean([res['per_lang'][l][v] for l in ls]))
print(f"[{args.tag}] EN {res['en']:.3f} | base {res['mean_base']:.3f} | bm {res['mean_bm']:.3f} | "
      f"bm_fcmu {res['mean_bm_fcmu']:.3f}", flush=True)
os.makedirs('results', exist_ok=True)
json.dump(res, open(f'results/transfer_{args.tag}.json', 'w'), indent=1)
np.savez_compressed(f'results/scores_transfer_{args.tag}.npz', **SC)

#!/usr/bin/env python3
"""Linear probe per language on the paper's claims and split, to compare with Tables 1-2.

For every language this scores, on the paper's held-out half:
  probe     a linear probe on the raw residual stream at every candidate layer: L2-regularised
            logistic regression fitted on the fit half (strength chosen by k-fold CV on the fit
            half only) and scored once on the held-out half
  baseline  the model's own read-out AUROC, recomputed only as a sanity check against Table 2

RoSh is NOT refitted here: the comparison uses the paper's own baseline and RoSh numbers
(Table 2 per language, Table 1 English). probe - baseline is the gap the read-out leaves, and
(RoSh - baseline) / (probe - baseline) is how much of it RoSh recovers.

Writes results/probe_compare_<tag>.json (rewritten after each language).
"""
import os, sys, json, time, argparse, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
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
ap.add_argument('--folds', type=int, default=4)
ap.add_argument('--grid', default='1e-3,1e-2,1e-1,1')
ap.add_argument('--smoke', action='store_true',
                help='fast wiring test: 200 claims, en + pt, pt layers only; writes *_smoke.json')
ap.add_argument('--date_string', default=None, help="pin the date that some chat templates write into the prompt (Llama-3.2-3B and Mistral-Small-24B use today's date), underscores for spaces, e.g. 23_Dec_2026; default: the day of the run")
args = ap.parse_args()
DATE_KW = {'date_string': args.date_string.replace('_', ' ')} if args.date_string else {}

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
LOOKUP = json.load(open(f'results/lookup_{args.tag}.json'))
RECIPE = {lg: [int(s['layer']) for s in LOOKUP['lookup'][lg]] for lg in NONEN}
CAND = [int(c) for c in LOOKUP['candidates']]
if args.smoke:
    data = data[:200]
    y, N = y[:200], 200
    NONEN = ['pt']
    RECIPE = {'pt': RECIPE['pt']}
    CAND = sorted(set(RECIPE['pt']))
    args.folds, args.grid = 2, '1e-2,1'
TRC = not args.no_remote_code


def load_tokenizer(name, trc):
    """As in run_lookup.py: fall back to tokenizer.json if the default tokenizer mangles text."""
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
    print(f'[{args.tag}] tokenizer fails the round-trip; falling back to tokenizer.json', flush=True)
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast
    tf = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(name, 'tokenizer.json'),
        bos_token=getattr(t, 'bos_token', None), eos_token=getattr(t, 'eos_token', None),
        pad_token=getattr(t, 'pad_token', None) or getattr(t, 'eos_token', None))
    if tf.chat_template is None:
        tf.chat_template = t.chat_template
    if not roundtrips(tf):
        raise RuntimeError('no tokenizer round-trips this data; refusing to run')
    return tf


tok = load_tokenizer(args.model, TRC)
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
DT = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[args.dtype]
kw = dict(torch_dtype=DT, device_map='cuda', trust_remote_code=TRC)
if args.load_4bit:
    kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=DT,
                                                   bnb_4bit_quant_type='nf4')
model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
L, DEV, H = model.config.num_hidden_layers, model.device, model.config.hidden_size


def ids_for(ws):
    out = []
    for w in ws:
        t = tok(w, add_special_tokens=False)['input_ids']
        if t:
            out.append(t[0])
    return sorted(set(out))


TRUE_IDS = ids_for([' TRUE', 'TRUE', ' True', 'True'])
FALSE_IDS = ids_for([' FALSE', 'FALSE', ' False', 'False'])
BS = args.bs


def chunks(s, b):
    for i in range(0, len(s), b):
        yield s[i:i + b]


def enc(st, lg):
    m = [[{'role': 'user', 'content': INSTR[lg] + s}] for s in st]
    e = tok.apply_chat_template(m, add_generation_prompt=True, padding=True,
                                return_tensors='pt', return_dict=True, **DATE_KW)
    return {k: v.to(DEV) for k, v in e.items()}


def mg(fl):
    fl = fl.float()
    return (fl[:, TRUE_IDS].max(1).values - fl[:, FALSE_IDS].max(1).values).cpu().numpy()


def auroc(s, lab):
    o = np.argsort(s, kind='mergesort')
    r = np.empty(len(s), float)
    r[o] = np.arange(1, len(s) + 1)
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(u)); np.add.at(sums, inv, r); r = (sums / cnt)[inv]
    npos = int(lab.sum()); nneg = len(lab) - npos
    if npos == 0 or nneg == 0:
        return float('nan')
    return float((r[lab == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


_hooks, _state = [], {}


def _mk(layer):
    def hook(mod, i, o):
        st = _state.get(layer)
        if st is None:
            return o
        R, ms, md = st
        t = o[0] if isinstance(o, tuple) else o
        t = t.clone()
        h = t[:, -1, :].float()
        t[:, -1, :] = (((h - ms) @ R) + md).to(t.dtype)
        return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
    return hook


def set_rots(stack):
    clear_rots()
    T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=DEV, dtype=torch.float32)
    for layer, (R, ms, md) in stack.items():
        _state[layer] = (T(R), T(ms), T(md))
        _hooks.append(model.model.layers[layer].register_forward_hook(_mk(layer)))


def clear_rots():
    while _hooks:
        _hooks.pop().remove()
    _state.clear()


@torch.no_grad()
def margins(lg, idx):
    st = [data[i][lg] for i in idx]
    return np.concatenate([mg(model(**enc(c, lg)).logits[:, -1, :]) for c in chunks(st, BS)])


@torch.no_grad()
def capture(lg, idx, layers):
    keep = {li: [] for li in layers}
    for c in chunks([data[i][lg] for i in idx], BS):
        o = model(**enc(c, lg), output_hidden_states=True)
        for li in layers:
            keep[li].append(
                o.hidden_states[li + 1][:, -1, :].float().cpu().numpy().astype(np.float16))
    return {li: np.nan_to_num(np.concatenate(v, 0)) for li, v in keep.items()}


def procrustes(A, B):
    """The paper's estimator (run_lookup.py): R = U @ Vh of A.T @ B."""
    Ag = torch.from_numpy(np.asarray(A, np.float32)).to(DEV)
    Bg = torch.from_numpy(np.asarray(B, np.float32)).to(DEV)
    U, _, Vh = torch.linalg.svd(Ag.T @ Bg, full_matrices=False)
    return (U @ Vh).cpu().numpy()


# ---------------- linear probe (GPU, L2 logistic regression) ----------------
GRID = [float(g) for g in args.grid.split(',')]


def _fit(X, t, lam):
    w = torch.zeros(X.shape[1], device=DEV, requires_grad=True)
    b = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=200, line_search_fn='strong_wolfe')
    lossf = torch.nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = lossf(X @ w + b, t) + 0.5 * lam * (w * w).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), b.detach()


def probe_auc(Xtr, ytr, Xte, yte):
    """CV-chosen L2 strength on the fit half, then one held-out score."""
    Xtr = torch.from_numpy(np.asarray(Xtr, np.float32)).to(DEV)
    Xte = torch.from_numpy(np.asarray(Xte, np.float32)).to(DEV)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ttr = torch.from_numpy(ytr.astype(np.float32)).to(DEV)
    rs = np.random.RandomState(1)
    fold = np.empty(len(ytr), int)
    for c in (0, 1):                                    # stratified folds
        idx = np.where(ytr == c)[0]; rs.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % args.folds
    cv = {}
    for lam in GRID:
        s = []
        for k in range(args.folds):
            a, v = np.where(fold != k)[0], np.where(fold == k)[0]
            w, b = _fit(Xtr[a], ttr[a], lam)
            s.append(auroc((Xtr[v] @ w + b).cpu().numpy(), ytr[v]))
        cv[lam] = float(np.mean(s))
    lam = max(cv, key=cv.get)
    w, b = _fit(Xtr, ttr, lam)
    return auroc((Xte @ w + b).cpu().numpy(), yte), lam


# ---------------- same split as run_lookup.py ----------------
rng = np.random.RandomState(0)
perm = rng.permutation(N)
tr, te = perm[:N // 2], perm[N // 2:]
t0 = time.time()
print(f'[{args.tag}] {N} facts | {L} layers | d {H} | {len(CAND)} candidates | recipe {RECIPE}',
      flush=True)

res = dict(model=args.model, tag=args.tag, L=L, hidden=H, N=N, candidates=CAND, recipe=RECIPE,
           probe=dict(method='L2 logistic regression, standardised, CV on fit half',
                      folds=args.folds, grid=GRID), per_lang={})
out = f'results/probe_compare_{args.tag}{"_smoke" if args.smoke else ""}.json'
clear_rots()
for lg in ['en'] + NONEN:
    t1 = time.time()
    base = auroc(margins(lg, te), y[te])
    A_tr, A_te = capture(lg, tr, CAND), capture(lg, te, CAND)
    probe, lams = {}, {}
    for li in CAND:
        probe[li], lams[li] = probe_auc(A_tr[li], y[tr], A_te[li], y[te])
    row = dict(baseline=base, probe_by_layer=probe, probe_lambda=lams,
               probe_best=max(probe.values()), probe_best_layer=max(probe, key=probe.get))
    if lg != 'en':
        row['layers'] = RECIPE[lg]
        row['probe_first_layer'] = probe[RECIPE[lg][0]]
    res['per_lang'][lg] = row
    res['elapsed_min'] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(out, 'w'), indent=1)
    extra = f" | probe@L{RECIPE[lg][0]} {row['probe_first_layer']:.4f}" if lg != 'en' else ''
    print(f"[{args.tag}] {lg}: baseline {base:.4f}{extra} | probe best {row['probe_best']:.4f} "
          f"@L{row['probe_best_layer']} ({(time.time() - t1) / 60:.1f} min)", flush=True)
    del A_tr, A_te

print(f'[{args.tag}] DONE in {res["elapsed_min"]} min', flush=True)

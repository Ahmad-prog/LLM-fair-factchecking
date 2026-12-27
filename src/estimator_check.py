#!/usr/bin/env python3
"""Does the choice among equally optimal Procrustes solutions change RoSh's results?

With n = 750 fit claims and d >= 2048, M = A.T @ B has rank <= 749, so the minimiser is not
unique: every optimal R agrees on the directions the data fixes and is free on the rest. This
refits each language's recipe (the SAME layers as results/lookup_<tag>.json, fitted in the same
sequential way as run_lookup.py) with two estimators and scores both on the held-out half:

  svd      the current one: R = U @ Vh from torch.linalg.svd (arbitrary on the null space)
  closest  the optimal R closest to the identity, with det = +1 (unique, reproducible)

Also logs the per-layer diagnostics for the appendix (rank, singular values, det, ||R - I||,
||mu_en - mu_l||), checks the two training residuals are equal, and measures how much of each
held-out activation lies outside the span of the fitting activations.

Writes results/estimator_check_<tag>.json
"""
import os, sys, json, argparse, warnings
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
ap.add_argument('--rtol', type=float, default=1e-6, help='relative cut-off for a zero singular value')
ap.add_argument('--date_string', default=None, help="pin the date that some chat templates write into the prompt (Llama-3.2-3B and Mistral-Small-24B use today's date), underscores for spaces, e.g. 23_Dec_2026; default: the day of the run")
args = ap.parse_args()
DATE_KW = {'date_string': args.date_string.replace('_', ' ')} if args.date_string else {}

import torch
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

data = json.load(open(args.data, encoding='utf-8'))
LANGS = [k for k in INSTR if k in data[0]]
NONEN = [l for l in LANGS if l != 'en']
y = np.array([d['label'] for d in data])
N = len(data)
LOOKUP = json.load(open(f'results/lookup_{args.tag}.json'))
RECIPE = {lg: [int(s['layer']) for s in LOOKUP['lookup'][lg]] for lg in NONEN}

tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
DT = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[args.dtype]
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DT, device_map='cuda',
                                             trust_remote_code=True).eval()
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


def est_svd(A, B):
    """The current estimator, as in run_lookup.py."""
    Ag = torch.from_numpy(np.asarray(A, np.float32)).to(DEV)
    Bg = torch.from_numpy(np.asarray(B, np.float32)).to(DEV)
    U, _, Vh = torch.linalg.svd(Ag.T @ Bg, full_matrices=False)
    return (U @ Vh).cpu().numpy()


def est_closest(A, B):
    """Optimal R closest to the identity, det = +1 (float64)."""
    Ag = torch.from_numpy(np.asarray(A, np.float64)).to(DEV)
    Bg = torch.from_numpy(np.asarray(B, np.float64)).to(DEV)
    U, S, Vh = torch.linalg.svd(Ag.T @ Bg)
    V = Vh.T
    r = int((S > args.rtol * S[0]).sum())
    Ur, Up, Vr, Vp = U[:, :r], U[:, r:], V[:, :r], V[:, r:]
    P, _, Th = torch.linalg.svd(Vp.T @ Up)
    T = Th.T.clone()
    R = Ur @ Vr.T + Up @ (T @ P.T) @ Vp.T
    if torch.linalg.slogdet(R)[0] < 0:
        T[:, -1] *= -1
        R = Ur @ Vr.T + Up @ (T @ P.T) @ Vp.T
    return R.cpu().numpy().astype(np.float32)


def diagnose(A, B, R, ms, md, te_act):
    """Appendix diagnostics for one fitted layer, in float64 on the GPU."""
    Ag = torch.from_numpy(np.asarray(A, np.float64)).to(DEV)
    Bg = torch.from_numpy(np.asarray(B, np.float64)).to(DEV)
    Rg = torch.from_numpy(np.asarray(R, np.float64)).to(DEV)
    S = torch.linalg.svdvals(Ag.T @ Bg)
    r = int((S > args.rtol * S[0]).sum())
    I = torch.eye(Rg.shape[0], device=DEV, dtype=torch.float64)
    # share of each held-out activation (centred like the fit) outside the row space of A
    _, sa, Vh = torch.linalg.svd(Ag, full_matrices=False)
    Q = Vh[:int((sa > args.rtol * sa[0]).sum())]
    Hc = torch.from_numpy(np.asarray(te_act, np.float64) - ms).to(DEV)
    out = Hc - (Hc @ Q.T) @ Q
    share = (out.pow(2).sum(1) / Hc.pow(2).sum(1).clamp_min(1e-12))
    return dict(rank=r, sigma_max=float(S[0]), sigma_min_nonzero=float(S[r - 1]),
                det=int(torch.linalg.slogdet(Rg)[0].item()),
                orth_err=float((Rg.T @ Rg - I).abs().max()),
                r_minus_i_fro=float(torch.linalg.norm(Rg - I)),
                random_ref=float(np.sqrt(2 * Rg.shape[0])),
                train_residual=float(torch.linalg.norm(Ag @ Rg - Bg)),
                shift_norm=float(np.linalg.norm(np.asarray(md, np.float64) - ms)),
                out_of_span_share_mean=float(share.mean()),
                out_of_span_share_median=float(share.median()))


# ---------------- same splits as run_lookup.py ----------------
rng = np.random.RandomState(0)
perm = rng.permutation(N)
tr, te = perm[:N // 2], perm[N // 2:]
ALL_LAYERS = sorted({li for v in RECIPE.values() for li in v})
print(f'[{args.tag}] {N} facts | {L} layers | hidden {H} | recipe {RECIPE}', flush=True)

base_te = {lg: margins(lg, te) for lg in LANGS}
base_tr = {lg: margins(lg, tr) for lg in LANGS}
T_EN = float(np.median(base_tr['en']))
EN_RIGHT = ((base_te['en'] > T_EN).astype(int) == y[te])
clear_rots()
EN_ACT = capture('en', tr, ALL_LAYERS)
print(f'[{args.tag}] baseline non-EN '
      f'{np.mean([auroc(base_te[l], y[te]) for l in NONEN]):.4f}', flush=True)

res = dict(model=args.model, tag=args.tag, L=L, hidden=H, N=N, recipe=RECIPE,
           baseline_en=auroc(base_te['en'], y[te]),
           baseline_per_lang={l: auroc(base_te[l], y[te]) for l in LANGS},
           paper_run_per_lang=LOOKUP.get('configs', {}).get('depth3', {}).get('per_lang'),
           estimators={})

for name, est in (('svd', est_svd), ('closest', est_closest)):
    per, diag = {}, {}
    for lg in NONEN:
        stack, diag[lg] = {}, {}
        for li in RECIPE[lg]:                     # sequential, as in run_lookup.py
            set_rots(stack)
            acts = capture(lg, tr, [li])[li]
            te_act = capture(lg, te, [li])[li]
            clear_rots()
            ms = acts.mean(0).astype(np.float32)
            md = EN_ACT[li].mean(0).astype(np.float32)
            A, B = acts.astype(np.float32) - ms, EN_ACT[li].astype(np.float32) - md
            R = est(A, B)
            stack[li] = (R, ms, md)
            diag[lg][li] = diagnose(A, B, R, ms, md, te_act)
        set_rots(stack)
        m_te, m_tr = margins(lg, te), margins(lg, tr)
        clear_rots()
        v = (m_te > float(np.median(m_tr))).astype(int)
        per[lg] = dict(auroc=auroc(m_te, y[te]), acc=float((v == y[te]).mean()),
                       directional=float(1.0 - (EN_RIGHT & (v != y[te])).mean() /
                                         max(EN_RIGHT.mean(), 1e-9)))
        print(f'[{args.tag}] {name:7s} {lg}: auroc {per[lg]["auroc"]:.4f} acc {per[lg]["acc"]:.4f} '
              f'| ' + ' '.join(f'L{li}: det {d["det"]:+d} |R-I| {d["r_minus_i_fro"]:.1f} '
                               f'out-of-span {d["out_of_span_share_mean"]:.3f}'
                               for li, d in diag[lg].items()), flush=True)
    res['estimators'][name] = dict(
        per_lang=per, diag=diag,
        nonen_auroc=float(np.mean([per[l]['auroc'] for l in NONEN])),
        mean_acc=float(np.mean([per[l]['acc'] for l in NONEN])),
        mean_directional=float(np.mean([per[l]['directional'] for l in NONEN])))
    json.dump(res, open(f'results/estimator_check_{args.tag}.json', 'w'), indent=1)

s, c = res['estimators']['svd'], res['estimators']['closest']
print(f'[{args.tag}] DONE  non-EN AUROC svd {s["nonen_auroc"]:.4f} vs closest {c["nonen_auroc"]:.4f} '
      f'({c["nonen_auroc"] - s["nonen_auroc"]:+.4f}) | acc {s["mean_acc"]:.4f} vs {c["mean_acc"]:.4f} '
      f'| directional {s["mean_directional"]:.4f} vs {c["mean_directional"]:.4f}', flush=True)

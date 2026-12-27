#!/usr/bin/env python3
"""Every arm of the method, for ALL languages of one model, at the stack the lookup chose.

The earlier arms_one.py measured a single layer and carried the hidden_states off-by-one
that run_lookup.py fixed (it captured hidden_states[k] while hooking layers[k]). This
script reuses run_lookup's corrected capture, so the controls describe the same
configuration the headline results describe.

Arms, all fitted on the training half and scored on the held-out half:

  baseline          nothing is applied
  shift             translation only, R = I          - does moving the cloud suffice?
  rotate            rotation about the source mean   - does turning it suffice?
  shift_rot         the method
  linear            unconstrained least-squares map  - is orthogonality needed?
  misaligned        refit after permuting English    - does the pairing matter?
  random_rot        a uniformly random orthogonal Q  - is any rotation as good?
  random_shift      arbitrary direction, same length - is it the size or the direction?
  random_shift_rot  both halves randomised           - is it generic perturbation?
  wrong_lang        another language's whole recipe  - must the entry be language-specific?
  wrong_layer       the right map at the wrong layer - does the layer choice matter?
  reverse           the inverse map, applied to EN   - is the map directional?
  en_en             English to itself, fact by fact  - null; any movement is a bug
  en_scramble       English to English, rows unpaired - scrambling inside one language

Writes results/arms_<tag>.json
"""
import os, json, argparse, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--data', default='data/bm8_parallel.json')
ap.add_argument('--depth', type=int, default=2, help='which lookup config to reproduce')
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--bs', type=int, default=24)
ap.add_argument('--ridge', type=float, default=1e-2, help='ridge, relative to mean eigenvalue')
ap.add_argument('--dtype', default='float16', choices=['float16', 'bfloat16'])
ap.add_argument('--load_4bit', action='store_true')
ap.add_argument('--no_remote_code', action='store_true')
ap.add_argument('--limit', type=int, default=0, help='smoke test on the first n facts')
ap.add_argument('--out_suffix', default='', help='e.g. _d3: write results/arms_<tag>_d3.json')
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
if args.limit:
    data = data[:args.limit]
LANGS = [k for k in INSTR if k in data[0]]
NONEN = [l for l in LANGS if l != 'en']
y = np.array([d['label'] for d in data])
N = len(data)

# Skip a model that is already finished. Llama-70B is started by hand on a spare GPU while
# DeepSeek-67B still holds its lane, so the lane must not run it a second time.
_done = f'results/arms_{args.tag}{args.out_suffix}.json'
if not args.limit and os.path.exists(_done):
    try:
        _p = json.load(open(_done, encoding='utf-8'))
        if _p.get('mean') and len(_p.get('arms', {})) >= 7:
            print(f'[{args.tag}] already complete ({len(_p["arms"])} languages); nothing to do',
                  flush=True)
            raise SystemExit(0)
    except (ValueError, KeyError):
        pass          # half-written file: fall through and redo it

LK = json.load(open(f'results/lookup_{args.tag}.json', encoding='utf-8'))
CFG = LK['configs'][f'depth{args.depth}']['per_lang']
STACK_OF = {lg: list(CFG[lg]['layers']) for lg in NONEN if lg in CFG}
TRC = not args.no_remote_code


def load_tokenizer(name, trc):
    """AutoTokenizer, unless it mangles the text. See run_lookup.py for the DeepSeek case."""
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
    print(f'[{args.tag}] WARNING: {type(t).__name__} fails the round-trip; '
          f'falling back to tokenizer.json', flush=True)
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
    print(f'[{args.tag}] tokenizer fallback OK ({type(tf).__name__})', flush=True)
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
L, DEV = model.config.num_hidden_layers, model.device
H = model.config.hidden_size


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


def kappa(a, b):
    obs = float((a == b).mean()); pa, pb = a.mean(), b.mean()
    ch = pa * pb + (1 - pa) * (1 - pb)
    return float((obs - ch) / (1 - ch)) if ch < 1 else float('nan')


# ------------- rotation hooks: any number of layers at once -------------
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
    """stack: {layer: (R, mu_src, mu_dst)} in numpy. {} disables everything."""
    clear_rots()
    T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=DEV,
                               dtype=torch.float32)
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
    """Activations at the OUTPUT of each layer: hidden_states[k+1] is layers[k]."""
    keep = {li: [] for li in layers}
    for c in chunks([data[i][lg] for i in idx], BS):
        o = model(**enc(c, lg), output_hidden_states=True)
        for li in layers:
            keep[li].append(
                o.hidden_states[li + 1][:, -1, :].float().cpu().numpy().astype(np.float16))
    return {li: np.nan_to_num(np.concatenate(v, 0)) for li, v in keep.items()}


def procrustes(A, B):
    """Orthogonal Procrustes with the SVD on the GPU; CPU fallback if VRAM is short."""
    Af = np.asarray(A, dtype=np.float32); Bf = np.asarray(B, dtype=np.float32)
    try:
        Ag = torch.from_numpy(Af).to(DEV); Bg = torch.from_numpy(Bf).to(DEV)
        M = Ag.T @ Bg; del Ag, Bg
        U, _, Vh = torch.linalg.svd(M, full_matrices=False); del M
        R = (U @ Vh).cpu().numpy(); del U, Vh
        return R
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        U, _, Vt = np.linalg.svd(Af.T @ Bf, full_matrices=False)
        return (U @ Vt).astype(np.float32)


def ridge_map(A, B, lam=args.ridge):
    """Unconstrained W minimising ||A W - B||^2 + lam*||W||^2.

    750 rows into H dimensions, so A.T A is singular and the ridge is not optional. lam is
    scaled by the mean eigenvalue so one setting suits every hidden size.
    """
    Ag = torch.from_numpy(np.asarray(A, dtype=np.float32)).to(DEV)
    Bg = torch.from_numpy(np.asarray(B, dtype=np.float32)).to(DEV)
    G = Ag.T @ Ag
    a = float(torch.diagonal(G).mean()) * lam
    G += a * torch.eye(G.shape[0], device=DEV, dtype=G.dtype)
    W = torch.linalg.solve(G, Ag.T @ Bg)
    out = W.cpu().numpy(); del Ag, Bg, G, W
    torch.cuda.empty_cache()
    return out


def rand_orth(rs):
    """A uniformly random orthogonal H x H matrix.

    numpy's QR on 8192 x 8192 with four threads takes minutes and this is called ~84
    times per model, so the factorisation goes to the GPU like the Procrustes SVD.
    """
    G = torch.from_numpy(rs.randn(H, H).astype(np.float32)).to(DEV)
    try:
        Q, R = torch.linalg.qr(G)
        Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)   # make the sign convention uniform
        out = Q.cpu().numpy(); del G, Q, R
        torch.cuda.empty_cache()
        return out
    except torch.cuda.OutOfMemoryError:
        del G
        torch.cuda.empty_cache()
        Q, _ = np.linalg.qr(rs.randn(H, H).astype(np.float32))
        return Q.astype(np.float32)


def rand_shift(rs, ms, md):
    """A displacement the same length as the real one, pointing somewhere arbitrary."""
    v = md - ms
    r = rs.randn(H).astype(np.float32)
    return (ms + r / np.linalg.norm(r) * np.linalg.norm(v)).astype(np.float32)


# ---------------------------- splits: identical to run_lookup.py ----------------------------
EYE = np.eye(H, dtype=np.float32)          # 268 MB at H = 8192; build it once
rng = np.random.RandomState(0)
perm = rng.permutation(N)
tr, te = perm[:N // 2], perm[N // 2:]
ALL = np.concatenate([tr, te])

print(f'[{args.tag}] {N} facts | {L} layers | hidden {H} | depth {args.depth} | '
      f'stacks {STACK_OF}', flush=True)

clear_rots()
base = {lg: margins(lg, ALL) for lg in LANGS}
M_TR = {lg: base[lg][:len(tr)] for lg in LANGS}
M_TE = {lg: base[lg][len(tr):] for lg in LANGS}
T_EN = float(np.median(M_TR['en']))
V_EN = (M_TE['en'] > T_EN).astype(int)
EN_RIGHT = (V_EN == y[te])
AUROC_EN = auroc(M_TE['en'], y[te])
print(f'[{args.tag}] baseline EN {AUROC_EN:.3f} | '
      f'non-EN {np.mean([auroc(M_TE[l], y[te]) for l in NONEN]):.3f}', flush=True)


def report(m_all, lg):
    """m_all is over ALL = tr then te. Threshold is the median of the training half."""
    t = float(np.median(m_all[:len(tr)]))
    v = (m_all[len(tr):] > t).astype(int)
    right = (v == y[te])
    return dict(auroc=auroc(m_all[len(tr):], y[te]),
                acc=float(right.mean()),
                agree=float((v == V_EN).mean()),
                kappa=kappa(v, V_EN),
                directional=float(right[EN_RIGHT].mean()) if EN_RIGHT.any() else float('nan'))


def run(stack, lg):
    set_rots(stack)
    m = margins(lg, ALL)
    clear_rots()
    return report(m, lg)


def mean_arm(rs_list):
    out = {k: float(np.mean([r[k] for r in rs_list])) for k in rs_list[0]}
    out['auroc_sd'] = float(np.std([r['auroc'] for r in rs_list]))
    return out


# ---------------------------- fit each language's stack ----------------------------
UNION = sorted({l for s in STACK_OF.values() for l in s})
clear_rots()
EN_ACT = capture('en', tr, UNION)
print(f'[{args.tag}] captured English at {UNION}', flush=True)

FIT = {}      # lg -> {layer: dict(R=, W=, ms=, md=, acts=)}
for lg, layers in STACK_OF.items():
    stack, per = {}, {}
    for li in layers:
        set_rots(stack)
        acts = capture(lg, tr, [li])[li]     # under the layers already chosen
        clear_rots()
        ms = acts.mean(0).astype(np.float32)
        md = EN_ACT[li].mean(0).astype(np.float32)
        R = procrustes(acts - ms, EN_ACT[li] - md)
        per[li] = dict(R=R, ms=ms, md=md, acts=acts)
        stack[li] = (R, ms, md)
    FIT[lg] = per
    print(f'[{args.tag}] {lg}: fitted {layers}', flush=True)

res = dict(model=args.model, tag=args.tag, L=L, hidden=H, N=N, depth=args.depth,
           seeds=args.seeds, ridge=args.ridge, langs=LANGS, stacks=STACK_OF,
           en=report(base['en'], 'en'), arms={})


def save():
    os.makedirs('results', exist_ok=True)
    suf = f'_smoke{args.limit}' if args.limit else ''
    json.dump(res, open(f'results/arms_{args.tag}{suf}{args.out_suffix}.json', 'w'), indent=1)


ORDER = list(STACK_OF)
for i, lg in enumerate(ORDER):
    per = FIT[lg]
    layers = STACK_OF[lg]
    A = {}
    A['baseline'] = report(base[lg], lg)

    A['shift'] = run({li: (EYE, p['ms'], p['md']) for li, p in per.items()}, lg)
    A['rotate'] = run({li: (p['R'], p['ms'], p['ms']) for li, p in per.items()}, lg)
    A['shift_rot'] = run({li: (p['R'], p['ms'], p['md']) for li, p in per.items()}, lg)
    A['linear'] = run({li: (ridge_map(p['acts'] - p['ms'], EN_ACT[li] - p['md']),
                            p['ms'], p['md']) for li, p in per.items()}, lg)

    rs = np.random.RandomState(7 + i)
    mis = []
    for _ in range(args.seeds):
        q = rs.permutation(len(tr))          # one scramble per seed, shared by the layers
        mis.append(run({li: (procrustes(p['acts'] - p['ms'], (EN_ACT[li] - p['md'])[q]),
                             p['ms'], p['md']) for li, p in per.items()}, lg))
    A['misaligned'] = mean_arm(mis)
    A['random_rot'] = mean_arm([run(
        {li: (rand_orth(rs), p['ms'], p['md']) for li, p in per.items()}, lg)
        for _ in range(args.seeds)])
    A['random_shift'] = mean_arm([run(
        {li: (EYE, p['ms'], rand_shift(rs, p['ms'], p['md']))
         for li, p in per.items()}, lg) for _ in range(args.seeds)])
    A['random_shift_rot'] = mean_arm([run(
        {li: (rand_orth(rs), p['ms'], rand_shift(rs, p['ms'], p['md']))
         for li, p in per.items()}, lg) for _ in range(args.seeds)])

    # another language's entry, used verbatim: its layers, its rotation, its means
    other = ORDER[(i + 1) % len(ORDER)]
    A['wrong_lang'] = run({li: (p['R'], p['ms'], p['md'])
                           for li, p in FIT[other].items()}, lg)
    A['wrong_lang_from'] = other

    # the right map, registered somewhere else: nearest free layer at least 4 away
    busy = set(layers)
    moved = {}
    for li, p in per.items():
        alt = next((c for d in range(4, L) for c in (li + d, li - d)
                    if 0 <= c < L and c not in busy and c not in moved), None)
        if alt is not None:
            moved[alt] = (p['R'], p['ms'], p['md'])
    A['wrong_layer'] = run(moved, lg) if moved else None
    A['wrong_layer_at'] = sorted(moved)

    # the inverse map applied to English: EN should get worse
    A['reverse'] = run({li: (p['R'].T, p['md'], p['ms']) for li, p in per.items()}, 'en')

    # English to itself, each fact paired with itself: the map must come out as the
    # identity and change nothing. Any movement here is a bug in the hook or the capture,
    # not a result. (The first draft of this control paired two DISJOINT halves of the
    # English items, which is not a null at all - unrelated rows make it a misaligned fit.
    # That version is kept below as en_scramble, where it belongs.)
    A['en_en'] = run({li: (procrustes(EN_ACT[li] - EN_ACT[li].mean(0),
                                      EN_ACT[li] - EN_ACT[li].mean(0)),
                           EN_ACT[li].mean(0).astype(np.float32),
                           EN_ACT[li].mean(0).astype(np.float32))
                      for li in per}, 'en')

    # English to English across two disjoint halves of the items, so row i of one is a
    # different fact from row i of the other: scrambling inside a single language.
    h = len(tr) // 2
    A['en_scramble'] = run({li: (procrustes(EN_ACT[li][:h] - EN_ACT[li][:h].mean(0),
                                            EN_ACT[li][h:] - EN_ACT[li][h:].mean(0)),
                                 EN_ACT[li][:h].mean(0).astype(np.float32),
                                 EN_ACT[li][h:].mean(0).astype(np.float32))
                            for li in per}, 'en')

    res['arms'][lg] = A
    save()
    print(f'[{args.tag}] {lg}: base {A["baseline"]["auroc"]:.3f} | method '
          f'{A["shift_rot"]["auroc"]:.3f} | linear {A["linear"]["auroc"]:.3f} | '
          f'mis {A["misaligned"]["auroc"]:.3f} | randR {A["random_rot"]["auroc"]:.3f} | '
          f'randS {A["random_shift"]["auroc"]:.3f} | randSR {A["random_shift_rot"]["auroc"]:.3f} | '
          f'wrongL {A["wrong_lang"]["auroc"]:.3f} | '
          f'wrongLay {A["wrong_layer"]["auroc"] if A["wrong_layer"] else float("nan"):.3f} | '
          f'rev(EN) {A["reverse"]["auroc"]:.3f} | enen(EN) {A["en_en"]["auroc"]:.3f} | '
          f'enscr(EN) {A["en_scramble"]["auroc"]:.3f}',
          flush=True)

# ---------------------------- summary across languages ----------------------------
KEYS = ['baseline', 'shift', 'rotate', 'shift_rot', 'linear', 'misaligned', 'random_rot',
        'random_shift', 'random_shift_rot', 'wrong_lang', 'wrong_layer', 'reverse',
        'en_en', 'en_scramble']
res['mean'] = {}
for k in KEYS:
    vals = [res['arms'][lg][k]['auroc'] for lg in res['arms']
            if res['arms'][lg].get(k)]
    if vals:
        res['mean'][k] = float(np.mean(vals))
save()
print(f'[{args.tag}] DONE ' + ' | '.join(f'{k} {v:.3f}' for k, v in res['mean'].items()),
      flush=True)

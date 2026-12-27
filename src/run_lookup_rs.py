#!/usr/bin/env python3
"""Build a language-specific intervention lookup table.

    pt -> [ {layer 12, R, shift}, {layer 18, R, shift} ]
    ar -> [ {layer 14, ...},      {layer 20, ...}      ]

Fix 2 (full-depth sweep) and Fix 3 (multi-layer, sequential) in one pipeline, with the
layer choice made PER LANGUAGE rather than shared, because the lookup table allows it and
the sweep produces per-language scores anyway.

Honest selection - the test half is touched exactly once, at the end:

    train-A  (375)  fit rotations while sweeping
    train-B  (375)  rank candidate layers          <- selection signal
    train    (750)  refit the chosen stack
    test     (750)  every reported number

Ranking layers on the same items the rotation was fitted on is optimistically biased, so
selection uses a held-out fold inside the training half.

Stages repeat `--depth` times; each stage fits on activations that already carry the
previously chosen layers, so a later layer corrects the residue instead of redoing the
same work. Layers within +/-1 of an already-chosen layer are excluded, since adjacent
layers are near-duplicates; with the paper's stride of 2 or 3 the only candidate this removes is the chosen
layer itself (a chosen layer is not offered again).

Writes results/lookup_<tag>.json   (recipe + all measurements)
       results/lookup_<tag>.npz    (the actual matrices, only with --save_weights)
"""
import os, json, argparse, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '4')      # several of these run at once; do not take all 48
import numpy as np
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--data', default='data/bm8_parallel.json')
ap.add_argument('--step', type=int, default=2)
ap.add_argument('--lo', type=float, default=0.15)
ap.add_argument('--hi', type=float, default=0.97)
ap.add_argument('--depth', type=int, default=3)
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--rank_n', type=int, default=0,
                help='items from train-B used to rank layers (0 = all 375)')
ap.add_argument('--bs', type=int, default=24)
ap.add_argument('--save_weights', action='store_true')
ap.add_argument('--dtype', default='float16', choices=['float16', 'bfloat16'])
ap.add_argument('--load_4bit', action='store_true')
ap.add_argument('--no_remote_code', action='store_true')
ap.add_argument('--split_seed', type=int, default=0,
                help='seed of the fit/held-out split (0 = the paper\'s split)')
ap.add_argument('--ctrl_seeds_final', type=int, default=0,
                help='scrambled-control repeats at the final depth (0 = --seeds)')
ap.add_argument('--save_scores', action='store_true',
                help='also write every claim\'s score to results/scores_<tag>.npz')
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

TRC = not args.no_remote_code


def load_tokenizer(name, trc):
    """AutoTokenizer, unless it mangles the text.

    deepseek-llm-67b-chat resolves to a broken slow LlamaTokenizer that drops non-Latin
    script entirely - Chinese claims tokenised to ZERO tokens, so every prompt in ar/zh/ru
    was identical and empty. Verify the round-trip and fall back to the repo's
    tokenizer.json if it fails. Models that already round-trip are untouched.
    """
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


_CODES = []


def last_codes():
    c = np.concatenate(_CODES) if _CODES else np.zeros(0, int)
    _CODES.clear()
    return c.astype(np.int8)


def mg(fl):
    fl = fl.float()
    a = fl.argmax(1).cpu().numpy()
    _CODES.append(np.where(np.isin(a, TRUE_IDS), 1, np.where(np.isin(a, FALSE_IDS), 0, -1)))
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
    _CODES.clear()
    return np.concatenate([mg(model(**enc(c, lg)).logits[:, -1, :]) for c in chunks(st, BS)])


@torch.no_grad()
def capture(lg, idx, layers):
    """Activations at the OUTPUT of each given layer.

    hidden_states[0] is the embedding, so the output of layers[k] is hidden_states[k+1].
    Verified empirically (scripts/check_idx.py). Earlier scripts in this project used
    hidden_states[k] while hooking layers[k], i.e. they fitted the rotation one layer
    earlier than they applied it.
    """
    keep = {li: [] for li in layers}
    for c in chunks([data[i][lg] for i in idx], BS):
        o = model(**enc(c, lg), output_hidden_states=True)
        for li in layers:
            keep[li].append(
                o.hidden_states[li + 1][:, -1, :].float().cpu().numpy().astype(np.float16))
    return {li: np.nan_to_num(np.concatenate(v, 0)) for li, v in keep.items()}


def procrustes(A, B):
    """Orthogonal Procrustes, with the SVD on the GPU.

    M = A.T @ B is H x H. At H = 8192 a CPU SVD takes minutes, and this is called once
    per candidate layer per language - thousands of times per model. numpy also grabs
    every core by default, so several of these running at once thrash the machine
    (observed load average 213 on 48 cores). cuSOLVER does the same work in seconds.
    Falls back to CPU if the GPU is short of memory.
    """
    Af = np.asarray(A, dtype=np.float32)
    Bf = np.asarray(B, dtype=np.float32)
    try:
        Ag = torch.from_numpy(Af).to(DEV)
        Bg = torch.from_numpy(Bf).to(DEV)
        M = Ag.T @ Bg
        del Ag, Bg
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        del M
        R = (U @ Vh).cpu().numpy()
        del U, Vh
        return R
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        U, _, Vt = np.linalg.svd(Af.T @ Bf, full_matrices=False)
        return (U @ Vt).astype(np.float32)


# ---------------------------- splits ----------------------------
rng = np.random.RandomState(args.split_seed)
perm = rng.permutation(N)
tr, te = perm[:N // 2], perm[N // 2:]
half = len(tr) // 2
POS_A = np.arange(half)                 # positions within tr used to FIT while sweeping
POS_B = np.arange(half, len(tr))        # positions within tr used to RANK layers
IDX_B = tr[POS_B]
if args.rank_n and args.rank_n < len(IDX_B):
    IDX_B = IDX_B[:args.rank_n]          # cheaper ranking signal for the big models

CAND = list(range(max(1, int(args.lo * L)), min(L - 1, int(args.hi * L)) + 1, args.step))
print(f'[{args.tag}] {N} facts | {L} layers | hidden {H} | {len(CAND)} candidates {CAND}'
      f' | rank on {len(IDX_B)} items', flush=True)

base_te, ARG = {}, {}
for lg in LANGS:
    base_te[lg] = margins(lg, te); ARG[f'arg_base_te_{lg}'] = last_codes()
base_tr = {lg: margins(lg, tr) for lg in LANGS}
base_ne = float(np.mean([auroc(base_te[l], y[te]) for l in NONEN]))
SC = dict(tr=tr, te=te, y=y, langs=np.array(LANGS), split_seed=args.split_seed, **ARG)
for _l in LANGS:
    SC[f'base_te_{_l}'] = base_te[_l]; SC[f'base_tr_{_l}'] = base_tr[_l]


def save_scores():
    if args.save_scores:
        os.makedirs('results', exist_ok=True)
        np.savez_compressed(f'results/scores_{args.tag}.npz', **SC)


save_scores()
print(f'[{args.tag}] held-out baseline: EN {auroc(base_te["en"], y[te]):.3f} | '
      f'non-EN {base_ne:.3f}', flush=True)

T_EN = float(np.median(base_tr['en']))
VEN = (base_te['en'] > T_EN).astype(int)
EN_RIGHT = (VEN == y[te])

# English is never rotated, so its activations are fixed for the whole run
clear_rots()
EN_ACT = capture('en', tr, CAND)   # English is never rotated
print(f'[{args.tag}] captured English at {len(CAND)} layers', flush=True)

stacks = {lg: {} for lg in NONEN}        # lang -> {layer: (R, ms, md)}
chosen = {lg: [] for lg in NONEN}
res = dict(model=args.model, tag=args.tag, L=L, hidden=H, N=N, langs=LANGS,
           split_seed=args.split_seed, ctrl_seeds_final=args.ctrl_seeds_final,
           step=args.step, depth=args.depth, candidates=CAND,
           baseline_nonen=base_ne, baseline_en=auroc(base_te['en'], y[te]),
           baseline_per_lang={l: auroc(base_te[l], y[te]) for l in LANGS},
           stages={}, configs={})


def save():
    os.makedirs('results', exist_ok=True)
    json.dump(res, open(f'results/lookup_{args.tag}.json', 'w'), indent=1)


for stage in range(1, args.depth + 1):
    print(f'[{args.tag}] ===== stage {stage} =====', flush=True)
    res['stages'][f'stage{stage}'] = {}
    for lg in NONEN:
        banned = set()
        for c in chosen[lg]:
            banned |= {c - 1, c, c + 1}
        avail = [l for l in CAND if l not in banned]
        if not avail:
            continue
        set_rots(stacks[lg])
        acts = capture(lg, tr, avail)     # under this language's current stack
        clear_rots()
        scores = []
        for li in avail:
            ms = acts[li][POS_A].mean(0).astype(np.float32)
            md = EN_ACT[li][POS_A].mean(0).astype(np.float32)
            R = procrustes(acts[li][POS_A] - ms, EN_ACT[li][POS_A] - md)
            trial = dict(stacks[lg]); trial[li] = (R, ms, md)
            set_rots(trial)
            s = auroc(margins(lg, IDX_B), y[IDX_B])
            clear_rots()
            scores.append((s, li))
        scores.sort(reverse=True)
        best_s, best_l = scores[0]
        # refit the winner on the FULL training half
        ms = acts[best_l].mean(0).astype(np.float32)
        md = EN_ACT[best_l].mean(0).astype(np.float32)
        R = procrustes(acts[best_l] - ms, EN_ACT[best_l] - md)
        stacks[lg][best_l] = (R, ms, md)
        chosen[lg].append(best_l)
        del acts
        res['stages'][f'stage{stage}'][lg] = dict(
            sweep=[(l, s) for s, l in scores], chosen=best_l, rank_score=best_s)
        print(f'   {lg}: layer {best_l} ({best_l/L:.0%}) rank-score {best_s:.3f} '
              f'| stack {chosen[lg]}', flush=True)
        save()

    # ---------- held-out evaluation of the stack as it stands ----------
    per = {}
    for lg in NONEN:
        set_rots(stacks[lg])
        m_te = margins(lg, te)
        SC[f'arg_d{stage}_te_{lg}'] = last_codes()
        m_tr = margins(lg, tr)
        clear_rots()
        SC[f'd{stage}_te_{lg}'] = m_te; SC[f'd{stage}_tr_{lg}'] = m_tr
        t_l = float(np.median(m_tr))
        v = (m_te > t_l).astype(int)
        per[lg] = dict(layers=list(chosen[lg]),
                       auroc_before=auroc(base_te[lg], y[te]),
                       auroc=auroc(m_te, y[te]),
                       acc=float((v == y[te]).mean()),
                       directional=float(1.0 - (EN_RIGHT & (v != y[te])).mean() /
                                         max(EN_RIGHT.mean(), 1e-9)))
    ne = float(np.mean([per[l]['auroc'] for l in NONEN]))
    cfg = dict(per_lang=per, nonen=ne, gain=ne - base_ne,
               mean_acc=float(np.mean([per[l]['acc'] for l in NONEN])),
               mean_directional=float(np.mean([per[l]['directional'] for l in NONEN])))
    print(f'[{args.tag}] HELD-OUT depth {stage}: non-EN {base_ne:.3f} -> {ne:.3f} '
          f'({ne-base_ne:+.3f}) | acc {cfg["mean_acc"]:.3f} '
          f'| directional {cfg["mean_directional"]:.3f}', flush=True)

    # ---------- misaligned control for this stack ----------
    # Control: same layers, correspondence destroyed. At depth 1 this mirrors the real
    # procedure exactly. At depth > 1 the real stack is fitted sequentially while this is
    # refitted from unrotated activations, which is an approximation - recorded below.
    rs = np.random.RandomState(7)
    ctrl = []
    cap_c = {}
    for lg in NONEN:
        set_rots({})                       # capture raw; the control refits the whole stack
        cap_c[lg] = capture(lg, tr, chosen[lg])
        clear_rots()
    n_ctrl = args.ctrl_seeds_final if (stage == args.depth and args.ctrl_seeds_final) else args.seeds
    for s in range(n_ctrl):
        vals = []
        for lg in NONEN:
            trial = {}
            for li in chosen[lg]:
                ms = cap_c[lg][li].mean(0).astype(np.float32)
                md = EN_ACT[li].mean(0).astype(np.float32)
                q = rs.permutation(len(tr))
                trial[li] = (procrustes(cap_c[lg][li] - ms,
                                        (EN_ACT[li].astype(np.float32) - md)[q]), ms, md)
            set_rots(trial)
            m_c = margins(lg, te)
            SC[f'd{stage}_ctrl{s}_te_{lg}'] = m_c
            vals.append(auroc(m_c, y[te]))
            clear_rots()
        ctrl.append(float(np.mean(vals)))
        print(f'   control {s}: {ctrl[-1]:.3f}', flush=True)
    del cap_c
    ctrl = np.array(ctrl)
    cfg.update(control=ctrl.tolist(), beats=float((ctrl < ne).mean()),
               z=float((ne - ctrl.mean()) / (ctrl.std() + 1e-9)),
               control_exact=(stage == 1))
    print(f'[{args.tag}] control {ctrl.mean():.3f}+-{ctrl.std():.3f} | '
          f'beats {(ctrl < ne).mean()*100:.0f}% | z {cfg["z"]:+.2f}', flush=True)
    res['configs'][f'depth{stage}'] = cfg
    save()
    save_scores()

# ---------------------------- the lookup table ----------------------------
res['lookup'] = {lg: [dict(layer=int(li), shift_norm=float(np.linalg.norm(
                          stacks[lg][li][2] - stacks[lg][li][1])))
                      for li in chosen[lg]] for lg in NONEN}
save()
if args.save_weights:
    blob = {}
    for lg in NONEN:
        for li in chosen[lg]:
            R, ms, md = stacks[lg][li]
            blob[f'{lg}_{li}_R'] = R.astype(np.float16)
            blob[f'{lg}_{li}_mu_src'] = ms.astype(np.float16)
            blob[f'{lg}_{li}_mu_dst'] = md.astype(np.float16)
    np.savez_compressed(f'results/lookup_{args.tag}.npz', **blob)
    print(f'[{args.tag}] weights saved', flush=True)

print(f'[{args.tag}] DONE ' + ' | '.join(f'{lg}:{chosen[lg]}' for lg in NONEN), flush=True)

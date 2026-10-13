#!/usr/bin/env python3
"""Build a language-specific intervention lookup table, optionally fitting the maps on extra
UNLABELLED parallel claims (--aux_data, Appendix I: the further 2,172 translated fact-checked
claims). Each extra set is centred on its own mean; the applied means stay those of the labelled
fit half. Labels are used only to rank layers. The scrambled control scrambles the extra pairs too.
Without --aux_data this is run_lookup.py.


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
layers are near-duplicates.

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
ap.add_argument('--map', default='default', choices=['default', 'canonical'])
ap.add_argument('--rank_cv', action='store_true')
ap.add_argument('--aux_data', default='')
ap.add_argument('--aux_n', type=int, default=0)
ap.add_argument('--save_scores', action='store_true',
                help='also write every claim\'s score to results/scores_<tag>.npz')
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
AUX_IDX = np.arange(0)
if args.aux_data:
    _aux = [a for a in json.load(open(args.aux_data, encoding='utf-8')) if all(a.get(l) for l in LANGS)]
    _ev = {d['en'].strip().lower() for d in data}
    _aux = [a for a in _aux if a['en'].strip().lower() not in _ev]   # never a labelled claim
    if args.aux_n:
        _aux = _aux[:args.aux_n]
    AUX_IDX = np.arange(N, N + len(_aux))
    data = data + [{l: a[l] for l in LANGS} for a in _aux]
    print(f'aux: {len(_aux)} unlabelled parallel claims join the map fits', flush=True)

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
                                return_tensors='pt', return_dict=True)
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


def canonical(U, S, Vh, n):
    """R = Uk Vk^T on the fitted span plus the polar factor of P_U-perp P_V-perp elsewhere, so that
    h R = h for every h orthogonal to both spans. Row-vector convention (h @ R), as in the hooks."""
    d = U.shape[0]
    k = int(min((S > S[0] * 1e-6).sum().item(), n - 1))
    Uk, Vk = U[:, :k], Vh[:k].T
    I = torch.eye(d, device=U.device, dtype=U.dtype)
    Nm = (I - Uk @ Uk.T) @ (I - Vk @ Vk.T)
    W, _, Zh = torch.linalg.svd(Nm)
    del Nm, I
    return Uk @ Vk.T + W[:, :d - k] @ Zh[:d - k]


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
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        del M
        if args.map == 'canonical':
            R = canonical(U, S, Vh, Af.shape[0]).cpu().numpy()
        else:
            R = (U @ Vh).cpu().numpy()
        del U, Vh
        return R
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        U, S, Vt = np.linalg.svd(Af.T @ Bf, full_matrices=False)
        if args.map == 'canonical':
            return canonical(torch.from_numpy(U), torch.from_numpy(S), torch.from_numpy(Vt),
                             Af.shape[0]).numpy().astype(np.float32)
        return (U @ Vt).astype(np.float32)


# ---------------------------- splits ----------------------------
rng = np.random.RandomState(0)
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

base_te = {lg: margins(lg, te) for lg in LANGS}
base_tr = {lg: margins(lg, tr) for lg in LANGS}
base_ne = float(np.mean([auroc(base_te[l], y[te]) for l in NONEN]))
SC = dict(tr=tr, te=te, y=y, langs=np.array(LANGS))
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
EN_AUX = capture('en', AUX_IDX, CAND) if len(AUX_IDX) else None


def aux_cat(A, B, li, AA, perm=None):
    if AA is None:
        return A, B
    SA = AA[li].astype(np.float32); SA = SA - SA.mean(0)
    DA = EN_AUX[li].astype(np.float32); DA = DA - DA.mean(0)
    if perm is not None:
        DA = DA[perm]
    return (np.concatenate([np.asarray(A, np.float32), SA]),
            np.concatenate([np.asarray(B, np.float32), DA]))


print(f'[{args.tag}] captured English at {len(CAND)} layers', flush=True)

stacks = {lg: {} for lg in NONEN}        # lang -> {layer: (R, ms, md)}
chosen = {lg: [] for lg in NONEN}
res = dict(model=args.model, tag=args.tag, L=L, hidden=H, N=N, langs=LANGS,
           map=args.map, rank_cv=args.rank_cv, aux_data=args.aux_data, aux_n=int(len(AUX_IDX)),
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
        aux_acts = capture(lg, AUX_IDX, avail) if len(AUX_IDX) else None
        clear_rots()
        scores = []
        for li in avail:
            ms = acts[li][POS_A].mean(0).astype(np.float32)
            md = EN_ACT[li][POS_A].mean(0).astype(np.float32)
            R = procrustes(*aux_cat(acts[li][POS_A] - ms, EN_ACT[li][POS_A] - md, li, aux_acts))
            trial = dict(stacks[lg]); trial[li] = (R, ms, md)
            set_rots(trial)
            s = auroc(margins(lg, IDX_B), y[IDX_B])
            clear_rots()
            if args.rank_cv:   # the other direction: fit on fold B, score fold A
                ms2 = acts[li][POS_B].mean(0).astype(np.float32)
                md2 = EN_ACT[li][POS_B].mean(0).astype(np.float32)
                R2 = procrustes(*aux_cat(acts[li][POS_B] - ms2, EN_ACT[li][POS_B] - md2, li, aux_acts))
                trial2 = dict(stacks[lg]); trial2[li] = (R2, ms2, md2)
                set_rots(trial2)
                s = 0.5 * (s + auroc(margins(lg, tr[POS_A]), y[tr[POS_A]]))
                clear_rots()
            scores.append((s, li))
        scores.sort(reverse=True)
        best_s, best_l = scores[0]
        # refit the winner on the FULL training half
        ms = acts[best_l].mean(0).astype(np.float32)
        md = EN_ACT[best_l].mean(0).astype(np.float32)
        R = procrustes(*aux_cat(acts[best_l] - ms, EN_ACT[best_l] - md, best_l, aux_acts))
        stacks[lg][best_l] = (R, ms, md)
        chosen[lg].append(best_l)
        del acts, aux_acts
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
    cap_c, cap_ca = {}, {}
    for lg in NONEN:
        set_rots({})                       # capture raw; the control refits the whole stack
        cap_c[lg] = capture(lg, tr, chosen[lg])
        cap_ca[lg] = capture(lg, AUX_IDX, chosen[lg]) if len(AUX_IDX) else None
        clear_rots()
    for s in range(args.seeds):
        vals = []
        for lg in NONEN:
            trial = {}
            for li in chosen[lg]:
                ms = cap_c[lg][li].mean(0).astype(np.float32)
                md = EN_ACT[li].mean(0).astype(np.float32)
                q = rs.permutation(len(tr))
                qa = rs.permutation(len(AUX_IDX)) if len(AUX_IDX) else None
                trial[li] = (procrustes(*aux_cat(cap_c[lg][li] - ms,
                                        (EN_ACT[li].astype(np.float32) - md)[q], li, cap_ca[lg], qa)), ms, md)
            set_rots(trial)
            m_c = margins(lg, te)
            SC[f'd{stage}_ctrl{s}_te_{lg}'] = m_c
            vals.append(auroc(m_c, y[te]))
            clear_rots()
        ctrl.append(float(np.mean(vals)))
        print(f'   control {s}: {ctrl[-1]:.3f}', flush=True)
    del cap_c, cap_ca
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

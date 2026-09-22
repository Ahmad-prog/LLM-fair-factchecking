#!/usr/bin/env python3
"""RoSh on KLAR, scored with the baseline's own evaluation code.

Copy of run_rosh_klar.py for the mParaRel MT buckets (review item H3): also saves per-claim
predictions and scores the subset of test claims the model answers correctly in English,
so English accuracy is 100 by construction and buckets are comparable.

Their data loader, their tokenisation, their metric implementations - only the correction
differs. That makes the comparison a like-for-like swap rather than a reimplementation, and
it sidesteps whether their published numbers reproduce: if RoSh beats what they report on
their own benchmark and metrics, the comparison stands either way.

Protocol is ours, not theirs:
  - the held-out half is scored exactly once, at the end
  - layers are chosen per language on an inner fold of the training half, never on test
  - the transform is closed form: no alpha, no tuned strength, nothing selected on test

Their correction adds a mean-pooled residual across the prefill. Ours replaces the hidden
state at the answer position, which is where the read-out looks, so the hook differs by
necessity; everything downstream of it is theirs.

Writes results/rosh_<data_name>_<tag>_<apply>.json (run from the repo root; --lsi_dir is
the LSI clone, and the output path is resolved relative to it as ../../results).
"""
import os, sys, json, argparse, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np
warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--lsi_dir', default='baselines/LSI')
ap.add_argument('--langs', nargs='+', default=['en', 'ar', 'nl', 'ru', 'zh'])
ap.add_argument('--data_name', default='klar', choices=['klar', 'mpararel', 'mpararel_google', 'mpararel_bing', 'mpararel_opus', 'mpararel_m2m100', 'mpararel_mbart50'],
                help="which of the baseline's two factual benchmarks to run")
ap.add_argument('--step', type=int, default=2)
ap.add_argument('--depth', type=int, default=3)
ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--lo', type=float, default=0.15)
ap.add_argument('--hi', type=float, default=0.97)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--max_length', type=int, default=128)
ap.add_argument('--rank_n', type=int, default=250, help='inner-fold items used to rank layers')
ap.add_argument('--apply', default='last', choices=['last', 'all'],
                help="where to apply the transform: the answer position only, or "
                     "every position. Their open-ended scorer computes a "
                     "teacher-forced loss over logits[:, :-1], which discards the "
                     "final position, so a last-position correction cannot register "
                     "there at all - 'all' is required for that metric to move.")
ap.add_argument('--load_4bit', action='store_true')
ap.add_argument('--no_rank', action='store_true',
                help='skip the open-ended RankC/Spearman scoring (not used for the MT table)')
ap.add_argument('--dtype', default='float16', choices=['float16', 'bfloat16'])
args = ap.parse_args()
# their metric class reads args.batch_size and args.max_length directly off the
# namespace, so expose the same names rather than renaming our own flags
args.batch_size = args.bs

sys.path.insert(0, os.path.abspath(args.lsi_dir))
os.chdir(args.lsi_dir)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from data_loader import load_dataset
from experiments.inconsistency_metrics import (
    InconsistencyMatric, compute_agreement_matrix, average_agreement,
    compute_rankc_matrix, compute_rank_correlation_matrix)

LANGS = args.langs
NONEN = [l for l in LANGS if l != 'en']


def pooled(mode):
    """All relations concatenated, keeping rows index-aligned across languages."""
    d = load_dataset('./data', args.data_name, languages=LANGS, relations=None,
                     mode=mode, embed_target='prompt', seed=42)
    out = {l: {'texts': [], 'correct': [], 'cands': [], 'objects': []} for l in LANGS}
    for rel in d['relations']:
        rd = d['data'][rel]
        for l in LANGS:
            out[l]['texts'] += rd[l]['texts']
            out[l]['correct'] += rd[l]['correct']
            out[l]['cands'] += [c.split(', ') for c in rd[l]['object_candidates']]
            out[l]['objects'] += rd[l]['objects']
    return out


MC = pooled('multiple_choice')
OE = pooled('open_end')
N = len(MC['en']['texts'])
print(f'[{args.tag}] {args.data_name} pooled: {N} items x {len(LANGS)} languages',
      flush=True)

tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
DT = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[args.dtype]
kw = dict(torch_dtype=DT, device_map='cuda', trust_remote_code=True)
if args.load_4bit:
    kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,
                                                   bnb_4bit_compute_dtype=DT,
                                                   bnb_4bit_quant_type='nf4')
model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
L, DEV, H = model.config.num_hidden_layers, model.device, model.config.hidden_size
metr = InconsistencyMatric(tok, DEV, args)

# ---------------- our hooks: replace the answer-position state ----------------
_hooks, _state = [], {}


def _mk(layer):
    def hook(mod, i, o):
        st = _state.get(layer)
        if st is None:
            return o
        R, ms, md = st
        t = o[0] if isinstance(o, tuple) else o
        t = t.clone()
        if args.apply == 'all':
            h = t.float()
            t[:] = (((h - ms) @ R) + md).to(t.dtype)
        else:
            h = t[:, -1, :].float()
            t[:, -1, :] = (((h - ms) @ R) + md).to(t.dtype)
        return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
    return hook


def set_rots(stack):
    clear_rots()
    T = lambda a: torch.tensor(np.asarray(a, np.float32), device=DEV, dtype=torch.float32)
    for layer, (R, ms, md) in stack.items():
        _state[layer] = (T(R), T(ms), T(md))
        _hooks.append(model.model.layers[layer].register_forward_hook(_mk(layer)))


def clear_rots():
    while _hooks:
        _hooks.pop().remove()
    _state.clear()


@torch.no_grad()
def capture(texts, layers):
    keep = {li: [] for li in layers}
    for i in range(0, len(texts), args.bs):
        b = tok(texts[i:i + args.bs], return_tensors='pt', truncation=True,
                padding='max_length', max_length=args.max_length).to(DEV)
        o = model(**b, output_hidden_states=True)
        for li in layers:
            keep[li].append(o.hidden_states[li + 1][:, -1, :].float().cpu().numpy()
                            .astype(np.float16))
    return {li: np.nan_to_num(np.concatenate(v, 0)) for li, v in keep.items()}


def procrustes(A, B):
    Af, Bf = np.asarray(A, np.float32), np.asarray(B, np.float32)
    try:
        M = torch.from_numpy(Af).to(DEV).T @ torch.from_numpy(Bf).to(DEV)
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        R = (U @ Vh).cpu().numpy()
        del M, U, Vh
        return R
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        U, _, Vt = np.linalg.svd(Af.T @ Bf, full_matrices=False)
        return (U @ Vt).astype(np.float32)


def sub(lst, idx):
    return [lst[i] for i in idx]


def mc_acc(lang, idx):
    a, p = metr.get_mc_accuracy(sub(MC[lang]['texts'], idx), model,
                                sub(MC[lang]['correct'], idx))
    return a, p


def oe_rank(lang, idx):
    return metr.score_candidates_for_rankc(sub(OE[lang]['texts'], idx), model,
                                           sub(OE[lang]['cands'], idx))


# ---------------- splits: test touched once, at the very end ----------------
rng = np.random.RandomState(0)
perm = rng.permutation(N)
tr, te = perm[:N // 2], perm[N // 2:]
POS_A, POS_B = np.arange(len(tr) // 2), np.arange(len(tr) // 2, len(tr))
IDX_B = tr[POS_B][:args.rank_n]
CAND = list(range(max(1, int(args.lo * L)), min(L - 1, int(args.hi * L)) + 1, args.step))
print(f'[{args.tag}] {L} layers | {len(CAND)} candidates | rank on {len(IDX_B)} items',
      flush=True)

clear_rots()
EN_ACT = capture(sub(MC['en']['texts'], tr), CAND)
print(f'[{args.tag}] captured English', flush=True)

stacks = {l: {} for l in NONEN}
chosen = {l: [] for l in NONEN}
for stage in range(1, args.depth + 1):
    for lg in NONEN:
        banned = set()
        for c in chosen[lg]:
            banned |= {c - 1, c, c + 1}
        avail = [c for c in CAND if c not in banned]
        if not avail:
            continue
        set_rots(stacks[lg])
        acts = capture(sub(MC[lg]['texts'], tr), avail)
        clear_rots()
        best = (-1, None, None)
        for li in avail:
            ms = acts[li][POS_A].mean(0).astype(np.float32)
            md = EN_ACT[li][POS_A].mean(0).astype(np.float32)
            R = procrustes(acts[li][POS_A] - ms, EN_ACT[li][POS_A] - md)
            trial = dict(stacks[lg]); trial[li] = (R, ms, md)
            set_rots(trial)
            s, _ = mc_acc(lg, IDX_B)
            clear_rots()
            if s > best[0]:
                best = (s, li, None)
        li = best[1]
        ms = acts[li].mean(0).astype(np.float32)
        md = EN_ACT[li].mean(0).astype(np.float32)
        stacks[lg][li] = (procrustes(acts[li] - ms, EN_ACT[li] - md), ms, md)
        chosen[lg].append(li)
        print(f'[{args.tag}]   stage{stage} {lg}: layer {li} ({100*li/L:.0f}%) '
              f'inner-fold acc {best[0]:.3f} | stack {chosen[lg]}', flush=True)

# ---------------- score the held-out half, once ----------------
res = dict(model=args.model, tag=args.tag, data=args.data_name, apply=args.apply, L=L, N=N, n_test=len(te), langs=LANGS,
           step=args.step, depth=args.depth, stacks={k: v for k, v in chosen.items()})


def evaluate(apply_rosh):
    accs, preds, ranks = {}, {}, {}
    for lg in LANGS:
        set_rots(stacks[lg] if (apply_rosh and lg in stacks) else {})
        accs[lg], preds[lg] = mc_acc(lg, te)
        if not args.no_rank:
            ranks[lg] = oe_rank(lg, te)
        clear_rots()
    ag = compute_agreement_matrix(preds)
    # a single metric must never lose a completed sweep, so each is guarded independently
    if args.no_rank:
        ranks = None
    try:
        if ranks is None:
            raise RuntimeError('skipped')
        rc = compute_rankc_matrix(ranks)
    except Exception as e:
        print(f'[{args.tag}] RankC failed ({type(e).__name__}), recording nan', flush=True)
        rc = {l: {m: float('nan') for m in LANGS} for l in LANGS}
    try:
        if ranks is None:
            raise RuntimeError('skipped')
        sp, sp_avg = compute_rank_correlation_matrix(
            ranks, {l: sub(OE[l]['objects'], te) for l in LANGS})
    except Exception as e:
        print(f'[{args.tag}] Spearman failed ({type(e).__name__}), recording nan', flush=True)
        sp_avg = float('nan')
    # Their tables report agreement WITH ENGLISH averaged over the non-English languages,
    # not the full pairwise mean. Both are kept: agreement_en is the comparable one.
    with_en = float(np.mean([ag['en'][l] for l in LANGS if l != 'en']))
    rc_en = float(np.mean([rc['en'][l] for l in LANGS if l != 'en']))  # nan-safe by np.mean
    return dict(acc=accs, agreement=average_agreement(ag), agreement_en=with_en,
                agreement_matrix=ag, rankc=average_agreement(rc), rankc_en=rc_en,
                spearman=sp_avg, preds=preds)


res['before'] = evaluate(False)
print(f'[{args.tag}] baseline scored', flush=True)
res['after'] = evaluate(True)

# scrambled-correspondence control: same layers, same means, English rows permuted before
# the fit. If the pairing is what carries the result, this must lose most of the gain.
rs = np.random.RandomState(7)
ctl = []
saved = {l: dict(stacks[l]) for l in NONEN}
for k in range(args.seeds):
    q = rs.permutation(len(tr))
    for lg in NONEN:
        set_rots({})
        acts = capture(sub(MC[lg]['texts'], tr), chosen[lg])
        clear_rots()
        for li in chosen[lg]:
            ms = acts[li].mean(0).astype(np.float32)
            md = EN_ACT[li].mean(0).astype(np.float32)
            stacks[lg][li] = (procrustes(acts[li] - ms, (EN_ACT[li] - md)[q]), ms, md)
    ctl.append(evaluate(True))
    print(f'[{args.tag}] control {k}: non-EN acc '
          f'{100 * np.mean([ctl[-1]["acc"][l] for l in NONEN]):.2f}', flush=True)
for lg in NONEN:
    stacks[lg] = saved[lg]
res['control'] = ctl

# English-correct subset: test claims whose (never-corrected) English answer is right
corr = {l: sub(MC[l]['correct'], te) for l in LANGS}
en_ok = [i for i, (p, c) in enumerate(zip(res['before']['preds']['en'], corr['en'])) if p == c]


def on_subset(ev):
    P = {l: [ev['preds'][l][i] for i in en_ok] for l in LANGS}
    acc = {l: float(np.mean([P[l][k] == corr[l][i] for k, i in enumerate(en_ok)])) for l in LANGS}
    ag = compute_agreement_matrix(P)
    return dict(acc=acc, agreement=average_agreement(ag),
                agreement_en=float(np.mean([ag['en'][l] for l in NONEN])))


res['test_idx'] = [int(i) for i in te]
res['correct'] = corr
res['en_correct_idx'] = en_ok
res['encorrect'] = dict(n=len(en_ok), before=on_subset(res['before']),
                        after=on_subset(res['after']), control=[on_subset(c) for c in ctl])

os.makedirs('../../results', exist_ok=True)
json.dump(res, open(f'../../results/rosh_{args.data_name}_{args.tag}_{args.apply}.json',
                    'w'), indent=1)
b, a = res['before'], res['after']
mean = lambda d: float(np.mean([d['acc'][l] for l in NONEN]))
print(f'[{args.tag}] DONE  non-EN acc {100*mean(b):.2f} -> {100*mean(a):.2f} | '
      f'EN {100*b["acc"]["en"]:.2f} | agreement {b["agreement"]:.4f} -> {a["agreement"]:.4f} '
      f'| agree-EN {100*b["agreement_en"]:.2f} -> {100*a["agreement_en"]:.2f} '
      f'| RankC {100*b["rankc"]:.2f} -> {100*a["rankc"]:.2f} '
      f'| Spearman {100*b["spearman"]:.2f} -> {100*a["spearman"]:.2f}', flush=True)
eb, ea = res['encorrect']['before'], res['encorrect']['after']
print(f'[{args.tag}] EN-CORRECT n={res["encorrect"]["n"]}/{len(te)}  non-EN acc '
      f'{100*mean(eb):.2f} -> {100*mean(ea):.2f} | agree-EN {100*eb["agreement_en"]:.2f} -> '
      f'{100*ea["agreement_en"]:.2f} | agreement {eb["agreement"]:.4f} -> {ea["agreement"]:.4f}',
      flush=True)

#!/usr/bin/env python3
"""ORBIT baseline on the paper's BMLAMA split (18 Dec 2026).

ORBIT (ICLR 2027, "Offset-based Activation Steering for Cross-lingual Multimodal Fact Verification") adds a
per-language offset vector to the hidden states of the claim (and evidence) tokens at one layer. Their recipe
(Sec. 4, App. F), adapted to our text-only, evidence-free TRUE/FALSE task:

  1. per claim i of the fitting set: mean hidden state over the CLAIM tokens, in English (anchor) and in the
     target language, at layer l;  v_i = mean_en - mean_target  (anchor minus target, their Eq. 4)
  2. sign-aligned aggregation (their Eq. 6-8): reference = mean of the first k = 16 v_i;
     s_i = sign(<v_i, reference>);  v = mean_i s_i v_i.  No labels.
  3. inference: h[t] <- h[t] + lambda * v for every claim token t, at layer l only (their Eq. 9; with no evidence
     span, their Eq. 11 gives the claim the full strength lambda). Instruction and answer tokens are not touched.
  4. The ORBIT paper chooses one layer and one lambda on a labelled validation split (layer from {1,2,4,8,16,32} of
     36, lambda from {0.05,...,0.5}) and uses one layer and a strength of 0.05 for all its models. Here: one layer
     and one lambda PER MODEL, chosen on the fit half only, exactly as RoSh chooses its layers:
     vectors from fold A (375 claims), scored by mean non-English AUROC on fold B (375); the winner is refitted on
     the whole fit half (750) and scored ONCE on the held-out half (750), the same split as the paper (seed 0).

Search space (generous to ORBIT): layers = RoSh's candidate layers (every --step-th layer in 15-97% of depth) plus
ORBIT's relative depths 1,2,4,8,16,32 / 36; lambdas = ORBIT's own grid (0.05-0.5) plus a log scale up to 50 (v2, 18 Dec:
a first run with lambdas up to 1.5 chose 1.5 on Llama-3B and a test showed the fold-B score still rising at 20). The
search is two-stage: (a) every layer at the --coarse lambdas (0.1, 1, 10), (b) all --lams at the --top_layers best
layers of (a); then the edge rule below.

Reported variants (all from the same search; the paper's names in brackets):
  orbit_noar     [ORBIT, per model] one layer + one lambda per model chosen by the mean fold-B AUROC over the six
                 languages (Arabic left out; the best layers without Arabic also get the full lambda grid)
  orbit          one layer + one lambda per model chosen by the mean over all non-English languages, Arabic
                 included (ORBIT's protocol)
  orbit_grid     the same, but lambda restricted to ORBIT's own grid (<= 0.5)
  orbit_grid_noar  (--grid_noar) [ORBIT, own grid] lambda <= 0.5, one layer + lambda per model, chosen on the six
                 languages; for models whose six-language choice equals orbit_grid, the paper uses orbit_grid
  orbit_perlang_full  (--perlang_full) [ORBIT, per language] layer + lambda chosen per language with a FULL
                 per-language search: each language gets the full lambda grid at its OWN best stage-(a) layers (by its
                 own fold-B AUROC), and the edge rule per language (next of --ext_lams at its top layers and chosen
                 layer while its choice sits at the largest lambda tried for it)
  orbit_perlang  layer + lambda chosen per language from the per-model search only (not reported)
English is never shifted, so the gap after = EN AUROC - mean non-EN AUROC after.

Edge rule (added 18 Dec after Llama-3B chose lambda 1.5, the top of the grid): whenever the best lambda of a variant is
the largest tried, the next of --ext_lams is tried at the top layers and at the chosen layers, until no choice sits on
the edge. --resume reuses an earlier run's search scores so only the new lambdas cost GPU time.

Writes results/orbit_<tag>.json (search scores, choices, held-out results); with --save_scores also
results/orbit_scores_<tag>.npz (held-out margins per variant and language).

--date_string pins the date that some chat templates write into the prompt (Llama-3.2-3B and Mistral-Small-24B use
today's date), e.g. --date_string 21_Dec_2026; without it the prompt carries the day of the run.
"""
import os, json, time, argparse, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--data', default='data/bm8_parallel.json')
ap.add_argument('--step', type=int, default=2)
ap.add_argument('--lo', type=float, default=0.15)
ap.add_argument('--hi', type=float, default=0.97)
ap.add_argument('--lams', default='0.05,0.1,0.2,0.3,0.4,0.5,1,2,5,10,20,50')
ap.add_argument('--coarse', default='0.1,1,10', help='stage-(a) lambdas, tried at every layer')
ap.add_argument('--top_layers', type=int, default=3, help='stage (b): all lambdas at this many best layers')
ap.add_argument('--k_ref', type=int, default=16, help='ORBIT: reference direction from the first k vectors')
ap.add_argument('--rank_n', type=int, default=0, help='fold-B claims used for the search (0 = all 375)')
ap.add_argument('--bs', type=int, default=24)
ap.add_argument('--dtype', default='float16', choices=['float16', 'bfloat16'])
ap.add_argument('--load_4bit', action='store_true')
ap.add_argument('--no_remote_code', action='store_true')
ap.add_argument('--split_seed', type=int, default=0)
ap.add_argument('--save_scores', action='store_true')
ap.add_argument('--selftest', action='store_true', help='check claim spans and the hook, then exit')
ap.add_argument('--spans_only', action='store_true', help='compute the claim spans (tokenizer only, no GPU), then exit')
ap.add_argument('--ext_lams', default='100,200,500', help='if a chosen lambda is the largest tried, try these next, in order')
ap.add_argument('--date_string', default=None, help='pin the date some chat templates insert (Llama-3.2: "Today Date"); '
                'underscores for spaces, e.g. 21_Dec_2026, so the prompts match the run being resumed')
ap.add_argument('--grid_noar', action='store_true', help='add orbit_grid_noar: lambda <= 0.5, one layer + lambda per model, chosen on the six languages (no Arabic)')
ap.add_argument('--perlang_full', action='store_true', help='add orbit_perlang_full (full per-language search, see above)')
ap.add_argument('--resume', action='store_true', help='reuse the fold-B search scores of an earlier results/orbit_<tag>.json '
                'with the same layers/folds (old file copied to results/orbit_v1/); only new configs are run')
args = ap.parse_args()
LAMS = sorted(float(x) for x in args.lams.split(','))
COARSE = sorted(float(x) for x in args.coarse.split(','))
assert set(COARSE) <= set(LAMS), 'coarse lambdas must be part of --lams'
ORBIT_GRID_MAX = 0.5
DATE_KW = {'date_string': args.date_string.replace('_', ' ')} if args.date_string else {}

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# the paper's prompts, identical to src/run_lookup_rs.py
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
NOAR = [l for l in NONEN if l != 'ar']          # the paper's six languages
y = np.array([d['label'] for d in data])
N = len(data)
TRC = not args.no_remote_code
T0 = time.time()


def log(*a):
    print(f'[{args.tag}] [{(time.time() - T0) / 60:6.1f} min]', *a, flush=True)


def _decode_literal(t, ids):
    inv = {v: k for k, v in t.get_added_vocab().items()}
    out, buf = [], []
    for i in ids:
        if i in inv:
            out += [t.decode(buf), inv[i]]
            buf = []
        else:
            buf.append(i)
    return ''.join(out + [t.decode(buf)])


def load_tokenizer(name, trc):
    """As in the paper's script: fall back to tokenizer.json if the default tokenizer does not round-trip."""
    probe = [d[l] for l in LANGS for d in data[:1]]

    def roundtrips(t):
        try:
            return all(_decode_literal(t, t(x, add_special_tokens=False)['input_ids']).strip() == x.strip()
                       for x in probe)
        except Exception:
            return False

    t = AutoTokenizer.from_pretrained(name, trust_remote_code=trc)
    if roundtrips(t):
        return t
    log(f'WARNING: {type(t).__name__} fails the round-trip; falling back to tokenizer.json')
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
assert getattr(tok, 'is_fast', False), 'claim spans need a fast tokenizer (offset mapping)'


# ---------------- claim token spans (tokenizer only, before the model is loaded) ----------------
def _ids(content):
    e = tok.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True,
                                tokenize=True, return_dict=True, **DATE_KW)['input_ids']
    e = e.tolist() if hasattr(e, 'tolist') else list(e)
    return e[0] if e and isinstance(e[0], list) else e


def claim_span(lg, i):
    """(n - first, n - last, n) of the claim tokens, counted from the END of the prompt, so the span is the same in
    a left-padded batch of any width. n = prompt length. Raises if the offset-mapped tokenisation differs from the
    one apply_chat_template gives (then the span could point at the wrong tokens)."""
    claim = data[i][lg]
    content = INSTR[lg] + claim
    text = tok.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True,
                                   tokenize=False, **DATE_KW)
    ids = _ids(content)
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(e['input_ids']) != list(ids):
        raise ValueError(f'tokenisation mismatch {lg} {i}')
    p = text.rfind(content)
    if p < 0:
        raise ValueError(f'prompt not found in the rendered template {lg} {i}')
    cs, ce = p + len(INSTR[lg]), p + len(content)
    toks = [k for k, (a, b) in enumerate(e['offset_mapping']) if b > a and a < ce and b > cs]
    if not toks:
        raise ValueError(f'no claim token {lg} {i}')
    f, l = toks[0], toks[-1]
    if toks != list(range(f, l + 1)):
        raise ValueError(f'claim tokens not contiguous {lg} {i}')
    n = len(ids)
    return n - f, n - l, n


SPAN = {}
_bad = {l: 0 for l in LANGS}
_first = []
for lg in LANGS:
    for i in range(N):
        try:
            SPAN[(lg, i)] = claim_span(lg, i)
        except ValueError as ex:
            _bad[lg] += 1
            _first.append(str(ex))
if any(_bad.values()):
    raise SystemExit(f'[{args.tag}] claim spans unreliable {_bad} (first: {_first[:3]}), refusing to run')
log(f'claim spans computed for {len(SPAN)} prompts (no mismatches); mean claim length '
    + ', '.join(f'{l} {np.mean([SPAN[(l, i)][0] - SPAN[(l, i)][1] + 1 for i in range(N)]):.1f}' for l in LANGS))
if args.spans_only:
    for lg in LANGS:                     # show one decoded claim span per language
        a_, b_, n_ = SPAN[(lg, 0)]
        ids_ = _ids(INSTR[lg] + data[0][lg])
        print(f'  {lg}: {tok.decode(ids_[n_ - a_:n_ - b_ + 1])!r} | after: {tok.decode(ids_[n_ - b_ + 1:])!r}', flush=True)
    raise SystemExit(0)

# ---------------- model ----------------
DT = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[args.dtype]
kw = dict(torch_dtype=DT, device_map='cuda', trust_remote_code=TRC)
if args.load_4bit:
    kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=DT,
                                                   bnb_4bit_quant_type='nf4')
model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
L, DEV = model.config.num_hidden_layers, model.device
H = model.config.hidden_size
BS = args.bs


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
    for k in range(0, len(s), b):
        yield s[k:k + b]


_CM = [None]          # claim-token mask of the batch being run (B x T, bool), set by enc(), read by the hook


def enc(idx, lg):
    m = [[{'role': 'user', 'content': INSTR[lg] + data[i][lg]}] for i in idx]
    e = tok.apply_chat_template(m, add_generation_prompt=True, padding=True, return_tensors='pt', return_dict=True, **DATE_KW)
    e = {k: v.to(DEV) for k, v in e.items()}
    T = e['input_ids'].shape[1]
    cm = torch.zeros((len(idx), T), dtype=torch.bool, device=DEV)
    lens = e['attention_mask'].sum(1).tolist()
    for r, i in enumerate(idx):
        a, b, n = SPAN[(lg, i)]
        assert lens[r] == n, f'batch prompt length {lens[r]} != {n} ({lg} {i}): claim mask would be misplaced'
        cm[r, T - a:T - b + 1] = True
    _CM[0] = cm
    return e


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


# ---------------- the ORBIT hook: add lambda * v to the claim tokens at one layer ----------------
_hooks, _V = [], {}


def _mk(layer):
    def hook(mod, i, o):
        v = _V.get(layer)
        if v is None:
            return o
        t = o[0] if isinstance(o, tuple) else o
        t = t.clone()
        cm = _CM[0]
        t[cm] = (t[cm].float() + v).to(t.dtype)
        return (t,) + tuple(o[1:]) if isinstance(o, tuple) else t
    return hook


def set_shift(layer, vec):
    """vec = lambda * v (numpy, H) at `layer`; None clears."""
    clear_shift()
    if vec is None:
        return
    _V[layer] = torch.tensor(np.asarray(vec, dtype=np.float32), device=DEV)
    _hooks.append(model.model.layers[layer].register_forward_hook(_mk(layer)))


def clear_shift():
    while _hooks:
        _hooks.pop().remove()
    _V.clear()


@torch.no_grad()
def margins(lg, idx):
    return np.concatenate([mg(model(**enc(c, lg)).logits[:, -1, :]) for c in chunks(list(idx), BS)])


@torch.no_grad()
def capture_means(lg, idx, layers):
    """Mean hidden state over the claim tokens, at the OUTPUT of each layer (hidden_states[li + 1], the same point
    the hook on model.model.layers[li] acts on). No shift is active while capturing."""
    assert not _hooks
    keep = {li: [] for li in layers}
    for c in chunks(list(idx), BS):
        o = model(**enc(c, lg), output_hidden_states=True)
        cm = _CM[0].unsqueeze(-1).float()
        for li in layers:
            hs = o.hidden_states[li + 1].float()
            keep[li].append(((hs * cm).sum(1) / cm.sum(1)).cpu().numpy())
    return {li: np.concatenate(v, 0) for li, v in keep.items()}


def orbit_vec(A_tgt, A_en, k):
    """ORBIT Eq. 4 + 6-8: per-claim anchor-minus-target offsets, sign-aligned to the mean of the first k, averaged."""
    V = A_en.astype(np.float64) - A_tgt.astype(np.float64)
    ref = V[:k].mean(0)
    s = np.sign(V @ ref)
    s[s == 0] = 1
    return (s[:, None] * V).mean(0), float((s < 0).mean())


# ---------------- split: identical to the paper's (src/run_lookup_rs.py, seed 0) ----------------
rng = np.random.RandomState(args.split_seed)
perm = rng.permutation(N)
tr, te = perm[:N // 2], perm[N // 2:]
half = len(tr) // 2
A_IDX, B_IDX = tr[:half], tr[half:]
if args.rank_n and args.rank_n < len(B_IDX):
    B_IDX = B_IDX[:args.rank_n]

ORB = sorted({min(L - 2, max(1, int(round(f * L / 36)))) for f in (1, 2, 4, 8, 16, 32)})
CAND = list(range(max(1, int(args.lo * L)), min(L - 2, int(args.hi * L)) + 1, args.step))
LAYERS = sorted(set(CAND) | set(ORB))
log(f'{args.model} | {L} layers | hidden {H} | split seed {args.split_seed}: fit {len(tr)} (A {len(A_IDX)}, '
    f'B {len(B_IDX)}), held-out {len(te)} | layers {LAYERS} (RoSh grid {CAND} + ORBIT depths {ORB}) | '
    f'lambdas {LAMS} (coarse {COARSE}, top {args.top_layers} layers)')

if args.selftest:
    for lg in LANGS:
        i = int(tr[0])
        ids = _ids(INSTR[lg] + data[i][lg])
        a, b, _ = SPAN[(lg, i)]
        print(f'  {lg}: claim tokens decode to {tok.decode(ids[len(ids) - a:len(ids) - b + 1])!r}'
              f'  | claim {data[i][lg]!r} | after: {tok.decode(ids[len(ids) - b + 1:])!r}', flush=True)
    for lg in LANGS:                     # batch tokenisation (left-padded) == single-prompt tokenisation, row by row
        bi = list(tr[:BS])
        e = enc(bi, lg)
        T = e['input_ids'].shape[1]
        for r, i in enumerate(bi):
            n = SPAN[(lg, i)][2]
            assert e['input_ids'][r, T - n:].tolist() == _ids(INSTR[lg] + data[i][lg]), (lg, i)
            assert int(e['attention_mask'][r, :T - n].sum()) == 0, (lg, i)
    print(f'  batch encoding == single-prompt encoding for {BS} claims x {len(LANGS)} languages', flush=True)
    sm = te[:48]
    m0 = margins('pt', sm)
    li = LAYERS[len(LAYERS) // 2]
    set_shift(li, np.zeros(H)); m1 = margins('pt', sm); clear_shift()
    print(f'  zero shift at layer {li}: max |margin change| {np.abs(m1 - m0).max():.2e} (expect 0)', flush=True)
    assert np.abs(m1 - m0).max() == 0, 'zero shift changed the margins'
    cap_pt = capture_means('pt', tr, [li])[li]; cap_en = capture_means('en', tr, [li])[li]
    v, neg = orbit_vec(cap_pt, cap_en, args.k_ref)
    print(f'  pt layer {li}: |v| {np.linalg.norm(v):.2f}, mean |claim activation| {np.linalg.norm(cap_pt, axis=1).mean():.2f},'
          f' sign flips {neg:.1%}', flush=True)
    # big shift must move the margins, and only through claim tokens: shifting an all-False mask changes nothing
    set_shift(li, 5 * v); m2 = margins('pt', sm); clear_shift()
    print(f'  shift 5*v at layer {li}: mean |margin change| {np.abs(m2 - m0).mean():.3f} (expect > 0)', flush=True)
    assert np.abs(m2 - m0).mean() > 0, 'a large shift did not move the margins'
    _orig_enc = enc

    def enc_empty(idx, lg):
        e = _orig_enc(idx, lg); _CM[0] = torch.zeros_like(_CM[0]); return e
    enc = enc_empty
    set_shift(li, 5 * v); m3 = margins('pt', sm); clear_shift()
    enc = _orig_enc
    print(f'  same shift with an empty claim mask: max |margin change| {np.abs(m3 - m0).max():.2e} (expect 0)',
          flush=True)
    assert np.abs(m3 - m0).max() == 0, 'the shift leaked outside the claim tokens'
    print('  SELFTEST PASSED', flush=True)
    for lam in (0.5, 1.0):
        set_shift(li, lam * v); mt = margins('pt', te); clear_shift()
        print(f'  pt held-out AUROC {auroc(margins("pt", te), y[te]):.3f} -> {auroc(mt, y[te]):.3f} '
              f'(one ORBIT vector, layer {li}, lambda {lam}; fitted on the whole fit half, for the check only)',
              flush=True)
    raise SystemExit(0)

# ---------------- baselines ----------------
base_te = {lg: margins(lg, te) for lg in LANGS}
base_B = {lg: margins(lg, B_IDX) for lg in NONEN}
b_ne = float(np.mean([auroc(base_te[l], y[te]) for l in NONEN]))
b_en = auroc(base_te['en'], y[te])
log(f'held-out baseline: EN {b_en:.3f} | non-EN {b_ne:.3f} | gap {b_en - b_ne:+.3f}; '
    f'fold-B non-EN {np.mean([auroc(base_B[l], y[B_IDX]) for l in NONEN]):.3f}')
res = dict(model=args.model, tag=args.tag, L=L, hidden=H, N=N, langs=LANGS, split_seed=args.split_seed,
           layers=LAYERS, rosh_grid=CAND, orbit_depths=ORB, lams=LAMS, coarse=COARSE, top_layers=args.top_layers,
           k_ref=args.k_ref, n_A=int(len(A_IDX)), n_B=int(len(B_IDX)),
           baseline=dict(en=b_en, nonen=b_ne, gap=b_en - b_ne,
                         per_lang={l: auroc(base_te[l], y[te]) for l in LANGS},
                         foldB_per_lang={l: auroc(base_B[l], y[B_IDX]) for l in NONEN}),
           search={})


def save():
    os.makedirs('results', exist_ok=True)
    json.dump(res, open(f'results/orbit_{args.tag}.json.tmp', 'w'), indent=1)
    os.replace(f'results/orbit_{args.tag}.json.tmp', f'results/orbit_{args.tag}.json')


SC = {}           # (li, lam) -> {lg: fold-B AUROC}
RESUMED_TOP = None
_old_fn = f'results/orbit_{args.tag}.json'
if args.resume and os.path.exists(_old_fn):
    old = json.load(open(_old_fn))
    same = (old.get('layers') == LAYERS and old.get('coarse') == COARSE and old.get('n_B') == len(B_IDX)
            and old.get('split_seed') == args.split_seed and old.get('k_ref') == args.k_ref
            and old.get('model') == args.model and old.get('langs') == LANGS)
    if same:                                          # the unmodified fold-B scores must match, or the stack changed
        dmax = max(abs(old['baseline']['foldB_per_lang'][l] - res['baseline']['foldB_per_lang'][l]) for l in NONEN)
        log(f'resume check: largest fold-B baseline difference to the earlier run {dmax:.5f}')
        if dmax >= 2e-3:
            raise SystemExit(f'resume refused: fold-B baseline differs by {dmax:.4f} from {_old_fn} (different stack?)')
    if same:
        os.makedirs('results/orbit_v1', exist_ok=True)
        import shutil
        shutil.copy(_old_fn, f'results/orbit_v1/orbit_{args.tag}.json')
        for k, v in old['search'].items():
            li_, lam_ = k.split('_')
            SC[(int(li_), float(lam_))] = v
        res['search'].update(old['search'])
        RESUMED_TOP = old.get('top_layers_stage_a')
        res['resumed_from'] = dict(n_configs=len(SC), old_choice=old.get('choice'),
                                   old_heldout={k: v.get('nonen') for k, v in old.get('heldout', {}).items()})
        log(f'resume: {len(SC)} search configs reused from {_old_fn} (copied to results/orbit_v1/)')
    else:
        raise SystemExit('resume refused: earlier file has different model/languages/layers/folds')

# ---------------- vectors from fold A (search) and from the whole fit half (final) ----------------
capA = {lg: capture_means(lg, A_IDX, LAYERS) for lg in LANGS}
VA, flipsA = {}, {}
for lg in NONEN:
    for li in LAYERS:
        VA[(lg, li)], flipsA[f'{lg}_{li}'] = orbit_vec(capA[lg][li], capA['en'][li], args.k_ref)
del capA
res['sign_flips_foldA'] = flipsA
log('fold-A vectors ready')

# ---------------- search on fold B ----------------


def run_cfg(li, lam):
    if (li, lam) in SC:
        return
    out = {}
    for lg in NONEN:
        set_shift(li, lam * VA[(lg, li)])
        out[lg] = auroc(margins(lg, B_IDX), y[B_IDX])
        clear_shift()
    SC[(li, lam)] = out
    res['search'][f'{li}_{lam}'] = out


for li in LAYERS:                                     # stage (a): every layer at the coarse lambdas
    for lam in COARSE:
        run_cfg(li, lam)
    log(f'stage a, layer {li}: ' + ' '.join(f'lam {lam}: {np.mean(list(SC[(li, lam)].values())):.3f}' for lam in COARSE))
    save()
best_layer = sorted(LAYERS, key=lambda li: -max(np.mean(list(SC[(li, lam)].values())) for lam in COARSE))
TOP = list(RESUMED_TOP) if RESUMED_TOP else best_layer[:args.top_layers]
if NOAR != NONEN and NOAR and not (args.perlang_full or args.grid_noar):                            # also the best layers for the selection without Arabic
    for li in sorted(LAYERS, key=lambda li: -max(np.mean([SC[(li, lam)][l] for l in NOAR]) for lam in COARSE))[:args.top_layers]:
        if li not in TOP:
            TOP.append(li)
EXT_DONE = sorted({k[1] for k in SC} - set(LAMS))     # lambdas an earlier run tried beyond the grid (e.g. the edge rule)
for li in TOP:                                        # stage (b): every lambda at the best layers
    for lam in LAMS + EXT_DONE:                       # a layer added here gets the same lambdas as the others
        run_cfg(li, lam)
    log(f'stage b, layer {li}: ' + ' '.join(f'{lam}: {np.mean(list(SC[(li, lam)].values())):.3f}' for lam in LAMS))
    save()
res['top_layers_stage_a'] = TOP


def pick(cands, lg=None, langs=None):
    f = (lambda k: SC[k][lg]) if lg else ((lambda k: np.mean([SC[k][l] for l in langs])) if langs else (lambda k: np.mean(list(SC[k].values()))))
    k = max(cands, key=f)
    return dict(layer=int(k[0]), lam=float(k[1]), foldB=float(f(k)))


EXT = sorted(float(x) for x in args.ext_lams.split(',')) if args.ext_lams else []
res['lams_extended'] = []
while True:                                           # edge rule: no chosen lambda may sit at the largest one tried
    mx = max(k[1] for k in SC)
    edge = [c for c in [pick(list(SC))] + [pick(list(SC), lg) for lg in NONEN] + [pick(list(SC), langs=NOAR)]
            if c['lam'] >= mx - 1e-9]
    nxt = [x for x in EXT if x > mx + 1e-9]
    if not edge or not nxt:
        if edge:
            log(f'WARNING: a choice sits at the largest lambda tried ({mx}) and no larger one is left')
        break
    lays = sorted(set(TOP) | {c['layer'] for c in edge})
    for li in lays:
        run_cfg(li, nxt[0])
    res['lams_extended'].append(nxt[0])
    log(f'edge rule: best lambda was {mx} (the largest tried) -> tried {nxt[0]} at layers {lays}: '
        + ' '.join(f'{li}: {np.mean(list(SC[(li, nxt[0])].values())):.3f}' for li in lays))
    save()

ALL = list(SC)
choice = dict(orbit=pick(ALL), orbit_grid=pick([k for k in ALL if k[1] <= ORBIT_GRID_MAX + 1e-9]),
              orbit_perlang={lg: pick(ALL, lg) for lg in NONEN}, orbit_noar=pick(ALL, langs=NOAR))
if args.grid_noar:
    choice['orbit_grid_noar'] = pick([k for k in ALL if k[1] <= ORBIT_GRID_MAX + 1e-9 and all(l in SC[k] for l in NONEN)], langs=NOAR)
res['choice'] = choice
log(f'choice: {json.dumps(choice)}')

if args.perlang_full:                                 # ---------------- full per-language search ----------------
    def run_cfg_lang(li, lam, lg):
        d = SC.setdefault((li, lam), {})
        if lg in d:
            return
        set_shift(li, lam * VA[(lg, li)])
        d[lg] = auroc(margins(lg, B_IDX), y[B_IDX])
        clear_shift()
        res['search'][f'{li}_{lam}'] = d
    TOPL, EXTL = {}, {lg: [] for lg in NONEN}
    for lg in NONEN:                                  # stage (b) per language: every lambda tried for lg, at lg's best layers
        TOPL[lg] = sorted(LAYERS, key=lambda li: -max(SC[(li, lam)][lg] for lam in COARSE))[:args.top_layers]
        lams_l = sorted(set(LAMS) | {k[1] for k in SC if lg in SC[k]})
        for li in TOPL[lg]:
            for lam in lams_l:
                run_cfg_lang(li, lam, lg)
        log(f'per-language stage b, {lg}: layers {TOPL[lg]} x {len(lams_l)} lambdas')
        save()
    for lg in NONEN:                                  # edge rule per language
        while True:
            cands = [k for k in SC if lg in SC[k]]
            c = pick(cands, lg)
            mx = max(k[1] for k in cands)
            nxt = [x for x in EXT if x > mx + 1e-9]
            if c['lam'] < mx - 1e-9:
                break
            if not nxt:
                log(f'WARNING per-language {lg}: choice sits at the largest lambda tried ({mx}), none larger allowed')
                break
            for li in sorted(set(TOPL[lg]) | {c['layer']}):
                run_cfg_lang(li, nxt[0], lg)
            EXTL[lg].append(nxt[0])
            log(f'per-language edge rule, {lg}: best lambda {mx} -> tried {nxt[0]}')
            save()
    choice['orbit_perlang_full'] = {lg: pick([k for k in SC if lg in SC[k]], lg) for lg in NONEN}
    res['top_layers_perlang'] = TOPL
    res['lams_extended_perlang'] = EXTL
    res['choice'] = choice
    log(f'choice orbit_perlang_full: {json.dumps(choice["orbit_perlang_full"])}')
    save()

# ---------------- refit on the whole fit half, score the held-out half once ----------------
need = {}                                             # lg -> layers whose full-fit vector is needed
for lg in NONEN:
    need[lg] = sorted({choice['orbit']['layer'], choice['orbit_grid']['layer'], choice['orbit_perlang'][lg]['layer'],
                       choice['orbit_noar']['layer']}
                      | ({choice['orbit_perlang_full'][lg]['layer']} if args.perlang_full else set())
                      | ({choice['orbit_grid_noar']['layer']} if args.grid_noar else set()))
cap_en = capture_means('en', tr, sorted({li for v in need.values() for li in v}))
VF, flipsF = {}, {}
for lg in NONEN:
    c = capture_means(lg, tr, need[lg])
    for li in need[lg]:
        VF[(lg, li)], flipsF[f'{lg}_{li}'] = orbit_vec(c[li], cap_en[li], args.k_ref)
res['sign_flips_full'] = flipsF
OUT = dict(te=te, y=y, **{f'base_te_{l}': base_te[l] for l in LANGS})
res['heldout'] = {}
for name in ('orbit', 'orbit_noar', 'orbit_grid', 'orbit_perlang') + (('orbit_perlang_full',) if args.perlang_full else ()) + (('orbit_grid_noar',) if args.grid_noar else ()):
    per = {}
    for lg in NONEN:
        ch = choice[name][lg] if name in ('orbit_perlang', 'orbit_perlang_full') else choice[name]
        set_shift(ch['layer'], ch['lam'] * VF[(lg, ch['layer'])])
        m = margins(lg, te)
        clear_shift()
        OUT[f'{name}_te_{lg}'] = m
        per[lg] = dict(layer=ch['layer'], lam=ch['lam'], auroc_before=auroc(base_te[lg], y[te]), auroc=auroc(m, y[te]))
    ne = float(np.mean([per[l]['auroc'] for l in NONEN]))
    gap_b, gap_a = b_en - b_ne, b_en - ne
    ne6 = float(np.mean([per[l]['auroc'] for l in NOAR])); b6 = float(np.mean([per[l]['auroc_before'] for l in NOAR]))
    res.setdefault('heldout_six', {})[name] = dict(nonen=ne6, nonen_before=b6, gain=ne6 - b6, gap_before=b_en - b6,
                                                       gap_after=b_en - ne6)
    res['heldout'][name] = dict(per_lang=per, nonen=ne, gain=ne - b_ne, gap_before=gap_b, gap_after=gap_a,
                                closed=(gap_b - gap_a) / gap_b if gap_b > 0 else float('nan'))
    log(f'HELD-OUT {name}: non-EN {b_ne:.3f} -> {ne:.3f} ({ne - b_ne:+.3f}) | gap {gap_b:+.3f} -> {gap_a:+.3f} '
        f'| closed {res["heldout"][name]["closed"]:.0%}')
    save()
if args.save_scores:
    np.savez_compressed(f'results/orbit_scores_{args.tag}.npz', **OUT)
res['done'] = True
save()
log('DONE')

#!/usr/bin/env python3
"""ORBIT and pivot-NLLB baselines on KLAR and mParaRel (LSI's two benchmarks).

Same data, split and scorer as the RoSh runs on these benchmarks (src/run_rosh_external.py):
LSI's loader and multiple-choice prompts, the seed-0 half split (fit half / held-out half), LSI's
get_mc_accuracy (logits of the letters A-D at the last position, prompts left-padded to
max_length) and agreement with English. The held-out half is scored once.

--method orbit   ORBIT as in src/run_orbit.py (our BMLAMA reimplementation), adapted to these
    prompts. Content tokens = the question and the four options (everything up to the end of the
    options line); the answer cue after it ("The answer is:") is never shifted, as ORBIT leaves
    instruction and answer tokens alone. Per fit item, v_i = mean_en - mean_target over the content
    tokens at the output of layer l; sign-aligned to the mean of the first k = 16; v = mean s_i v_i.
    Inference: h[t] += lambda * v for the content tokens at layer l only.
    One layer and one lambda per model, chosen on the fit half only: fold-A vectors, fold-B mean
    non-English multiple-choice accuracy; same layer set, lambda grid, two-stage search and edge
    rule as on BMLAMA. Variants from the same search: orbit (selection mean over all non-English
    languages), orbit_noar (selection mean without Arabic), orbit_grid (lambda <= 0.5, ORBIT's own
    grid), orbit_perlang (layer and lambda per language).
--method nllb    every non-English held-out prompt translated into English with
    NLLB-200-distilled-600M, decoding as on BMLAMA (beam 4, repetition penalty 1.15, no repeated
    trigram): the question and its four options as ONE block ("q A) o1 B) o2 C) o3 D) o4"), split
    back at the markers; where that fails, the question and each option separately. Then rebuilt
    in the English prompt's own format (its separator and answer cue), correct letter unchanged.
    A final period that NLLB adds to an option whose source has none is dropped.
    Note: about half of KLAR's Arabic prompts carry the answer cue inside the question line, before
    the options; that cue is translated with the question (ORBIT shifts it with the content). The untouched model is scored
    on the rebuilt prompts with LSI's scorer. Translations are model-independent and cached per
    dataset (results/ext_nllb_translations_<data>.json).

Run from the project root. Writes results/ext_<method>_<data>_<tag>.json
(--limit N: smoke test on N held-out and 2N fit items, output with a _smoke suffix, cache untouched).
"""
import os, sys, re, json, time, argparse, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np
warnings.filterwarnings('ignore')

ap = argparse.ArgumentParser()
ap.add_argument('--method', required=True, choices=['orbit', 'nllb'])
ap.add_argument('--model', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--data_name', default='klar', choices=['klar', 'mpararel'])
ap.add_argument('--lsi_dir', default='baselines/LSI')
ap.add_argument('--langs', nargs='+', default=['en', 'ar', 'nl', 'ru', 'zh'])
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--max_length', type=int, default=128)
ap.add_argument('--dtype', default='float16', choices=['float16', 'bfloat16'])
# ORBIT search (defaults as in scripts/acl_orbit.py)
ap.add_argument('--step', type=int, default=2)
ap.add_argument('--lo', type=float, default=0.15)
ap.add_argument('--hi', type=float, default=0.97)
ap.add_argument('--lams', default='0.05,0.1,0.2,0.3,0.4,0.5,1,2,5,10,20,50')
ap.add_argument('--coarse', default='0.1,1,10')
ap.add_argument('--top_layers', type=int, default=3)
ap.add_argument('--k_ref', type=int, default=16)
ap.add_argument('--ext_lams', default='100,200,500')
ap.add_argument('--rank_n', type=int, default=0, help='fold-B items used in the search (0 = all)')
# NLLB
ap.add_argument('--mt_bs', type=int, default=64)
ap.add_argument('--selftest', action='store_true', help='ORBIT: check spans, scorer and hook, then exit')
ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()
args.batch_size = args.bs          # LSI's metric class reads these two names off the namespace

ROOT = os.getcwd()
RES = os.path.join(ROOT, 'results')
os.makedirs(RES, exist_ok=True)
sys.path.insert(0, os.path.abspath(args.lsi_dir))
os.chdir(args.lsi_dir)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from data_loader import load_dataset
from experiments.inconsistency_metrics import InconsistencyMatric, compute_agreement_matrix

T0 = time.time()
SUF = '_smoke' if args.limit else ''
OUTF = f'{RES}/ext_{args.method}_{args.data_name}_{args.tag}{SUF}.json'


def log(*a):
    print(f'[{args.method} {args.data_name} {args.tag}] [{(time.time() - T0) / 60:6.1f} min]', *a, flush=True)


# ---------------- data: identical to src/run_rosh_external.py (multiple-choice prompts, all relations pooled) ----------------
LANGS = args.langs
NONEN = [l for l in LANGS if l != 'en']
NOAR = [l for l in NONEN if l != 'ar']
_d = load_dataset('./data', args.data_name, languages=LANGS, relations=None, mode='multiple_choice',
                  embed_target='prompt', seed=42)
MC = {l: {'texts': [], 'correct': []} for l in LANGS}
for rel in _d['relations']:
    rd = _d['data'][rel]
    for l in LANGS:
        MC[l]['texts'] += rd[l]['texts']
        MC[l]['correct'] += rd[l]['correct']
N = len(MC['en']['texts'])
assert all(len(MC[l]['texts']) == N for l in LANGS)

rng = np.random.RandomState(0)                       # the RoSh split (src/run_rosh_external.py)
perm = rng.permutation(N)
tr, te = perm[:N // 2], perm[N // 2:]
if args.limit:
    tr, te = tr[:2 * args.limit], te[:args.limit]
log(f'{N} items x {len(LANGS)} languages | fit {len(tr)} | held-out {len(te)}')

OPT = re.compile(r'A\) (.*?)  B\) (.*?)  C\) (.*?)  D\) (.*?)(?=\n|$)')


def parse(text):
    m = list(OPT.finditer(text))
    if len(m) != 1:
        raise ValueError(f'options line found {len(m)} times in {text[:120]!r}')
    return m[0]


def mean(x):
    x = list(x)
    return float(sum(x) / len(x))


def summarize(acc, preds):
    """acc, preds: {lang: ...} on the held-out half (English always included)."""
    ag = compute_agreement_matrix({l: preds[l] for l in LANGS})
    out = dict(acc=acc, acc_nonen=mean(acc[l] for l in NONEN),
               agreement_en=mean(ag['en'][l] for l in NONEN), agreement_matrix=ag, preds=preds)
    if NOAR != NONEN and NOAR:
        out['acc_nonen_noar'] = mean(acc[l] for l in NOAR)
        out['agreement_en_noar'] = mean(ag['en'][l] for l in NOAR)
    return out


def save(res):
    json.dump(res, open(OUTF + '.tmp', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    os.replace(OUTF + '.tmp', OUTF)


tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)     # as in src/run_rosh_external.py
tok.padding_side = 'left'
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
DT = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[args.dtype]


def load_model():
    m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DT, device_map='cuda',
                                             trust_remote_code=True).eval()
    return m


# =====================================================================================================
if args.method == 'nllb':
    CODES = {'ar': 'arb_Arab', 'nl': 'nld_Latn', 'ru': 'rus_Cyrl', 'zh': 'zho_Hans'}
    MT = 'facebook/nllb-200-distilled-600M'
    cache_f = f'{RES}/ext_nllb_translations_{args.data_name}{SUF}.json'
    cache = json.load(open(cache_f, encoding='utf-8')) if os.path.exists(cache_f) else {}
    need = {lg: [int(i) for i in te if str(int(i)) not in cache.get(lg, {})] for lg in NONEN}
    if any(need.values()):
        from transformers import AutoModelForSeq2SeqLM
        mtok = AutoTokenizer.from_pretrained(MT)
        mt = AutoModelForSeq2SeqLM.from_pretrained(MT, torch_dtype=torch.float16).cuda().eval()
        EN_ID = mtok.convert_tokens_to_ids('eng_Latn')

        @torch.no_grad()
        def to_en(texts, code):
            mtok.src_lang = code
            out = []
            for k in range(0, len(texts), args.mt_bs):
                e = mtok(texts[k:k + args.mt_bs], return_tensors='pt', padding=True, truncation=True,
                         max_length=512).to('cuda')
                g = mt.generate(**e, forced_bos_token_id=EN_ID, max_length=256, num_beams=4,
                                repetition_penalty=1.15, no_repeat_ngram_size=3)
                out += mtok.batch_decode(g, skip_special_tokens=True)
            return out

        # Whole-block translation: "question A) o1 B) o2 C) o3 D) o4" as one segment, so option names are
        # translated in context (NLLB hallucinates on one-word inputs: a smoke test turned a Dutch option name into a
        # sentence about the European Commission). The output is split back at the A)-D) markers, tolerating the
        # forms NLLB rewrites them into ("(a)", "A.", "(A)"). Items whose output cannot be split (markers lost or
        # output cut short) fall back to translating the question and each option separately.
        PARSE = re.compile(r'^(.*?)(?:^|\s+)\(?[Aa][\).]\s*(.*?)\s+\(?[Bb][\).]\s*(.*?)\s+\(?[Cc][\).]\s*(.*?)'
                           r'\s+\(?[Dd][\).]\s*(.*?)\s*$', re.S)   # a marker must start a word ("Bulgaria." is no "a.")

        def nodot(t, src):
            # NLLB tends to end short segments with " ."; drop a final period the source does not have
            t = t.strip()
            return t[:-1].rstrip() if t.endswith('.') and not src.rstrip().endswith(('.', '。')) else t

        for lg in NONEN:
            if not need[lg]:
                continue
            parts = {}
            for i in need[lg]:
                t = MC[lg]['texts'][i]
                m = parse(t)
                parts[i] = [' '.join(t[:m.start()].split())] + [m.group(k).strip() for k in (1, 2, 3, 4)]
            blocks = {i: f'{p[0]} A) {p[1]} B) {p[2]} C) {p[3]} D) {p[4]}' for i, p in parts.items()}
            ub = sorted(set(blocks.values()))
            bmap = dict(zip(ub, to_en(ub, CODES[lg])))
            got, fail = {}, []
            for i, p in parts.items():
                mm = PARSE.match(bmap[blocks[i]])
                if mm and all(x.strip() for x in mm.groups()):
                    got[i] = ('block', mm.group(1).strip(), [nodot(mm.group(k + 2), p[k + 1]) for k in range(4)])
                else:
                    fail.append(i)
            if fail:
                segs = sorted({s for i in fail for s in parts[i]})
                smap = {s: nodot(t, s) for s, t in zip(segs, to_en(segs, CODES[lg]))}
                for i in fail:
                    got[i] = ('segments', smap[parts[i][0]], [smap[s] for s in parts[i][1:]])
            c = cache.setdefault(lg, {})
            for i, (how, q, o) in got.items():
                en_t = MC['en']['texts'][i]
                me = parse(en_t)
                pre = en_t[:me.start()]
                sep = pre[len(pre.rstrip()):]                 # the English prompt's separator before "A)"
                suffix = en_t[me.end():]                      # ... and its answer cue
                c[str(i)] = dict(text=f'{q}{sep}A) {o[0]}  B) {o[1]}  C) {o[2]}  D) {o[3]}{suffix}',
                                 q=q, opts=o, how=how, block_out=bmap[blocks[i]])
            log(f'{lg}: {len(need[lg])} prompts, {len(ub)} blocks translated, {len(fail)} fell back to segments | e.g. '
                f'{c[str(need[lg][0])]["text"][:160]!r}')
            json.dump(cache, open(cache_f + '.tmp', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            os.replace(cache_f + '.tmp', cache_f)
        del mt
        torch.cuda.empty_cache()
    else:
        log(f'translations reused from {cache_f}')

    # sanity: how often a translated option equals the English option exactly (case-insensitive)
    def _opts_en(i):
        m = parse(MC['en']['texts'][i])
        return [m.group(k).strip().lower() for k in (1, 2, 3, 4)]
    quality = {lg: dict(block_share=mean(cache[lg][str(int(i))].get('how') == 'block' for i in te),
                        option_exact_match=mean(
        mean(a.strip().lower() == b for a, b in zip(cache[lg][str(int(i))]['opts'], _opts_en(int(i)))) for i in te),
        question_exact_match=mean(cache[lg][str(int(i))]['q'].strip().lower()
                                  == MC['en']['texts'][int(i)][:parse(MC['en']['texts'][int(i)]).start()].strip().lower()
                                  for i in te)) for lg in NONEN}
    log('translation check: ' + json.dumps({lg: {k: round(v, 3) for k, v in q.items()} for lg, q in quality.items()}))

    model = load_model()
    DEV = model.device
    metr = InconsistencyMatric(tok, DEV, args)
    tei = [int(i) for i in te]

    def lsi(lang, texts):
        return metr.get_mc_accuracy(texts, model, [MC[lang]['correct'][i] for i in tei])

    acc_b, pr_b, acc_a, pr_a = {}, {}, {}, {}
    for lg in LANGS:
        acc_b[lg], pr_b[lg] = lsi(lg, [MC[lg]['texts'][i] for i in tei])
    for lg in LANGS:
        if lg == 'en':
            acc_a[lg], pr_a[lg] = acc_b[lg], pr_b[lg]
        else:
            acc_a[lg], pr_a[lg] = lsi(lg, [cache[lg][str(i)]['text'] for i in tei])
        log(f'{lg}: acc {acc_b[lg]:.4f} -> {acc_a[lg]:.4f}')
    res = dict(method='nllb', mt=MT, decoding=dict(num_beams=4, repetition_penalty=1.15, no_repeat_ngram_size=3),
               model=args.model, tag=args.tag, data=args.data_name, N=N, n_test=len(te), langs=LANGS,
               test_idx=tei, translation_quality=quality, before=summarize(acc_b, pr_b), after=summarize(acc_a, pr_a),
               done=True)
    save(res)
    b, a = res['before'], res['after']
    log(f'DONE non-EN acc {100 * b["acc_nonen"]:.2f} -> {100 * a["acc_nonen"]:.2f} | agree-EN '
        f'{100 * b["agreement_en"]:.2f} -> {100 * a["agreement_en"]:.2f}'
        + (f' | without Arabic: acc {100 * b["acc_nonen_noar"]:.2f} -> {100 * a["acc_nonen_noar"]:.2f}, agree-EN '
           f'{100 * b["agreement_en_noar"]:.2f} -> {100 * a["agreement_en_noar"]:.2f}' if 'acc_nonen_noar' in b else ''))
    sys.exit(0)

# =====================================================================================================
# ORBIT
LAMS = sorted(float(x) for x in args.lams.split(','))
COARSE = sorted(float(x) for x in args.coarse.split(','))
assert set(COARSE) <= set(LAMS)
ORBIT_GRID_MAX = 0.5
assert getattr(tok, 'is_fast', False), 'content spans need a fast tokenizer (offset mapping)'


def content_span(text):
    """(n - first, n - last, n) of the content tokens counted from the END of the encoded prompt (left padding),
    with the same truncation as LSI's scorer. Content = question + options, i.e. characters before the end of the
    options line. Raises if the content tokens are not contiguous."""
    ce = parse(text).end()
    e = tok(text, truncation=True, max_length=args.max_length, return_offsets_mapping=True)
    ids, offs = e['input_ids'], e['offset_mapping']
    toks = [k for k, (a, b) in enumerate(offs) if b > a and a < ce]
    if not toks:
        raise ValueError(f'no content token in {text[:80]!r}')
    f, l = toks[0], toks[-1]
    if toks != list(range(f, l + 1)):
        raise ValueError(f'content tokens not contiguous in {text[:80]!r}')
    n = len(ids)
    if not (offs[l][1] >= ce - 1 or n == args.max_length):
        raise ValueError(f'content span stops before the end of the options in {text[:80]!r}')
    return n - f, n - l, n


ALL_IDX = sorted({int(i) for i in tr} | {int(i) for i in te})
SPAN, ntrunc = {}, 0
for lg in LANGS:
    for i in ALL_IDX:
        SPAN[(lg, i)] = content_span(MC[lg]['texts'][i])
        ntrunc += len(tok(MC[lg]['texts'][i])['input_ids']) > args.max_length
log(f'content spans for {len(SPAN)} prompts; {ntrunc} prompts longer than max_length {args.max_length} '
    f'(truncated exactly as in LSI\'s scorer)')

model = load_model()
L, DEV, H = model.config.num_hidden_layers, model.device, model.config.hidden_size
metr = InconsistencyMatric(tok, DEV, args)
LETTER_IDS = {}
for _l in 'ABCD':                                     # exactly as in LSI's get_mc_accuracy
    LETTER_IDS[_l] = tok.encode(f' {_l}', add_special_tokens=False)[-1]

_CM = [None]                                          # content-token mask of the batch being run (B x T)


def enc(lang, idx):
    texts = [MC[lang]['texts'][i] for i in idx]
    e = tok(texts, return_tensors='pt', truncation=True, padding='max_length',
            max_length=args.max_length).to(DEV)          # the same call as LSI's scorer
    T = e['input_ids'].shape[1]
    cm = torch.zeros((len(idx), T), dtype=torch.bool, device=DEV)
    lens = e['attention_mask'].sum(1).tolist()
    for r, i in enumerate(idx):
        a, b, n = SPAN[(lang, i)]
        assert lens[r] == n, f'batch length {lens[r]} != {n} ({lang} {i}): mask would be misplaced'
        cm[r, T - a:T - b + 1] = True
    _CM[0] = cm
    return e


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
def mc(lang, idx, return_scores=False):
    """LSI's get_mc_accuracy, re-implemented so the hook knows the content tokens of each batch."""
    idx = [int(i) for i in idx]
    preds, scores = [], []
    for k in range(0, len(idx), args.bs):
        logits = model(**enc(lang, idx[k:k + args.bs])).logits[:, -1, :]
        for b in range(logits.size(0)):
            s = {l: logits[b, lid].item() for l, lid in LETTER_IDS.items()}
            preds.append(max(s, key=s.get))
            scores.append([s[l] for l in 'ABCD'])
    acc = sum(p == MC[lang]['correct'][i] for p, i in zip(preds, idx)) / len(idx)
    return (acc, preds, np.array(scores)) if return_scores else (acc, preds)


@torch.no_grad()
def capture_means(lang, idx, layers):
    """Mean hidden state over the content tokens at the OUTPUT of each layer (hidden_states[li + 1], where the hook
    on model.model.layers[li] acts). No shift active."""
    assert not _hooks
    idx = [int(i) for i in idx]
    keep = {li: [] for li in layers}
    for k in range(0, len(idx), args.bs):
        o = model(**enc(lang, idx[k:k + args.bs]), output_hidden_states=True)
        cmb = _CM[0].unsqueeze(-1)
        cm = cmb.float()
        for li in layers:
            hs = o.hidden_states[li + 1].float().masked_fill(~cmb, 0.0)   # pad states never enter, even if inf/nan
            keep[li].append((hs.sum(1) / cm.sum(1)).cpu().numpy())
    return {li: np.concatenate(v, 0) for li, v in keep.items()}


def orbit_vec(A_tgt, A_en, k):
    V = A_en.astype(np.float64) - A_tgt.astype(np.float64)
    assert np.isfinite(V).all(), 'non-finite content activations'
    ref = V[:k].mean(0)
    s = np.sign(V @ ref)
    s[s == 0] = 1
    return (s[:, None] * V).mean(0), float((s < 0).mean())


half = len(tr) // 2
A_IDX, B_IDX = tr[:half], tr[half:]
if args.rank_n and args.rank_n < len(B_IDX):
    B_IDX = B_IDX[:args.rank_n]
ORB = sorted({min(L - 2, max(1, int(round(f * L / 36)))) for f in (1, 2, 4, 8, 16, 32)})
CAND = list(range(max(1, int(args.lo * L)), min(L - 2, int(args.hi * L)) + 1, args.step))
LAYERS = sorted(set(CAND) | set(ORB))
log(f'{args.model} | {L} layers | fold A {len(A_IDX)}, fold B {len(B_IDX)}, held-out {len(te)} | layers {LAYERS} | '
    f'lambdas {LAMS} (coarse {COARSE})')

if args.selftest:
    sm = [int(i) for i in te[:64]]
    for lg in LANGS:
        i = sm[0]
        t = MC[lg]['texts'][i]
        ids = tok(t, truncation=True, max_length=args.max_length)['input_ids']
        a, b, n = SPAN[(lg, i)]
        print(f'  {lg}: content {tok.decode(ids[n - a:n - b + 1])!r} | not shifted: {tok.decode(ids[n - b + 1:])!r}',
              flush=True)
        e = enc(lg, sm[:args.bs])
        T = e['input_ids'].shape[1]
        for r, j in enumerate(sm[:args.bs]):
            nj = SPAN[(lg, j)][2]
            assert e['input_ids'][r, T - nj:].tolist() == tok(MC[lg]['texts'][j], truncation=True,
                                                             max_length=args.max_length)['input_ids'], (lg, j)
        a1, p1 = mc(lg, sm)
        a2, p2 = metr.get_mc_accuracy([MC[lg]['texts'][j] for j in sm], model, [MC[lg]['correct'][j] for j in sm])
        assert p1 == p2, f'{lg}: re-implemented scorer differs from LSI get_mc_accuracy'
        print(f'  {lg}: scorer == LSI get_mc_accuracy on {len(sm)} items (acc {a1:.3f})', flush=True)
    li = LAYERS[len(LAYERS) // 2]
    lg = NONEN[0]
    _, _, s0 = mc(lg, sm, True)
    set_shift(li, np.zeros(H)); _, _, s1 = mc(lg, sm, True); clear_shift()
    assert np.abs(s1 - s0).max() == 0, 'zero shift changed the scores'
    ca = capture_means(lg, tr, [li])[li]; ce_ = capture_means('en', tr, [li])[li]
    v, neg = orbit_vec(ca, ce_, args.k_ref)
    print(f'  {lg} layer {li}: |v| {np.linalg.norm(v):.2f}, mean |content activation| '
          f'{np.linalg.norm(ca, axis=1).mean():.2f}, sign flips {neg:.1%}', flush=True)
    set_shift(li, 5 * v); _, _, s2 = mc(lg, sm, True); clear_shift()
    assert np.abs(s2 - s0).mean() > 0, 'a large shift did not move the scores'
    _orig = enc

    def enc_empty(lang, idx):
        e = _orig(lang, idx); _CM[0] = torch.zeros_like(_CM[0]); return e
    enc = enc_empty
    set_shift(li, 5 * v); _, _, s3 = mc(lg, sm, True); clear_shift()
    enc = _orig
    assert np.abs(s3 - s0).max() == 0, 'the shift leaked outside the content tokens'
    print(f'  zero shift: no change; 5*v: mean |score change| {np.abs(s2 - s0).mean():.3f}; empty mask: no change',
          flush=True)
    print('  SELFTEST PASSED', flush=True)
    sys.exit(0)

# ---------------- baseline (held-out), checked against LSI's own scorer ----------------
acc_b, pr_b = {}, {}
for lg in LANGS:
    acc_b[lg], pr_b[lg] = mc(lg, te)
    a2, p2 = metr.get_mc_accuracy([MC[lg]['texts'][int(i)] for i in te], model, [MC[lg]['correct'][int(i)] for i in te])
    assert p2 == pr_b[lg], f'{lg}: baseline predictions differ from LSI get_mc_accuracy'
log('held-out baseline (identical to LSI get_mc_accuracy): ' + ' '.join(f'{l} {acc_b[l]:.4f}' for l in LANGS))
res = dict(method='orbit', model=args.model, tag=args.tag, data=args.data_name, L=L, N=N, n_test=len(te), langs=LANGS,
           layers=LAYERS, rosh_grid=CAND, orbit_depths=ORB, lams=LAMS, coarse=COARSE, top_layers=args.top_layers,
           k_ref=args.k_ref, n_A=int(len(A_IDX)), n_B=int(len(B_IDX)), test_idx=[int(i) for i in te],
           before=summarize(acc_b, pr_b), search={})
save(res)

capA = {lg: capture_means(lg, A_IDX, LAYERS) for lg in LANGS}
VA, flipsA = {}, {}
for lg in NONEN:
    for li in LAYERS:
        VA[(lg, li)], flipsA[f'{lg}_{li}'] = orbit_vec(capA[lg][li], capA['en'][li], args.k_ref)
del capA
res['sign_flips_foldA'] = flipsA
log('fold-A vectors ready')

SC = {}


def run_cfg(li, lam):
    if (li, lam) in SC:
        return
    out = {}
    for lg in NONEN:
        set_shift(li, lam * VA[(lg, li)])
        out[lg] = mc(lg, B_IDX)[0]
        clear_shift()
    SC[(li, lam)] = out
    res['search'][f'{li}_{lam}'] = out


def score(k, langs):
    return mean(SC[k][l] for l in langs)


for li in LAYERS:
    for lam in COARSE:
        run_cfg(li, lam)
    log(f'stage a, layer {li}: ' + ' '.join(f'lam {lam}: {score((li, lam), NONEN):.4f}' for lam in COARSE))
    save(res)
best_layer = sorted(LAYERS, key=lambda li: -max(score((li, lam), NONEN) for lam in COARSE))
TOP = best_layer[:args.top_layers]
if NOAR != NONEN and NOAR:                            # also the best layers for the selection without Arabic
    for li in sorted(LAYERS, key=lambda li: -max(score((li, lam), NOAR) for lam in COARSE))[:args.top_layers]:
        if li not in TOP:
            TOP.append(li)
for li in TOP:
    for lam in LAMS:
        run_cfg(li, lam)
    log(f'stage b, layer {li}: ' + ' '.join(f'{lam}: {score((li, lam), NONEN):.4f}' for lam in LAMS))
    save(res)
res['top_layers_stage_a'] = TOP


def pick(cands, langs):
    k = max(cands, key=lambda k: score(k, langs))
    return dict(layer=int(k[0]), lam=float(k[1]), foldB=score(k, langs))


def choices():
    ALL = list(SC)
    c = dict(orbit=pick(ALL, NONEN), orbit_grid=pick([k for k in ALL if k[1] <= ORBIT_GRID_MAX + 1e-9], NONEN),
             orbit_perlang={lg: pick(ALL, [lg]) for lg in NONEN})
    if NOAR != NONEN and NOAR:
        c['orbit_noar'] = pick(ALL, NOAR)
    return c


EXT = sorted(float(x) for x in args.ext_lams.split(',')) if args.ext_lams else []
res['lams_extended'] = []
while True:                                           # edge rule: no chosen lambda may be the largest tried
    mx = max(k[1] for k in SC)
    c = choices()
    flat = [c['orbit']] + list(c['orbit_perlang'].values()) + ([c['orbit_noar']] if 'orbit_noar' in c else [])
    edge = [x for x in flat if x['lam'] >= mx - 1e-9]
    nxt = [x for x in EXT if x > mx + 1e-9]
    if not edge or not nxt:
        break
    lays = sorted(set(TOP) | {x['layer'] for x in edge})
    for li in lays:
        run_cfg(li, nxt[0])
    res['lams_extended'].append(nxt[0])
    log(f'edge rule: tried lambda {nxt[0]} at layers {lays}')
    save(res)

choice = choices()
res['choice'] = choice
log(f'choice: {json.dumps(choice)}')

# ---------------- refit on the whole fit half, score the held-out half once ----------------
VARIANTS = [v for v in ('orbit', 'orbit_noar', 'orbit_grid', 'orbit_perlang') if v in choice]


def ch_for(name, lg):
    return choice[name][lg] if name == 'orbit_perlang' else choice[name]


need = {lg: sorted({ch_for(v, lg)['layer'] for v in VARIANTS}) for lg in NONEN}
cap_en = capture_means('en', tr, sorted({li for v in need.values() for li in v}))
VF, flipsF = {}, {}
for lg in NONEN:
    c = capture_means(lg, tr, need[lg])
    for li in need[lg]:
        VF[(lg, li)], flipsF[f'{lg}_{li}'] = orbit_vec(c[li], cap_en[li], args.k_ref)
res['sign_flips_full'] = flipsF
res['heldout'] = {}
for name in VARIANTS:
    acc_a, pr_a, used = dict(acc_b), dict(pr_b), {}
    for lg in NONEN:
        ch = ch_for(name, lg)
        set_shift(ch['layer'], ch['lam'] * VF[(lg, ch['layer'])])
        acc_a[lg], pr_a[lg] = mc(lg, te)
        clear_shift()
        used[lg] = dict(layer=ch['layer'], lam=ch['lam'])
    res['heldout'][name] = dict(used=used, **summarize(acc_a, pr_a))
    h = res['heldout'][name]
    log(f'HELD-OUT {name}: non-EN acc {100 * res["before"]["acc_nonen"]:.2f} -> {100 * h["acc_nonen"]:.2f} | agree-EN '
        f'{100 * res["before"]["agreement_en"]:.2f} -> {100 * h["agreement_en"]:.2f}'
        + (f' | without Arabic: acc {100 * res["before"]["acc_nonen_noar"]:.2f} -> {100 * h["acc_nonen_noar"]:.2f}'
           if 'acc_nonen_noar' in h else ''))
    save(res)
res['done'] = True
save(res)
log('DONE')

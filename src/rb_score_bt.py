#!/usr/bin/env python3
"""[rb_score_bt.py: --bt chooses the back-translation file the tt mode uses, --rs_tag the reference scores;
 in this repository it reads src/run_lookup_rs.py and loads the fact-checked set only for the fc modes. Used for the ORBIT-style Pivot NLLB baseline: NLLB-200 distilled 600M, data/bm8_backtr600.json.]

Baseline (uncorrected) scores for the translation and answer-word checks, held-out half of the
paper's split (seed 0). No correction is applied; the corrected numbers come from the paper's run.

Modes, BMLAMA claims (results/rb_scores_<tag>.json):
  orig     the paper's prompt and TRUE/FALSE score (sanity check against results/scores_rs0_<tag>.npz)
  tt       translate-test: the English prompt on the NLLB back-translation of each non-English claim
  native   the paper's instruction, but answer words in the claim's language (rb_native.py)
  eninstr  the English instruction with the claim left in its language, TRUE/FALSE
Fact-checked claims (570, held-out half of their seed-0 split):
  fc_orig  the paper's prompt;   fc_tt  translate-test
"""
import os, sys, ast, json, argparse, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '4')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rb_native import NATIVE, EN_INSTR, verbalizer_ids
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--dtype', default='float16', choices=['float16', 'bfloat16'])
ap.add_argument('--load_4bit', action='store_true')
ap.add_argument('--no_remote_code', action='store_true')
ap.add_argument('--modes', default='orig,tt,native,eninstr,fc')
ap.add_argument('--limit', type=int, default=0, help='smoke test: score only this many held-out claims')
ap.add_argument('--bt', default='data/bm8_backtr.json', help='back-translations used by the tt mode')
ap.add_argument('--rs_tag', default='', help='model tag of results/scores_rs0_<tag>.npz for the orig check (default: --tag)')
ap.add_argument('--date_string', default=None, help="pin the date that some chat templates write into the prompt (Llama-3.2-3B and Mistral-Small-24B use today's date), underscores for spaces, e.g. 23_Dec_2026; default: the day of the run")
args = ap.parse_args()
DATE_KW = {'date_string': args.date_string.replace('_', ' ')} if args.date_string else {}
MODES = args.modes.split(',')
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# the paper's instructions, read from the paper's script so they cannot drift
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_lookup_rs.py'), encoding='utf-8').read()
INSTR = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(_src))
             if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'INSTR' for t in n.targets))
assert INSTR['en'] == EN_INSTR

data = json.load(open('data/bm8_parallel.json', encoding='utf-8'))
LANGS = [k for k in INSTR if k in data[0]]
NONEN = [l for l in LANGS if l != 'en']
y = np.array([d['label'] for d in data]); N = len(data)
te = np.random.RandomState(0).permutation(N)[N // 2:]
if 'fc' in MODES:   # the fact-checked set (earlier version, not in this paper) is needed only for the fc modes
    fc = json.load(open('data/fc_clean_multi.json', encoding='utf-8'))
    FCL = [l for l in LANGS if l in fc[0]]
    yf = np.array([d['label'] for d in fc]); NF = len(fc)
    tef = np.random.RandomState(0).permutation(NF)[NF // 2:]
else:
    fc, FCL, yf, tef = None, [], None, np.array([], dtype=int)
if args.limit:
    te, tef = te[:args.limit], tef[:args.limit]
bt = json.load(open(args.bt, encoding='utf-8')) if 'tt' in MODES else None
fbt = json.load(open('data/fc_backtr.json', encoding='utf-8')) if 'fc' in MODES else None
TRC = not args.no_remote_code


def load_tokenizer(name, trc):
    """As in run_lookup_rs.py: fall back to tokenizer.json if the default tokenizer mangles text."""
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
    print(f'[{args.tag}] WARNING: {type(t).__name__} fails the round-trip; falling back', flush=True)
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
DEV = model.device


def ids_for(ws):
    out = []
    for w in ws:
        t = tok(w, add_special_tokens=False)['input_ids']
        if t:
            out.append(t[0])
    return sorted(set(out))


PT = ids_for([' TRUE', 'TRUE', ' True', 'True'])          # the paper's verdict tokens
PF = ids_for([' FALSE', 'FALSE', ' False', 'False'])
VB = {}
for lg in NONEN:
    t_, f_, d_ = verbalizer_ids(tok, NATIVE[lg][1])
    assert t_ and f_, f'{lg}: no separating first token'
    VB[lg] = (t_, f_)
    print(f'[{args.tag}] native {lg}: TRUE {[tok.decode([i]) for i in t_]} FALSE {[tok.decode([i]) for i in f_]}'
          f' dropped {[tok.decode([i]) for i in d_]}', flush=True)


def auroc(s, lab):
    o = np.argsort(s, kind='mergesort'); r = np.empty(len(s), float); r[o] = np.arange(1, len(s) + 1)
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(u)); np.add.at(sums, inv, r); r = (sums / cnt)[inv]
    npos = int(lab.sum()); nneg = len(lab) - npos
    return float((r[lab == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


@torch.no_grad()
def score(msgs, T, F):
    s, c = [], []
    for i in range(0, len(msgs), args.bs):
        m = [[{'role': 'user', 'content': x}] for x in msgs[i:i + args.bs]]
        e = tok.apply_chat_template(m, add_generation_prompt=True, padding=True, return_tensors='pt',
                                    return_dict=True, **DATE_KW)
        fl = model(**{k: v.to(DEV) for k, v in e.items()}).logits[:, -1, :].float()
        a = fl.argmax(1).cpu().numpy()
        c.append(np.where(np.isin(a, T), 1, np.where(np.isin(a, F), 0, -1)))
        s.append((fl[:, T].max(1).values - fl[:, F].max(1).values).cpu().numpy())
    return np.concatenate(s), np.concatenate(c).astype(np.int8)


R, S = {}, dict(te=te, tef=tef)


def run(mode, lg, msgs, lab, T, F):
    s, c = score(msgs, T, F)
    S[f'{mode}_{lg}'], S[f'{mode}_{lg}_arg'] = s, c
    R.setdefault(mode, {})[lg] = dict(auroc=auroc(s, lab), invalid=float((c == -1).mean()),
                                      true_rate=float((c == 1).mean()),
                                      acc=float(((c == 1) == (lab == 1))[c >= 0].sum() / len(c)))
    print(f'[{args.tag}] {mode:8s} {lg}: AUROC {R[mode][lg]["auroc"]:.3f} invalid {R[mode][lg]["invalid"]:.2f}',
          flush=True)


yt = y[te]
for lg in LANGS:                                                     # orig (also the EN reference)
    run('orig', lg, [INSTR[lg] + data[i][lg] for i in te], yt, PT, PF)
if 'tt' in MODES:
    for lg in NONEN:
        run('tt', lg, [EN_INSTR + bt[i][lg] for i in te], yt, PT, PF)
if 'native' in MODES:
    for lg in NONEN:
        run('native', lg, [NATIVE[lg][0] + data[i][lg] for i in te], yt, *VB[lg])
if 'eninstr' in MODES:
    for lg in NONEN:
        run('eninstr', lg, [EN_INSTR + data[i][lg] for i in te], yt, PT, PF)
if 'fc' in MODES:
    yft = yf[tef]
    for lg in FCL:
        run('fc_orig', lg, [INSTR[lg] + fc[i][lg] for i in tef], yft, PT, PF)
    for lg in FCL:
        if lg != 'en':
            run('fc_tt', lg, [EN_INSTR + fbt[i][lg] for i in tef], yft, PT, PF)

summary = {}
for mode, d in R.items():
    en = R['fc_orig' if mode.startswith('fc') else 'orig']['en']['auroc']
    ne = [v['auroc'] for k, v in d.items() if k != 'en']
    if ne:
        summary[mode] = dict(en=en, nonen=float(np.mean(ne)), gap=en - float(np.mean(ne)))
check = {}
ref = f'results/scores_rs0_{args.rs_tag or args.tag}.npz'
if not args.limit and os.path.exists(ref):                         # does 'orig' reproduce the paper run?
    z = np.load(ref)
    if np.array_equal(z['te'], te):
        check = {lg: R['orig'][lg]['auroc'] - auroc(z[f'base_te_{lg}'], yt) for lg in LANGS}
        print(f'[{args.tag}] orig vs paper re-run, max |diff| {max(abs(v) for v in check.values()):.4f}', flush=True)
out = dict(model=args.model, tag=args.tag, n_te=len(te), n_te_fc=len(tef), modes=MODES, results=R,
           summary=summary, orig_minus_rerun=check,
           native_tokens={lg: [[tok.decode([i]) for i in VB[lg][0]], [tok.decode([i]) for i in VB[lg][1]]]
                          for lg in VB})
sfx = '_smoke' if args.limit else ''
os.makedirs('results', exist_ok=True)
json.dump(out, open(f'results/rb_scores_{args.tag}{sfx}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
np.savez_compressed(f'results/rb_scores_{args.tag}{sfx}.npz', **S)
for mode, v in summary.items():
    print(f'[{args.tag}] {mode:8s} EN {v["en"]:.3f} non-EN {v["nonen"]:.3f} gap {v["gap"]:+.3f}', flush=True)
print(f'[{args.tag}] DONE', flush=True)

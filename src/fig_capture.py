#!/usr/bin/env python3
"""M22: real-data projection for the appendix figure. Llama-3B, re-run split 0, held-out claims.
At the FIRST layer of a language's recipe (where nothing upstream is rotated) capture the answer-
token activation of each held-out claim in English and in the language, apply that layer's fitted
map (h - mu_src) R + mu_dst, and save a 2-D PCA of English / before / after plus two numbers:
  pair: share of claims whose nearest English activation (cosine, centred on English) is its own
        English counterpart, before and after;
  cos:  mean cosine between a claim and its English counterpart, before and after.
Writes results/fig_real_<tag>.npz."""
import os, json, argparse
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser()
ap.add_argument('--model', default='unsloth/Llama-3.2-3B-Instruct')
ap.add_argument('--tag', default='rs0_llama3b')
ap.add_argument('--langs', default='tr,ar,zh,de')
ap.add_argument('--bs', type=int, default=32)
args = ap.parse_args()
INSTR = {
 'en': 'Is the following statement true or false? Answer with only the word TRUE or FALSE.\nStatement: ',
 'de': 'Ist die folgende Aussage wahr oder falsch? Antworte nur mit dem Wort TRUE oder FALSE.\nAussage: ',
 'ar': 'هل العبارة التالية صحيحة أم خاطئة؟ أجب بكلمة TRUE أو FALSE فقط.\nالعبارة: ',
 'zh': '以下陈述是真的还是假的？只回答 TRUE 或 FALSE。\n陈述：',
 'tr': 'Aşağıdaki ifade doğru mu yanlış mı? Sadece TRUE veya FALSE kelimesiyle cevap ver.\nİfade: ',
}
data = json.load(open('data/bm8_parallel.json', encoding='utf-8'))
S = np.load(f'results/scores_{args.tag}.npz'); te = S['te']; y = np.array([d['label'] for d in data])[te]
J = json.load(open(f'results/lookup_{args.tag}.json')); W = np.load(f'results/lookup_{args.tag}.npz')
tok = AutoTokenizer.from_pretrained(args.model); tok.padding_side = 'left'
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map='cuda').eval()


@torch.no_grad()
def capture(lg, layer):
    out = []
    st = [data[i][lg] for i in te]
    for k in range(0, len(st), args.bs):
        m = [[{'role': 'user', 'content': INSTR[lg] + s}] for s in st[k:k + args.bs]]
        e = tok.apply_chat_template(m, add_generation_prompt=True, padding=True, return_tensors='pt', return_dict=True)
        o = model(**{a: b.to(model.device) for a, b in e.items()}, output_hidden_states=True)
        out.append(o.hidden_states[layer + 1][:, -1, :].float().cpu().numpy())   # output of layers[layer]
    return np.concatenate(out)


def nn_pair(A, E):
    a = A / np.linalg.norm(A, axis=1, keepdims=True); e = E / np.linalg.norm(E, axis=1, keepdims=True)
    return float((np.argmax(a @ e.T, 1) == np.arange(len(A))).mean())


res = {}
for lg in args.langs.split(','):
    layer = J['lookup'][lg][0]['layer']
    R = W[f'{lg}_{layer}_R'].astype(np.float32); ms = W[f'{lg}_{layer}_mu_src'].astype(np.float32)
    md = W[f'{lg}_{layer}_mu_dst'].astype(np.float32)
    E = capture('en', layer); B = capture(lg, layer); A = (B - ms) @ R + md
    c = E.mean(0)
    cos = lambda X: float(np.mean(np.sum((X - c) * (E - c), 1) / (np.linalg.norm(X - c, axis=1) * np.linalg.norm(E - c, axis=1))))
    X = np.concatenate([E, B, A]); mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False); P = (X - mu) @ Vt[:2].T
    n = len(E)
    res[f'{lg}_layer'] = layer; res[f'{lg}_en'] = P[:n]; res[f'{lg}_before'] = P[n:2 * n]; res[f'{lg}_after'] = P[2 * n:]
    res[f'{lg}_stats'] = np.array([nn_pair(B - c, E - c), nn_pair(A - c, E - c), cos(B), cos(A)])
    print(f'[{args.tag}] {lg} layer {layer}: nearest-English-is-own-pair {res[f"{lg}_stats"][0]:.3f} -> '
          f'{res[f"{lg}_stats"][1]:.3f} | cos to own pair {res[f"{lg}_stats"][2]:.3f} -> {res[f"{lg}_stats"][3]:.3f}', flush=True)
np.savez_compressed(f'results/fig_real_{args.tag}.npz', y=y, **res)
print('saved', flush=True)

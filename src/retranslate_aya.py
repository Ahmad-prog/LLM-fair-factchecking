#!/usr/bin/env python3
"""Retranslate the 570 fact-check claims with Aya-Expanse-8B (not one of the 8 evaluated models) and
measure translation fidelity for both the NLLB and the Aya versions by round trip: each translation is
translated back into English by Aya and compared with the original English claim (chrF, sacrebleu-style
character n-gram F-score, computed here without dependencies). The fidelity numbers do not depend on
RoSh or on any model under study.

Writes data/fc_aya_multi.json (same ids, labels and English text; de/ar/zh/ru from Aya) and
results/fc_translation_fidelity.json."""
import json, re, collections, argparse, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
ap = argparse.ArgumentParser()
ap.add_argument('--bs', type=int, default=32)
args = ap.parse_args()
NAME = {'de': 'German', 'ar': 'Arabic', 'zh': 'Simplified Chinese', 'ru': 'Russian', 'en': 'English'}
data = json.load(open('data/fc_clean_multi.json', encoding='utf-8'))
M = 'CohereLabs/aya-expanse-8b'
tok = AutoTokenizer.from_pretrained(M); tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map='cuda').eval()


@torch.no_grad()
def translate(texts, src, tgt):
    out = []
    for i in range(0, len(texts), args.bs):
        msgs = [[{'role': 'user', 'content':
                  f'Translate the following {NAME[src]} text into {NAME[tgt]}. Output only the translation, '
                  f'nothing else.\n\n{t}'}] for t in texts[i:i + args.bs]]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, padding=True, return_tensors='pt',
                                      return_dict=True).to('cuda')
        g = model.generate(**enc, max_new_tokens=200, do_sample=False)
        out += [s.strip() for s in tok.batch_decode(g[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)]
        print(f'{src}->{tgt} {min(i + args.bs, len(texts))}/{len(texts)}', flush=True)
    return out


def chrf(hyp, ref, n=6, beta=2):
    def grams(s, k):
        s = re.sub(r'\s+', ' ', s.strip().lower())
        return collections.Counter(s[j:j + k] for j in range(len(s) - k + 1))
    P, R = [], []
    for k in range(1, n + 1):
        h, r = grams(hyp, k), grams(ref, k)
        m = sum((h & r).values())
        if sum(h.values()):
            P.append(m / sum(h.values()))
        if sum(r.values()):
            R.append(m / sum(r.values()))
    p = sum(P) / len(P) if P else 0; r = sum(R) / len(R) if R else 0
    return 0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r) * 100


EN = [d['en'] for d in data]
aya = {lg: translate(EN, 'en', lg) for lg in ['de', 'ar', 'zh', 'ru']}
fid = {}
for lg in ['de', 'ar', 'zh', 'ru']:
    back_nllb = translate([d[lg] for d in data], lg, 'en')
    back_aya = translate(aya[lg], lg, 'en')
    cn = [chrf(b, e) for b, e in zip(back_nllb, EN)]
    ca = [chrf(b, e) for b, e in zip(back_aya, EN)]
    fid[lg] = dict(nllb_roundtrip_chrf=sum(cn) / len(cn), aya_roundtrip_chrf=sum(ca) / len(ca),
                   per_claim_nllb=cn, per_claim_aya=ca)
    print(f'{lg}: round-trip chrF  NLLB {fid[lg]["nllb_roundtrip_chrf"]:.1f} | Aya {fid[lg]["aya_roundtrip_chrf"]:.1f}', flush=True)
out = [dict(d, **{lg: aya[lg][i] for lg in aya}, nllb={lg: d[lg] for lg in aya}) for i, d in enumerate(data)]
json.dump(out, open('data/fc_aya_multi.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
json.dump(fid, open('results/fc_translation_fidelity.json', 'w'), indent=1)
print('SAVED data/fc_aya_multi.json')
for x in out[:2]:
    print('---', x['en']); [print('  ', lg, x[lg]) for lg in aya]

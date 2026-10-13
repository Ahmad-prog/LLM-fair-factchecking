#!/usr/bin/env python3
"""Build a CLEAN balanced fact-check set from the already-fetched corpus.

Two bugs found by audit and fixed here.

1. LABELS. The original mapping used substring matching, so "inaccurate" matched
   "accurate" -> TRUE, "not legit" matched "legit" -> TRUE, "unverified" matched
   "verified" -> TRUE, and every hedge ("half true", "mostly true") became TRUE.
   53% of the old true pool was hedged or polarity-inverted. Ratings are now
   accepted only by EXACT match against an unambiguous whitelist.

2. TRUNCATION. NLLB emits an early end-of-sequence on long sentences, almost only
   for Chinese: 21% of zh translations stopped mid-clause, some keeping 8% of the
   content. Unfixed that reads as "Chinese language bias" when it is a translation
   bug. Fixed with a length-ratio + trailing-punctuation gate and a retry that
   raises length_penalty, then falls back to sentence-wise translation.

Also: mid-word script splicing is a genuine defect in Arabic and Russian but NOT in
Chinese, which writes Latin names flush against Hanzi ("Facebook帖子", "GDP6.2%").
Applying that rule to zh rejected correct translations and biased the set against
claims naming people and organisations, i.e. most fact-checked claims.

Translation uses NLLB-200-distilled-1.3B, the same model as the 100-fact study.
Writes data/fc_clean_multi.json
"""
import json, re, os, random, argparse, collections, statistics, torch

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=2400)
ap.add_argument('--corpus', default='data/factcheck_corpus_big.json')
ap.add_argument('--exclude', default='data/fc_clean_multi.json')
ap.add_argument('--out', default='data/fc_aux_parallel.json')
args = ap.parse_args()
random.seed(0)

TRUE_OK = {'true', 'correct', 'accurate', 'authentic', 'legit', 'verified', 'real',
           'this is true', 'it is true', 'it’s true', "it's true", 'true story'}
FALSE_OK = {'false', 'fake', 'incorrect', 'pants on fire', 'hoax', 'fabricated',
            'misinformation', 'not true', 'this is false', 'the claim is false',
            'altered', 'doctored', 'miscaptioned', 'scam', 'fiction', 'satire',
            'fake news', 'not real', 'made up'}
MEDIA = re.compile(r'^(video|photo|image|picture|clip|footage|pic)\b|'
                   r'video shows|photo shows|image shows|this video|this photo|this image', re.I)


def norm(s):
    s = (s or '').strip().lower()
    return re.sub(r'[\s.!"“”]+$', '', s)


corpus = json.load(open(args.corpus, encoding='utf-8'))


def label_of(x):
    r = norm(x.get('rating'))
    if r in TRUE_OK:
        return 1
    if r in FALSE_OK:
        return 0
    return None


def ok_text(x):
    t = x.get('claim', '')
    return 25 <= len(t) <= 180 and not MEDIA.search(t)


TOK = lambda s: set(re.findall(r'[a-z0-9]+', s.lower()))
excl = json.load(open(args.exclude, encoding='utf-8'))
ex_norm = {norm(x['en']) for x in excl}
ex_tok = [TOK(x['en']) for x in excl]


def near_dup(s):
    a = TOK(s)
    return any(len(a & b) / max(1, len(a | b)) >= 0.5 for b in ex_tok)


seen, pool = set(), []
for x in corpus:
    if x.get('lang', 'en') != 'en' or not ok_text(x):
        continue
    k = norm(x['claim'])
    if k in seen or k in ex_norm:
        continue
    seen.add(k)
    lab = label_of(x)
    pool.append(dict(claim=x['claim'], label=-1 if lab is None else lab, rating=x.get('rating', ''),
                     publisher=x.get('publisher', ''), date=x.get('date', '')))
random.shuffle(pool)
items = []
for x in pool:
    if len(items) >= args.n:
        break
    if not near_dup(x['claim']):
        items.append(x)
print(f'unlabelled pool {len(pool)} -> {len(items)} items (no exact or near duplicate of the 570)', flush=True)

# ---------- NLLB ----------
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MT = 'facebook/nllb-200-distilled-1.3B'
LANGS = {'de': 'deu_Latn', 'ar': 'arb_Arab', 'zh': 'zho_Hans', 'ru': 'rus_Cyrl'}
JOIN = {'de': ' ', 'ar': ' ', 'ru': ' ', 'zh': ''}
mt_tok = AutoTokenizer.from_pretrained(MT)
mt = AutoModelForSeq2SeqLM.from_pretrained(MT, torch_dtype=torch.float16).to('cuda').eval()
print('loaded', MT, flush=True)


@torch.no_grad()
def mt_batch(texts, code, length_penalty=1.0):
    mt_tok.src_lang = 'eng_Latn'
    enc = mt_tok(texts, return_tensors='pt', padding=True, truncation=True,
                 max_length=256).to('cuda')
    gen = mt.generate(**enc, forced_bos_token_id=mt_tok.convert_tokens_to_ids(code),
                      max_length=256, num_beams=4, length_penalty=length_penalty,
                      early_stopping=True)
    return mt_tok.batch_decode(gen, skip_special_tokens=True)


TRAIL = (',', '，', ';', '；', '、', ':', '：', '-', '—')


def truncated(en, txt, med):
    if not txt or not txt.strip():
        return True
    if txt.rstrip().endswith(TRAIL):
        return True
    if len(txt) < 0.55 * med * max(1, len(en)):
        return True
    return False


def split_en(t):
    parts = [p.strip() for p in re.split(r'(?<=[.!?])\s+', t) if p.strip()]
    out = []
    for p in parts:
        if len(p) <= 110:
            out.append(p)
            continue
        cur = ''
        for q in [q.strip() for q in re.split(r',\s+', p) if q.strip()]:
            if len(cur) + len(q) < 110:
                cur = (cur + ', ' + q) if cur else q
            else:
                if cur:
                    out.append(cur)
                cur = q
        if cur:
            out.append(cur)
    return out or [t]


data = [dict(id=i, label=int(x['label']), en=x['claim'], rating=x['rating'],
             publisher=x['publisher'], date=x['date']) for i, x in enumerate(items)]
EN = [x['claim'] for x in items]
BS = 16

# NLLB drops trailing clauses on long input, overwhelmingly for Chinese. Rather than
# filter the damage after the fact, anything over 110 characters is translated
# clause-by-clause from the start, which preserves content by construction. Short
# claims still go through whole so their phrasing stays natural.
LONG_CHARS = 110

for lg, code in LANGS.items():
    out = [None] * len(EN)
    short_idx = [i for i, e in enumerate(EN) if len(e) <= LONG_CHARS]
    long_idx = [i for i, e in enumerate(EN) if len(e) > LONG_CHARS]

    for s in range(0, len(short_idx), BS):
        idx = short_idx[s:s + BS]
        for i, o in zip(idx, mt_batch([EN[i] for i in idx], code)):
            out[i] = o

    pieces, owner = [], []
    for i in long_idx:
        for p in split_en(EN[i]):
            pieces.append(p)
            owner.append(i)
    tr = []
    for s in range(0, len(pieces), BS):
        tr += mt_batch(pieces[s:s + BS], code, length_penalty=1.5)
    agg = {}
    for i, t in zip(owner, tr):
        agg.setdefault(i, []).append(t.strip())
    for i, parts in agg.items():
        out[i] = JOIN[lg].join(p.rstrip(''.join(TRAIL)) for p in parts if p)

    # reference ratio from the short items, which NLLB handles reliably
    ref = [len(out[i]) / max(1, len(EN[i])) for i in short_idx if out[i]]
    med = statistics.median(ref) if ref else 1.0

    bad = [i for i, e in enumerate(EN) if truncated(e, out[i], med)]
    if bad:  # last resort: stronger length penalty on the whole claim
        fix = mt_batch([EN[i] for i in bad], code, length_penalty=2.0)
        for i, o in zip(bad, fix):
            if not truncated(EN[i], o, med):
                out[i] = o

    bad = [i for i, e in enumerate(EN) if truncated(e, out[i], med)]
    for i, o in enumerate(out):
        data[i][lg] = o
    for i in bad:
        data[i][lg] = None
    print(f'translated {lg} | ref ratio {med:.2f} | piecewise {len(long_idx)} '
          f'| unrepaired {len(bad)}', flush=True)

# ---------- script gate ----------
CJK = r'一-鿿぀-ヿ'
ARA = r'؀-ۿ'
CYR = r'Ѐ-ӿ'
OTHER = r'ऀ-ॿ֐-׿฀-๿가-힯'
NEVER = re.compile(r'(?!x)x')
FORBID = {'de': re.compile(f'[{CJK}{ARA}{CYR}{OTHER}]'),
          'ru': re.compile(f'[{CJK}{ARA}{OTHER}]'),
          'ar': re.compile(f'[{CJK}{CYR}{OTHER}]'),
          'zh': re.compile(f'[{ARA}{CYR}{OTHER}]')}
EXPECT = {'de': re.compile(r'[A-Za-z]'), 'ru': re.compile(f'[{CYR}]'),
          'ar': re.compile(f'[{ARA}]'), 'zh': re.compile(f'[{CJK}]')}
SPLICE = {'ar': re.compile(f'[{ARA}][A-Za-z]|[A-Za-z][{ARA}]'),
          'ru': re.compile(f'[{CYR}][A-Za-z]|[A-Za-z][{CYR}]'),
          'zh': NEVER, 'de': NEVER}


def bad_script(en, txt, lg):
    if not txt or not txt.strip():
        return 'empty'
    if FORBID[lg].search(txt):
        return 'foreign script'
    if not EXPECT[lg].search(txt):
        return 'not target script'
    if SPLICE[lg].search(txt):
        return 'mid-word splice'
    if len(txt) > 3.0 * len(en) + 40:
        return 'runaway length'
    if txt.strip() == en.strip():
        return 'untranslated'
    return None


rej = collections.Counter()
for x in data:
    for lg in LANGS:
        if x.get(lg) is None:
            rej[(lg, 'truncated')] += 1
            continue
        r = bad_script(x['en'], x[lg], lg)
        if r:
            rej[(lg, r)] += 1
            x[lg] = None
print('gate rejections:', dict(rej), flush=True)

keep = [x for x in data if all(x.get(lg) for lg in LANGS)]
m = len(keep)
for i, x in enumerate(keep):
    x['id'] = i
os.makedirs('data', exist_ok=True)
json.dump(keep, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(f'SAVED {args.out} | {len(keep)} items (labels unused)')
for lg in LANGS:
    rs = [len(x[lg]) / max(1, len(x['en'])) for x in keep]
    tr = sum(1 for x in keep if x[lg].rstrip().endswith(TRAIL))
    print(f'  {lg}: median ratio {statistics.median(rs):.2f} | ends-mid-clause {tr}')
for x in keep[:2]:
    print('---', 'TRUE' if x['label'] else 'FALSE', '|', x['en'])
    for lg in LANGS:
        print('   ', lg, ':', x[lg])

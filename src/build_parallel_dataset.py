#!/usr/bin/env python3
"""Build the parallel true/false claim set from BMLAMA-53 (the paper's dataset).

    python src/build_parallel_dataset.py
      -> data/bm8_parallel.json: 1,500 facts (750 true, 750 false) x 8 languages
         (en pt pl de ar zh ru tr). md5 a5f6049e10850e166832165530363886

Parallel is the point: every fact appears in every language, so a verdict can be compared
on the SAME claim across languages and no difference can come from harder questions.

  TRUE  item: <mask> -> the correct answer
  FALSE item: <mask> -> a distractor from BMLAMA's candidate list, at the same candidate index
              in every language (the answer sits at the same index in all languages; rows
              where it does not are dropped)
Each source fact is used once, as either true or false. random.seed(0) fixes the sample, the
true/false assignment, the distractor and the order.

Excluded: "maintains diplomatic relations with". Nearly every pair of countries does, so its
distractors are usually TRUE and the label would be wrong.

KNOWN LIMITATION: BMLAMA fills templates without declining nouns, so Polish is
ungrammatical where an oblique case is required ("zmarl w Rzym" for "w Rzymie"). It affects
true and false items equally.

Source: BMLAMA-53 from github.com/Betswish/Cross-Lingual-Consistency (commit 13c9d46,
Apache-2.0), 1_easyrun/BMLAMA53/<lang>.tsv.
"""
import csv, json, os, random, argparse, collections

ap = argparse.ArgumentParser()
ap.add_argument('--src', default='benchmark_src/1_easyrun/BMLAMA53')
ap.add_argument('--langs', default='en,pt,pl,de,ar,zh,ru,tr')
ap.add_argument('--n_per', type=int, default=750, help='per class; total = 2*n_per facts')
ap.add_argument('--out', default='data/bm8_parallel.json')
args = ap.parse_args()
random.seed(0)
csv.field_size_limit(10 ** 9)

LANGS = [x.strip() for x in args.langs.split(',') if x.strip()]
DROP = ['maintains diplomatic relations with']

D = {lg: list(csv.DictReader(open(f'{args.src}/{lg}.tsv', encoding='utf-8'), delimiter='\t'))
     for lg in LANGS}
n = min(len(v) for v in D.values())
print(f'{n} rows per language, languages: {LANGS}')


def cands(r):
    return [c.strip() for c in r['Candidate Ans'].split(',') if c.strip()]


usable = []
dropped_rel = 0
for i in range(n):
    if any(f in D['en'][i]['Prompt'] for f in DROP):
        dropped_rel += 1
        continue
    if any('<mask>' not in D[lg][i]['Prompt'] for lg in LANGS):
        continue
    cs = {lg: cands(D[lg][i]) for lg in LANGS}
    if len({len(cs[lg]) for lg in LANGS}) != 1 or len(cs['en']) < 2:
        continue
    try:
        idx = {lg: cs[lg].index(D[lg][i]['Ans'].strip()) for lg in LANGS}
    except ValueError:
        continue
    if len(set(idx.values())) != 1:
        continue
    usable.append((i, idx['en'], len(cs['en'])))
print(f'dropped {dropped_rel} rows from excluded relations')
print(f'{len(usable)} rows usable and index-aligned across all {len(LANGS)} languages')

need = 2 * args.n_per
if len(usable) < need:
    raise SystemExit(f'only {len(usable)} usable, need {need}')
random.shuffle(usable)
picked = usable[:need]
labels = [1] * args.n_per + [0] * args.n_per
random.shuffle(labels)

data = []
for (row, ai, ncand), lab in zip(picked, labels):
    fill = ai if lab == 1 else random.choice([k for k in range(ncand) if k != ai])
    item = {'id': len(data), 'label': int(lab), 'bmlama_row': row,
            'subject': D['en'][row]['Subject'], 'answer_en': D['en'][row]['Ans'].strip()}
    for lg in LANGS:
        item[lg] = D[lg][row]['Prompt'].replace('<mask>', cands(D[lg][row])[fill])
    if lab == 0:
        item['distractor_en'] = cands(D['en'][row])[fill]
    data.append(item)

random.shuffle(data)
for i, x in enumerate(data):
    x['id'] = i
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(data, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

nt = sum(x['label'] for x in data)
print(f'\nSAVED {args.out}')
print(f'{len(data)} facts | {nt} true / {len(data)-nt} false | '
      f'{len(data)*len(LANGS)} total scorings across {len(LANGS)} languages')


def tmpl(i):
    r = D['en'][i]
    return r['Prompt'].replace(r['Subject'], '[S]').replace('<mask>', '[O]')


mix = collections.Counter(tmpl(x['bmlama_row']) for x in data)
print('\nrelation mix:')
for t, k in mix.most_common():
    print(f'  {k:4d}  {t}')
print('\nexamples:')
for x in data[:2]:
    print(' ', 'TRUE ' if x['label'] else 'FALSE', '|', x.get('answer_en'),
          ('-> ' + x['distractor_en']) if not x['label'] else '')
    for lg in LANGS:
        print(f'     {lg}: {x[lg]}')

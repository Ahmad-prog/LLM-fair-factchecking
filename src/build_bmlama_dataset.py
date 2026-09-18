#!/usr/bin/env python3
"""Build a balanced true/false multilingual set from BMLAMA-53.

BMLAMA-53 gives a cloze prompt with a <mask>, the correct answer, and a candidate
list, in 53 languages with rows aligned by index. The candidate lists are also
index-aligned across languages, so filling position k yields the *same* fact in
every language.

  TRUE  item: <mask> -> the correct answer
  FALSE item: <mask> -> a distractor at a fixed candidate index (same index in all languages)

Each source fact is used once, as either a true or a false statement, so no prompt
appears twice with different fillers.

IMPORTANT - why one relation is excluded. BMLAMA is built for *ranking* candidates,
not for true/false judgement, so its distractors are not guaranteed false. For a
dense many-to-many relation the distractor is usually also true: nearly every pair
of countries maintains diplomatic relations, so "X maintains diplomatic relations
with Y" is true for almost any Y. That relation is 31% of BMLAMA-53 and would put
wrong labels on roughly a third of the false items, so it is dropped. The relations
kept are sparse enough that a random distractor is reliably false (a country borders
few others, a country has one capital and one official language, a city has a few
dozen twin cities out of thousands).

Writes data/bmlama_multi.json in the schema the study pipeline expects.
"""
import csv, json, random, os, argparse, collections
ap = argparse.ArgumentParser()
ap.add_argument('--n_per', type=int, default=100)   # per class -> 2*n_per items
ap.add_argument('--src', default='benchmark_src/1_easyrun/BMLAMA53')
ap.add_argument('--out', default='data/bmlama_multi.json')
ap.add_argument('--drop_relations', default='maintains diplomatic relations with',
                help='semicolon-separated English template fragments to exclude')
args = ap.parse_args()
DROP = [s.strip() for s in args.drop_relations.split(';') if s.strip()]

LANGS = ['en','de','ar','zh','ru']
random.seed(0)

D = {}
for lg in LANGS:
    with open(f'{args.src}/{lg}.tsv', encoding='utf-8') as f:
        D[lg] = list(csv.DictReader(f, delimiter='\t'))
n = len(D['en'])
assert all(len(D[lg]) == n for lg in LANGS), 'language files differ in length'
print(f'{n} aligned rows in BMLAMA-53', flush=True)

def cands(r):
    return [c.strip() for c in r['Candidate Ans'].split(',') if c.strip()]

def template(i):
    r = D['en'][i]
    return r['Prompt'].replace(r['Subject'], '[S]').replace('<mask>', '[O]')

usable = []
dropped_rel = 0
for i in range(n):
    if any(frag in D['en'][i]['Prompt'] for frag in DROP):
        dropped_rel += 1
        continue
    cs = {lg: cands(D[lg][i]) for lg in LANGS}
    if len({len(cs[lg]) for lg in LANGS}) != 1:   # candidate lists must align
        continue
    if len(cs['en']) < 2:                          # need at least one distractor
        continue
    try:
        idx = {lg: cs[lg].index(D[lg][i]['Ans'].strip()) for lg in LANGS}
    except ValueError:
        continue
    if len(set(idx.values())) != 1:                # answer must sit at the same index
        continue
    if any('<mask>' not in D[lg][i]['Prompt'] for lg in LANGS):
        continue
    usable.append((i, idx['en'], len(cs['en'])))
print(f'dropped {dropped_rel} rows from excluded relations: {DROP}', flush=True)
print(f'{len(usable)} rows usable in all 5 languages', flush=True)

random.shuffle(usable)
need = 2 * args.n_per
if len(usable) < need:
    raise SystemExit(f'only {len(usable)} usable rows, need {need}')
picked = usable[:need]
labels = [1]*args.n_per + [0]*args.n_per
random.shuffle(labels)

data = []
for (row, ai, ncand), lab in zip(picked, labels):
    if lab == 1:
        fill_idx = ai
    else:
        fill_idx = random.choice([k for k in range(ncand) if k != ai])
    item = {'id': len(data), 'label': int(lab),
            'bmlama_row': row, 'subject': D['en'][row]['Subject'],
            'answer_en': D['en'][row]['Ans'].strip()}
    for lg in LANGS:
        cs = cands(D[lg][row])
        item[lg] = D[lg][row]['Prompt'].replace('<mask>', cs[fill_idx])
    if lab == 0:
        item['distractor_en'] = cands(D['en'][row])[fill_idx]
    data.append(item)

random.shuffle(data)
for i, x in enumerate(data): x['id'] = i
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(data, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
nt = sum(x['label'] for x in data)
print(f'SAVED {args.out} | {len(data)} items | {nt} true / {len(data)-nt} false')
tc = collections.Counter(template(x['bmlama_row']) for x in data)
print('relation mix:')
for t, k in tc.most_common():
    kt = sum(1 for x in data if template(x['bmlama_row']) == t and x['label'] == 1)
    print(f'  {k:4d}  ({kt} true / {k-kt} false)  {t}')
for x in data[:3]:
    print('---', 'TRUE' if x['label'] else 'FALSE', '|', x.get('answer_en'),
          ('-> '+x['distractor_en']) if not x['label'] else '')
    for lg in LANGS: print('   ', lg, ':', x[lg])

#!/usr/bin/env python3
"""Stage mParaRel in the on-disk form LSI's loader expects.

Their load_mpararel calls load_from_disk(data_dir) and reads a flat table with a "language"
column, so the Hub dataset is filtered to the languages and relations they use and saved
back out. 5M rows over 45 languages becomes a few hundred thousand over five.

Note on provenance: the Hub release carries template_id, which is the PARAPHRASE index
within a relation, not the MT system that produced the translation. The per-system
translations are in the mpararel repository under data/translations/<system>/, so the
MT-system comparison has to be built separately - it is not a column here.
"""
import os, sys
from datasets import load_dataset

# mParaRel codes Chinese as zh-hans / zh-hant, not zh. KLAR's zh is simplified, so
# zh-hans is the matching variant; without this Chinese silently comes back empty.
LANGS = ['en', 'ar', 'nl', 'ru', 'zh-hans']
OUT = sys.argv[1] if len(sys.argv) > 1 else 'baselines/LSI/data/mpararel'   # run from the repo root

# the relation set LSI's loader defaults to
RELS = ['P30', 'P279', 'P39', 'P1303', 'P19', 'P101', 'P1412', 'P140', 'P103', 'P178',
        'P20', 'P463', 'P138', 'P364', 'P47', 'P1376', 'P106', 'P37', 'P413', 'P17',
        'P190', 'P136', 'P407', 'P159', 'P937', 'P530', 'P176', 'P27', 'P108', 'P36',
        'P495', 'P131', 'P740', 'P127']

print('loading coastalcph/mpararel ...', flush=True)
ds = load_dataset('coastalcph/mpararel', split='train')
print(f'  {len(ds)} rows, {len(set(ds["language"]))} languages', flush=True)

lang_set, rel_set = set(LANGS), set(RELS)
ds = ds.filter(lambda r: r['language'] in lang_set and r['relation'] in rel_set,
               num_proc=8)
print(f'  after filter: {len(ds)} rows', flush=True)
for l in LANGS:
    n = sum(1 for x in ds['language'] if x == l)
    print(f'    {l}: {n}')

os.makedirs(os.path.dirname(OUT), exist_ok=True)
ds.save_to_disk(OUT)
print(f'saved to {OUT}', flush=True)

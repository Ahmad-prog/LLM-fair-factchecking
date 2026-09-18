#!/usr/bin/env python3
"""Rebuild the two datasets INCLINE reads but does not ship.

  data/xcopa/test.<lang>.jsonl   evaluation set, one JSON object per line with
                                 premise / choice1 / choice2 / label / question
  data/ncwm/en-<lang>/train.*    parallel sentences used to fit the alignment matrix

English is not an XCOPA config. XCOPA's test split is the 500 SuperGLUE COPA test items
translated in order, so the English text comes from SuperGLUE and the labels come from
XCOPA (SuperGLUE hides test labels). Alignment is checked, not assumed: every language must
agree on the label vector, and the row count must match.

Their code reads ./data/ncwm/en-<lang>/train.<lang>, 500 parallel sentences, but the repo
ships no data and the README gives no source. News Commentary covers only it and zh of the
nine XCOPA languages, so those two are built from News Commentary as a faithful check and
every language is also built from OPUS-100, which covers them all and is ungated (both
FLORES variants require accepting terms). Run the two-language overlap first: if News
Commentary and OPUS-100 agree on it and zh, the OPUS numbers for the other seven can be
trusted.
"""
import os, json, sys
from datasets import load_dataset

LANGS = ['et', 'id', 'it', 'sw', 'ta', 'th', 'tr', 'vi', 'zh']
OUT = os.path.join(os.environ.get('FFC_ROOT', '.'), 'baselines/INCLINE/data')
N_PARALLEL = 500

# FLORES+ language codes. Two differ from the NLLB-200 codes people usually reach for:
# Estonian is ekk_Latn (standard Estonian, not the est macrolanguage) and Chinese is
# cmn_Hans (Mandarin, not the zho macrolanguage). XCOPA's zh is simplified.
FLORES = {'et': 'ekk_Latn', 'id': 'ind_Latn', 'it': 'ita_Latn', 'sw': 'swh_Latn',
          'ta': 'tam_Taml', 'th': 'tha_Thai', 'tr': 'tur_Latn', 'vi': 'vie_Latn',
          'zh': 'cmn_Hans', 'en': 'eng_Latn'}


def build_xcopa():
    os.makedirs(f'{OUT}/xcopa', exist_ok=True)
    per = {}
    for lg in LANGS:
        d = load_dataset('cambridgeltl/xcopa', lg, split='test')
        per[lg] = d
        print(f'  xcopa {lg}: {len(d)} rows')

    # every language must describe the same items in the same order
    ref = list(per[LANGS[0]]['label'])
    for lg in LANGS[1:]:
        assert list(per[lg]['label']) == ref, f'{lg} label vector differs - rows not aligned'
        assert len(per[lg]) == len(ref), f'{lg} row count differs'
    print(f'  alignment verified across {len(LANGS)} languages, {len(ref)} items')

    en = load_dataset('aps/super_glue', 'copa', split='test')
    assert len(en) == len(ref), f'COPA test has {len(en)} rows, XCOPA has {len(ref)}'
    q_ref = list(per[LANGS[0]]['question'])
    assert list(en['question']) == q_ref, 'question field differs between COPA and XCOPA'
    print(f'  COPA test aligns with XCOPA ({len(en)} items, question field matches)')

    for lg in LANGS:
        d = per[lg]
        with open(f'{OUT}/xcopa/test.{lg}.jsonl', 'w', encoding='utf-8') as f:
            for r in d:
                f.write(json.dumps({'premise': r['premise'], 'choice1': r['choice1'],
                                    'choice2': r['choice2'], 'label': r['label'],
                                    'question': r['question']}, ensure_ascii=False) + '\n')
    # English text from SuperGLUE, labels borrowed from XCOPA (SuperGLUE test labels are -1)
    with open(f'{OUT}/xcopa/test.en.jsonl', 'w', encoding='utf-8') as f:
        for r, lab in zip(en, ref):
            f.write(json.dumps({'premise': r['premise'], 'choice1': r['choice1'],
                                'choice2': r['choice2'], 'label': lab,
                                'question': r['question']}, ensure_ascii=False) + '\n')
    print(f'  wrote test.en.jsonl + {len(LANGS)} language files')


def write_pair(lg, en_lines, tgt_lines, tag):
    d = f'{OUT}/{tag}/en-{lg}'
    os.makedirs(d, exist_ok=True)
    n = min(len(en_lines), len(tgt_lines), N_PARALLEL)
    for name, lines in (('en', en_lines), (lg, tgt_lines)):
        with open(f'{d}/train.{name}', 'w', encoding='utf-8') as f:
            f.write('\n'.join(x.replace('\n', ' ').strip() for x in lines[:n]) + '\n')
    print(f'  {tag}/en-{lg}: {n} parallel sentences')


def build_news_commentary():
    for lg in ['it', 'zh']:
        try:
            d = load_dataset('Helsinki-NLP/news_commentary', f'en-{lg}', split='train')
            en = [r['translation']['en'] for r in d.select(range(min(2000, len(d))))]
            tg = [r['translation'][lg] for r in d.select(range(min(2000, len(d))))]
            keep = [(a, b) for a, b in zip(en, tg) if 20 < len(a) < 400 and len(b) > 10]
            write_pair(lg, [a for a, _ in keep], [b for _, b in keep], 'ncwm')
        except Exception as e:
            print(f'  news_commentary en-{lg} FAILED: {type(e).__name__}: {str(e)[:120]}')


def build_flores():
    """FLORES+ dev: 997 sentences, professionally translated, covering all nine languages.

    This is the closest available stand-in for the parallel corpus INCLINE fits on but does
    not ship. Preferred over OPUS-100, which carries no Swahili at all and whose text is
    subtitle register - fitting an alignment matrix on film dialogue when the paper fitted
    on news prose would be a confound, not just a substitution.
    """
    en = load_dataset('openlanguagedata/flores_plus', FLORES['en'], split='dev')
    en_txt = [r['text'] for r in en]
    for lg in LANGS:
        try:
            d = load_dataset('openlanguagedata/flores_plus', FLORES[lg], split='dev')
            tgt = [r['text'] for r in d]
            assert len(tgt) == len(en_txt), f'{lg}: {len(tgt)} rows vs english {len(en_txt)}'
            write_pair(lg, en_txt, tgt, 'flores')
        except Exception as e:
            print(f'  FLORES+ {lg} FAILED: {type(e).__name__}: {str(e)[:120]}')


def build_opus():
    """OPUS-100, because both FLORES variants are gated on the Hub.

    FLORES+ and facebook/flores would be the cleaner corpora, but both require accepting
    terms. OPUS-100 is ungated, covers all nine XCOPA languages paired with English, and is
    the same kind of material as the News Commentary text INCLINE fits on. Sentences are
    length-filtered so the alignment matrix is not fitted on fragments.
    """
    for lg in LANGS:
        try:
            d = load_dataset('Helsinki-NLP/opus-100', f'en-{lg}', split='train')
            take = d.select(range(min(20000, len(d))))
            keep = []
            for r in take:
                a_, b_ = r['translation']['en'], r['translation'][lg]
                if 30 < len(a_) < 400 and len(b_) > 15:
                    keep.append((a_, b_))
                if len(keep) >= N_PARALLEL:
                    break
            write_pair(lg, [a_ for a_, _ in keep], [b_ for _, b_ in keep], 'opus')
        except Exception as e:
            print(f'  OPUS-100 en-{lg} FAILED: {type(e).__name__}: {str(e)[:120]}')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('all', 'xcopa'):
        print('XCOPA:'); build_xcopa()
    if what in ('all', 'ncwm'):
        print('News Commentary (it, zh only - the rest are not covered):')
        build_news_commentary()
    if what in ('all', 'flores'):
        print('FLORES+ (all nine languages, the preferred corpus):'); build_flores()
    if what == 'opus':
        print('OPUS-100 (fallback, no Swahili):'); build_opus()
    print('done')

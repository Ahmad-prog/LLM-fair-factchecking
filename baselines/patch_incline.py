#!/usr/bin/env python3
"""Minimal, documented edits to INCLINE's intervention.py.

The method is untouched. Three changes, all about making the run reproducible:

  1. CORPUS env var selects the parallel corpus directory. Their code hardcodes
     ./data/ncwm, but the repo ships no data and News Commentary covers only 2 of their
     9 languages, so the corpus has to be swappable to run at all.
  2. LANGS env var restricts the language list, so the faithful News-Commentary subset
     (it, zh) can be run separately from the FLORES+ run over all nine.
  3. Results are appended to a JSON file instead of only printed, so the sigma sweep can
     be read back rather than scraped from stdout.
"""
import io

P = 'intervention.py'
s = io.open(P, encoding='utf-8').read()

a = "langs = ['en','et','id','it','sw','ta','th','tr','vi','zh']"
b = ("import os as _os\n"
     "# LANGS lets us run the News-Commentary subset (it, zh) separately from the\n"
     "# FLORES+ run over all nine languages. English stays first: it is the target space.\n"
     "langs = _os.environ.get('LANGS', 'en,et,id,it,sw,ta,th,tr,vi,zh').split(',')\n"
     "# CORPUS names the parallel-sentence directory under ./data/. Their code hardcoded\n"
     "# 'ncwm', which the repo does not ship and which covers only 2 of the 9 languages.\n"
     "CORPUS = _os.environ.get('CORPUS', 'ncwm')\n"
     "RESULT_PATH = _os.environ.get('RESULT_PATH', 'results/incline_results.json')")
assert a in s, 'langs line not found'
s = s.replace(a, b, 1)

for old, new in [
    ('with open(f"./data/ncwm/en-{lang}/train.en", encoding="utf-8") as f:',
     'with open(f"./data/{CORPUS}/en-{lang}/train.en", encoding="utf-8") as f:'),
    ('with open(f"./data/ncwm/en-{lang}/train.{lang}", encoding="utf-8") as g:',
     'with open(f"./data/{CORPUS}/en-{lang}/train.{lang}", encoding="utf-8") as g:'),
]:
    assert old in s, f'not found: {old[:50]}'
    s = s.replace(old, new, 1)

a = """        EM,F1 = eval(ans_res,answer_all,lang_id)
        print(langs[lang_id],sigma,EM)"""
b = """        EM,F1 = eval(ans_res,answer_all,lang_id)
        print(langs[lang_id],sigma,EM, flush=True)
        # keep every sigma, not just the printed line, so the sweep can be read back
        import json as _json
        _os.makedirs(_os.path.dirname(RESULT_PATH) or '.', exist_ok=True)
        _rows = []
        if _os.path.exists(RESULT_PATH):
            try:
                _rows = _json.load(open(RESULT_PATH, encoding='utf-8'))
            except ValueError:
                _rows = []
        _rows.append(dict(corpus=CORPUS, lang=langs[lang_id], sigma=float(sigma),
                          em=float(EM), f1=float(F1), n=int(counts)))
        _json.dump(_rows, open(RESULT_PATH, 'w'), indent=1)"""
assert a in s, 'result print block not found'
s = s.replace(a, b, 1)

io.open('intervention_repro.py', 'w', encoding='utf-8', newline='').write(s)
print('wrote intervention_repro.py')

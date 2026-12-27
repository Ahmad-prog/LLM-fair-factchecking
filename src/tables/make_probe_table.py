#!/usr/bin/env python3
"""[Earlier version of the paper. This paper: Section 3 numbers from src/paper/paper_numbers.py, table from
 src/paper/probe_share.py.]

Read-out against a linear probe (Section 5.1 and its appendix table).

Reads results/probe_compare_<tag>.json (src/probe_compare.py) for the probe, and
results/lookup_<tag>.json for the read-out before and after RoSh. The probe is the best
candidate layer, for English and for each non-English language, and the non-English values
average the seven languages.

  gap     probe - read-out
  closed  (RoSh - baseline) / (non-English gap before); the Mean row uses the mean gap

usage: python src/tables/make_probe_table.py [results_dir]
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, NONEN

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = []
print(f"{'model':14s} {'EN':>6s} {'probe':>6s} {'gap':>7s} | {'base':>6s} {'RoSh':>6s} {'probe':>6s} {'gap b':>7s} {'gap a':>7s} {'closed':>7s}")
for tag, name in MODELS:
    pr = json.load(open(os.path.join(RES, f"probe_compare_{tag}.json")))["per_lang"]
    lk = json.load(open(os.path.join(RES, f"lookup_{tag}.json")))
    per = lk["configs"]["depth3"]["per_lang"]
    en, en_p = lk["baseline_en"], pr["en"]["probe_best"]
    b = float(np.mean([per[l]["auroc_before"] for l in NONEN]))
    a = float(np.mean([per[l]["auroc"] for l in NONEN]))
    p = float(np.mean([pr[l]["probe_best"] for l in NONEN]))
    rows.append((en, en_p, b, a, p))
    print(f"{name:14s} {en:6.3f} {en_p:6.3f} {en_p - en:+7.3f} | {b:6.3f} {a:6.3f} {p:6.3f} {p - b:+7.3f} {p - a:+7.3f} {100 * (a - b) / (p - b):6.0f}%")
en, en_p, b, a, p = (float(np.mean(c)) for c in zip(*rows))
print(f"{'Mean':14s} {en:6.3f} {en_p:6.3f} {en_p - en:+7.3f} | {b:6.3f} {a:6.3f} {p:6.3f} {p - b:+7.3f} {p - a:+7.3f} {100 * (a - b) / (p - b):6.0f}%")
print(f"\nrepresentational shortfall (EN probe - non-EN probe) {en_p - p:.3f}; "
      f"extra read-out loss ((probe-base) non-EN - EN) {(p - b) - (en_p - en):.3f}; "
      f"residual gap after RoSh {en - a:.3f}")

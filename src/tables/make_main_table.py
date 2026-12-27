#!/usr/bin/env python3
"""[Earlier version of the paper (seven languages, the first RoSh runs). This paper: src/paper/main_table.py.]

Main results (Table 1) and per-language results (Table 2), held out.

Reads, for each of the eight models:
  results/lookup_<tag>.json   English AUROC, per-language AUROC before and after the depth-3
                              recipe, and accuracy / directional consistency after
  results/arms_<tag>.json     accuracy / directional consistency of the untouched baseline
                              (the arms run scores the baseline at the same median operating
                              point, fitted on the fit half)

Non-English numbers average all seven languages. Gap is English minus non-English; gap closed
is (gap before - gap after) / gap before per model, and the Mean row averages the per-model
values with anything above 100% counted as 100%.

usage: python src/tables/make_main_table.py [results_dir]
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, NONEN

RES = sys.argv[1] if len(sys.argv) > 1 else "results"


def row(tag):
    lk = json.load(open(os.path.join(RES, f"lookup_{tag}.json")))
    cfg = lk["configs"]["depth3"]
    per = cfg["per_lang"]
    en = lk["baseline_en"]
    before = float(np.mean([per[l]["auroc_before"] for l in NONEN]))
    after = float(np.mean([per[l]["auroc"] for l in NONEN]))
    arms = json.load(open(os.path.join(RES, f"arms_{tag}.json")))["arms"]
    acc_b = float(np.mean([arms[l]["baseline"]["acc"] for l in NONEN]))
    dir_b = float(np.mean([arms[l]["baseline"]["directional"] for l in NONEN]))
    gb, ga = en - before, en - after
    return dict(en=en, before=before, after=after, gb=gb, ga=ga,
                closed=(gb - ga) / gb if gb > 0 else float("nan"),
                acc_b=acc_b, acc_a=cfg["mean_acc"], dir_b=dir_b, dir_a=cfg["mean_directional"],
                per={l: (per[l]["auroc_before"], per[l]["auroc"]) for l in NONEN})


R = {tag: row(tag) for tag, _ in MODELS}
pct = lambda c: ">100%" if c > 1 else f"{100 * c:.0f}%"
print("Table 1 (non-English mean, held out)")
print(f"{'model':14s} {'EN':>6s} {'before':>7s} {'after':>6s} {'gap b':>7s} {'gap a':>7s} {'closed':>7s}  accuracy       directional")
for tag, name in MODELS:
    r = R[tag]
    print(f"{name:14s} {r['en']:6.3f} {r['before']:7.3f} {r['after']:6.3f} {r['gb']:+7.3f} {r['ga']:+7.3f} {pct(r['closed']):>7s}  "
          f"{r['acc_b']:.3f} -> {r['acc_a']:.3f}  {r['dir_b']:.3f} -> {r['dir_a']:.3f}")
m = {k: float(np.mean([R[t][k] for t, _ in MODELS])) for k in ("en", "before", "after", "gb", "ga", "acc_b", "acc_a", "dir_b", "dir_a")}
closed = float(np.mean([min(R[t]["closed"], 1.0) for t, _ in MODELS]))
print(f"{'Mean':14s} {m['en']:6.3f} {m['before']:7.3f} {m['after']:6.3f} {m['gb']:+7.3f} {m['ga']:+7.3f} {100 * closed:6.0f}%  "
      f"{m['acc_b']:.3f} -> {m['acc_a']:.3f}  {m['dir_b']:.3f} -> {m['dir_a']:.3f}")

print("\nTable 2 (AUROC per language, before -> after)")
print(f"{'model':14s} " + " ".join(f"{l.upper():>13s}" for l in NONEN))
for tag, name in MODELS:
    print(f"{name:14s} " + " ".join(f"{b:.3f} -> {a:.3f}" for b, a in (R[tag]["per"][l] for l in NONEN)))
cells = [R[t]["per"][l] for t, _ in MODELS for l in NONEN]
d = [round(a - b, 3) for b, a in cells]
print(f"\n{len(cells)} cells: {sum(x > 0 for x in d)} improve, {sum(x == 0 for x in d)} unchanged, "
      f"largest regression {min(d):+.3f}")

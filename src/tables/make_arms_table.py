#!/usr/bin/env python3
"""[Earlier version of the paper (controls at two layers). This paper: controls at three layers
 (arms_<m>_d3.json), numbers from src/paper/paper_numbers.py and the table from src/paper/appendix_tables.py.]

Control table (appendix): every arm, averaged over the eight models and seven languages.

Reads results/arms_<tag>.json (from src/run_arms.py) and writes results/arms_table.json.
Values are held-out AUROC averaged over the seven non-English languages, except the three
arms that act on English (reverse / en_en / en_scramble), which are scored on English.
"vs method" is the arm minus the method (shift_rot), or minus the English baseline for the
English arms; the shift and rotation shares are (arm - baseline) / (method - baseline).

usage: python src/tables/make_arms_table.py [results_dir]
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
ARMS = [  # key, printed name, compared against
    ("baseline", "baseline", "nonen"),
    ("shift", "shift only", "nonen"),
    ("rotate", "rotation only", "nonen"),
    ("shift_rot", "shift + rotation (RoSh)", "nonen"),
    ("linear", "unconstrained linear map", "nonen"),
    ("misaligned", "scrambled pairing", "nonen"),
    ("random_rot", "random rotation", "nonen"),
    ("random_shift", "random shift", "nonen"),
    ("random_shift_rot", "random shift + rotation", "nonen"),
    ("wrong_layer", "right map, wrong layer", "nonen"),
    ("reverse", "inverse map, on English", "en"),
    ("en_en", "English to itself", "en"),
    ("en_scramble", "English, rows unpaired", "en"),
]

data = {tag: json.load(open(os.path.join(RES, f"arms_{tag}.json"))) for tag, _ in MODELS}
mean = {k: float(np.mean([data[t]["mean"][k] for t, _ in MODELS])) for k, _, _ in ARMS}
en_base = float(np.mean([data[t]["en"]["auroc"] for t, _ in MODELS]))
method = mean["shift_rot"]

out = dict(models=[n for _, n in MODELS], english_baseline=en_base, arms=[])
print(f"{'arm':28s} {'AUROC':>7s} {'vs method':>10s}")
for k, name, ref in ARMS:
    vs = mean[k] - (method if ref == "nonen" else en_base)
    out["arms"].append(dict(key=k, name=name, auroc=mean[k], vs_method=vs, compared_with=ref))
    print(f"{name:28s} {mean[k]:7.3f} {'' if k == 'shift_rot' else f'{vs:+10.3f}'}")
gain = method - mean["baseline"]
print(f"\nEnglish baseline {en_base:.3f}; shift share {100 * (mean['shift'] - mean['baseline']) / gain:.0f}%, "
      f"rotation share {100 * (mean['rotate'] - mean['baseline']) / gain:.0f}%")
json.dump(out, open(os.path.join(RES, "arms_table.json"), "w"), indent=1)

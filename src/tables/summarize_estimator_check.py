"""Summarise results/estimator_check_<tag>.json: current SVD R vs closest-to-identity R.

Appendix B check (non-uniqueness of R).

usage: python src/tables/summarize_estimator_check.py results/estimator_check_llama3b.json results/estimator_check_gemma9b.json
"""
import json, sys
import numpy as np

for path in sys.argv[1:]:
    j = json.load(open(path))
    E = j["estimators"]
    if "svd" not in E or "closest" not in E:
        print(f"{path}: incomplete (has {list(E)}), still running?")
        continue
    s, c = E["svd"], E["closest"]
    langs = list(s["per_lang"])
    print(f"\n=== {j['tag']}  ({j['model']}, d={j['hidden']}, sqrt(2d)={np.sqrt(2 * j['hidden']):.1f}) ===")
    print(f"baseline non-EN AUROC {np.mean([j['baseline_per_lang'][l] for l in langs]):.4f}")
    print(f"{'lang':4s} {'AUROC svd':>9s} {'closest':>8s} {'diff':>8s} | {'acc svd':>7s} {'closest':>8s} {'diff':>7s}")
    for l in langs:
        a, b = s["per_lang"][l], c["per_lang"][l]
        print(f"{l:4s} {a['auroc']:9.4f} {b['auroc']:8.4f} {b['auroc'] - a['auroc']:+8.4f} | "
              f"{a['acc']:7.4f} {b['acc']:8.4f} {b['acc'] - a['acc']:+7.4f}")
    print(f"MEAN {s['nonen_auroc']:9.4f} {c['nonen_auroc']:8.4f} {c['nonen_auroc'] - s['nonen_auroc']:+8.4f} | "
          f"{s['mean_acc']:7.4f} {c['mean_acc']:8.4f} {c['mean_acc'] - s['mean_acc']:+7.4f}   "
          f"directional {s['mean_directional']:.4f} -> {c['mean_directional']:.4f}")

    ds = [d for l in langs for d in s["diag"][l].values()]
    dc = [d for l in langs for d in c["diag"][l].values()]
    res_gap = max(abs(a["train_residual"] - b["train_residual"]) / a["train_residual"] for a, b in zip(ds, dc))
    print(f"diagnostics over {len(ds)} fitted layers:")
    print(f"  rank(M)                  {min(d['rank'] for d in ds)}-{max(d['rank'] for d in ds)}")
    print(f"  det = -1 (reflections)   svd {sum(d['det'] < 0 for d in ds)}/{len(ds)}   closest {sum(d['det'] < 0 for d in dc)}/{len(dc)}")
    print(f"  ||R - I||_F              svd {min(d['r_minus_i_fro'] for d in ds):.1f}-{max(d['r_minus_i_fro'] for d in ds):.1f}"
          f"   closest {min(d['r_minus_i_fro'] for d in dc):.1f}-{max(d['r_minus_i_fro'] for d in dc):.1f}")
    print(f"  train residual, max relative gap svd vs closest: {res_gap:.2e}  (should be ~0)")
    oos = [d["out_of_span_share_mean"] for d in ds]
    print(f"  out-of-span share of held-out activations: mean {100 * np.mean(oos):.2f}%  max {100 * np.max(oos):.2f}%")
    print(f"  ||mu_en - mu_l||         {min(d['shift_norm'] for d in ds):.2f}-{max(d['shift_norm'] for d in ds):.2f}")

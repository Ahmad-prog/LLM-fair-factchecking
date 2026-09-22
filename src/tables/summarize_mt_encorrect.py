"""Translation-system table (appendix): RoSh on mParaRel split by MT system, Qwen3-8B.

Reads results/rosh_mpararel_<mt>_qwen3_8b_<mt>_encorrect_last.json (from
scripts/run_external.sh) and prints, for all test claims and for the English-correct subset,
the change in non-English accuracy and in agreement with English, with a stratified paired
bootstrap 95% CI (B = 5000, numpy default_rng(0); the stream is shared across rows, so keep
the row order to reproduce the intervals exactly).

usage: python src/tables/summarize_mt_encorrect.py [results_dir]
"""
import json, os, sys
import numpy as np

MTS = ["bing", "google", "m2m100", "mbart50", "opus"]
B = 5000
rng = np.random.default_rng(0)


RES = sys.argv[1] if len(sys.argv) > 1 else "results"


def load(mt):
    return json.load(open(os.path.join(RES, f"rosh_mpararel_{mt}_qwen3_8b_{mt}_encorrect_last.json")))


def per_item(j, idx):
    """Per-item non-EN mean of (correct after - correct before) and of (agree-with-EN after - before)."""
    ne = [l for l in j["langs"] if l != "en"]
    b, a, c = j["before"]["preds"], j["after"]["preds"], j["correct"]
    ctl = j["control"]
    dacc = np.array([np.mean([(a[l][i] == c[l][i]) - (b[l][i] == c[l][i]) for l in ne]) for i in idx])
    dagr = np.array([np.mean([(a[l][i] == a["en"][i]) - (b[l][i] == b["en"][i]) for l in ne]) for i in idx])
    dctl = np.array([np.mean([np.mean([(k["preds"][l][i] == k["preds"]["en"][i]) for k in ctl])
                              - (b[l][i] == b["en"][i]) for l in ne]) for i in idx])
    base = np.array([np.mean([b[l][i] == c[l][i] for l in ne]) for i in idx])
    en = np.array([b["en"][i] == c["en"][i] for i in idx])
    return dict(dacc=dacc, dagr=dagr, dctl=dctl, base=base, en=en)


def ci(groups, key):
    """Stratified paired bootstrap over items (one stratum per bucket)."""
    pts = np.concatenate([g[key] for g in groups])
    boots = []
    for _ in range(B):
        boots.append(np.mean(np.concatenate([g[key][rng.integers(0, len(g[key]), len(g[key]))] for g in groups])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * pts.mean(), 100 * lo, 100 * hi


rows = {}
for mt in MTS:
    j = load(mt)
    n = len(j["test_idx"])
    allidx = list(range(n))
    ok = j["en_correct_idx"]
    rows[mt] = dict(N=j["N"], n_test=n, n_ok=len(ok), full=per_item(j, allidx), ok=per_item(j, ok))

fmt = lambda t: f"{t[0]:+6.2f} [{t[1]:+6.2f}, {t[2]:+6.2f}]"
for scope in ("full", "ok"):
    print(f"\n=== {'ALL test claims' if scope == 'full' else 'ENGLISH-CORRECT test claims'} ===")
    print(f"{'bucket':16s} {'n':>4s} {'EN acc':>7s} {'nonEN base':>10s}  {'dAcc [95% CI]':>24s}  {'dAgree-EN [95% CI]':>24s}  {'ctl dAgree-EN':>13s}")
    groups_all = []
    for mt in MTS + ["m2m100+mbart50", "all"]:
        if mt == "m2m100+mbart50":
            g = [rows["m2m100"][scope], rows["mbart50"][scope]]
        elif mt == "all":
            g = [rows[m][scope] for m in MTS]
        else:
            g = [rows[mt][scope]]
        n = sum(len(x["dacc"]) for x in g)
        en = 100 * np.mean(np.concatenate([x["en"] for x in g]))
        base = 100 * np.mean(np.concatenate([x["base"] for x in g]))
        ctl = 100 * np.mean(np.concatenate([x["dctl"] for x in g]))
        print(f"{mt:16s} {n:4d} {en:7.2f} {base:10.2f}  {fmt(ci(g, 'dacc')):>24s}  {fmt(ci(g, 'dagr')):>24s}  {ctl:+13.2f}")

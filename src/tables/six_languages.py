#!/usr/bin/env python3
"""[Not the paper's numbers: this summary reads the first RoSh runs (lookup_<m>.json, RoSh 75%). The paper reports
 the per-claim rescoring of the same split (RoSh 76%); its tables and numbers come from src/paper/ (scripts/make_paper.sh).]

Six-language tables: every headline number without Arabic.

The paper's languages minus Arabic: pt, pl, de, zh, ru, tr (English is the reference).
Reads only result files the other scripts write, on CPU, in seconds:

  results/lookup_<m>.json            RoSh (run_lookup.py): configs.depth3.per_lang.<l>.{auroc_before, auroc}, baseline_en
  results/probe_compare_<m>.json     linear probe (probe_compare.py): per_lang.<l>.{probe_best, baseline}
  results/arms_<m>.json              controls (run_arms.py, depth 2): arms.<l>.<arm>.auroc
  results/orbit_<m>.json             ORBIT baseline (run_orbit.py): baseline.{en, per_lang}, heldout.<variant>.per_lang.<l>.auroc;
                                     variant orbit_noar (layer and lambda chosen on the six languages) when Arabic is left
                                     out, orbit (chosen over all seven) when it is included
  results/rb_scores_nllb600_<m>.json pivot translation (rb_score_bt.py): results.{orig, tt}.<l>.auroc

Definitions (as in the paper):
  gap        = English AUROC - mean AUROC of the non-English languages, per model, held-out half
  gap closed = (gap before - gap after) / gap before per model, capped at 100%; the Mean row averages the
               per-model values (the value from the mean gaps is printed too)
  closed (mean gaps, overshoot as 0) = 1 - sum over models of max(gap after, 0) / sum of gap before: the gap of
               the model averages, with a model that ends above English counted as zero gap (the measure the
               ACL abstract uses: RoSh 75%, ORBIT 55%, pivot 52% on six languages; 67%, 46%, 65% with Arabic)
  gain       = mean non-English AUROC after - before, per model, each method against its own run's untouched
               model; "same starting point" prints how far the three runs' untouched AUROCs differ (the paper's
               runs: within 0.001 for every model and language, English included)
  cells      = model x language pairs; a cell is "lowered" if AUROC after < before; "tie" within 0.003;
               "lowered > 0.01" counts cells that lose more than one AUROC point

Run with --langs pt,pl,de,ar,zh,ru,tr to reproduce the 7-language numbers (Table 1 with Arabic)
(gap 0.050 -> 0.015, 68% closed), which checks the script.

usage: python src/tables/six_languages.py [--results results] [--langs pt,pl,de,zh,ru,tr] [--out results/six_languages.json]
"""
import argparse
import json
import os
import sys
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS  # noqa: E402

TIE = 0.003


def closed(gb, ga):
    return min((gb - ga) / gb, 1.0) if gb > 0 else float("nan")


def summarise(rows, cells):
    """rows: (tag, en, before, after); cells: {(tag, lang): (before, after)}."""
    gb = [en - b for _, en, b, _ in rows]
    ga = [en - a for _, en, _, a in rows]
    d = [a - b for b, a in cells.values()]
    worst = min(cells.items(), key=lambda kv: kv[1][1] - kv[1][0])
    return dict(
        before=mean(r[2] for r in rows), after=mean(r[3] for r in rows),
        gain=mean(r[3] - r[2] for r in rows),
        gap_before=mean(gb), gap_after=mean(ga),
        closed_mean_of_models=mean(closed(x, y) for x, y in zip(gb, ga)),
        closed_from_mean_gaps=1 - mean(ga) / mean(gb),
        closed_mean_gaps_overshoot0=1 - sum(max(x, 0.0) for x in ga) / sum(gb),
        models_improved=sum(r[3] > r[2] for r in rows),
        per_model={dict(MODELS)[t]: dict(en=en, before=b, after=a, gap_before=en - b, gap_after=en - a,
                                         closed=closed(en - b, en - a)) for t, en, b, a in rows},
        cells=dict(n=len(d), improved=sum(x > 0 for x in d), lowered=sum(x < 0 for x in d),
                   lowered_beyond_tie=sum(x < -TIE for x in d), lowered_over_001=sum(x < -0.01 for x in d), worst=min(d),
                   worst_cell=f"{dict(MODELS)[worst[0][0]]} {worst[0][1]} {worst[1][0]:.3f} -> {worst[1][1]:.3f}"),
    )


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rosh(res, langs):
    rows, cells = [], {}
    for t, _ in MODELS:
        d = load(f"{res}/lookup_{t}.json")
        pl = d["configs"]["depth3"]["per_lang"]
        rows.append((t, d["baseline_en"], mean(pl[l]["auroc_before"] for l in langs), mean(pl[l]["auroc"] for l in langs)))
        cells.update({(t, l): (pl[l]["auroc_before"], pl[l]["auroc"]) for l in langs})
    return rows, cells


ORBIT_VARIANT = {}


def orbit(res, langs):
    rows, cells = [], {}
    for t, _ in MODELS:
        d = load(f"{res}/orbit_{t}.json")
        # six languages: the choice made on those six (orbit_noar); with Arabic: the choice made over all seven
        var = "orbit_noar" if "ar" not in langs and "orbit_noar" in d["heldout"] else "orbit"
        ORBIT_VARIANT[t] = var
        base, aft = d["baseline"]["per_lang"], d["heldout"][var]["per_lang"]
        rows.append((t, d["baseline"]["en"], mean(base[l] for l in langs), mean(aft[l]["auroc"] for l in langs)))
        cells.update({(t, l): (base[l], aft[l]["auroc"]) for l in langs})
    return rows, cells


def pivot(res, langs):
    rows, cells = [], {}
    for t, _ in MODELS:
        r = load(f"{res}/rb_scores_nllb600_{t}.json")["results"]
        o, tt = r["orig"], r["tt"]
        rows.append((t, o["en"]["auroc"], mean(o[l]["auroc"] for l in langs), mean(tt[l]["auroc"] for l in langs)))
        cells.update({(t, l): (o[l]["auroc"], tt[l]["auroc"]) for l in langs})
    return rows, cells


def same_start(res, langs):
    """Largest difference between the untouched AUROCs of the RoSh, ORBIT and pivot runs, per model (English included)."""
    out = {}
    for t, _ in MODELS:
        runs = []
        d = load(f"{res}/lookup_{t}.json"); pl = d["configs"]["depth3"]["per_lang"]
        runs.append({"en": d["baseline_en"], **{l: pl[l]["auroc_before"] for l in langs}})
        for f, get in ((f"{res}/orbit_{t}.json", lambda d: {"en": d["baseline"]["en"], **{l: d["baseline"]["per_lang"][l] for l in langs}}),
                       (f"{res}/rb_scores_nllb600_{t}.json", lambda d: {k: d["results"]["orig"][k]["auroc"] for k in ["en"] + langs})):
            if os.path.exists(f):
                runs.append(get(load(f)))
        out[dict(MODELS)[t]] = max(abs(x[k] - y[k]) for x in runs for y in runs for k in x) if len(runs) > 1 else float("nan")
    return out


def head_to_head(a, b):
    w = l_ = t = 0
    for k in b:
        diff = a[k][1] - b[k][1]
        t += abs(diff) <= TIE
        w += diff > TIE
        l_ += diff < -TIE
    return dict(rosh_better=w, other_better=l_, tie=t)


def probe(res, langs):
    ep, eb, npb, nb = [], [], [], []
    for t, _ in MODELS:
        p = load(f"{res}/probe_compare_{t}.json")["per_lang"]
        ep.append(p["en"]["probe_best"]); eb.append(p["en"]["baseline"])
        npb.append(mean(p[l]["probe_best"] for l in langs)); nb.append(mean(p[l]["baseline"] for l in langs))
    EP, EB, NP, NB = map(mean, (ep, eb, npb, nb))
    return dict(en_probe=EP, en_answer=EB, nonen_probe=NP, nonen_answer=NB, answer_gap=EB - NB,
                probe_gap=EP - NP, answer_only=(NP - NB) - (EP - EB))


def arms(res, langs):
    out = {}
    for t, _ in MODELS:
        a = load(f"{res}/arms_{t}.json")["arms"]
        for l in langs:
            for arm, v in a[l].items():
                if isinstance(v, dict) and "auroc" in v:
                    out.setdefault(arm, []).append(v["auroc"])
    return {k: mean(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--langs", default="pt,pl,de,zh,ru,tr")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    langs = a.langs.split(",")
    r_rows, r_cells = rosh(a.results, langs)
    out = dict(langs=langs, rosh=summarise(r_rows, r_cells))
    for name, fn in (("orbit", orbit), ("pivot_nllb600", pivot)):
        try:
            rows, cells = fn(a.results, langs)
        except FileNotFoundError as e:
            out[name] = f"missing: {e.filename}"
            continue
        out[name] = summarise(rows, cells)
        out[name]["vs_rosh_cells"] = head_to_head(r_cells, cells)
    out["orbit_variant"] = dict(ORBIT_VARIANT)
    out["same_start"] = same_start(a.results, langs)
    for name, fn in (("probe", probe), ("controls_depth2", arms)):
        try:
            out[name] = fn(a.results, langs)
        except FileNotFoundError as e:
            out[name] = f"missing: {e.filename}"

    print(f"languages: {', '.join(langs)}  ({len(langs)} non-English)")
    print(f"{'':14s} {'before':>7s} {'after':>7s} {'gain':>7s} {'gap':>15s} {'closed':>7s} {'closed*':>7s} {'cells lowered (worst)':>24s} {'> 0.01':>6s}")
    for name in ("rosh", "orbit", "pivot_nllb600"):
        s = out[name]
        if isinstance(s, str):
            print(f"{name:14s} {s}")
            continue
        c = s["cells"]
        print(f"{name:14s} {s['before']:7.3f} {s['after']:7.3f} {s['gain']:+7.3f} "
              f"{s['gap_before']:+.3f} -> {s['gap_after']:+.3f} {s['closed_mean_of_models']:6.0%} "
              f"{s['closed_mean_gaps_overshoot0']:7.0%} {c['lowered']:>3d}/{c['n']} ({c['worst']:+.4f}) {c['lowered_over_001']:>6d}")
    print("closed = per-model share capped at 100%, averaged (paper); closed* = from the mean gaps, overshoot past English as 0 (ACL abstract)")
    print("ORBIT variant per model: " + ", ".join(f"{dict(MODELS)[t]} {v}" for t, v in out["orbit_variant"].items()))
    ss = out["same_start"]
    print(f"same starting point: untouched AUROCs of the RoSh, ORBIT and pivot runs differ by at most {max(ss.values()):.4f} "
          f"(largest: {max(ss, key=ss.get)})")
    print("RoSh per model:")
    for m, v in out["rosh"]["per_model"].items():
        print(f"  {m:13s} EN {v['en']:.3f}  {v['before']:.3f} -> {v['after']:.3f}  gap {v['gap_before']:+.3f} -> {v['gap_after']:+.3f}  closed {v['closed']:.0%}")
    for name in ("orbit", "pivot_nllb600"):
        if not isinstance(out[name], str):
            print(f"cells, RoSh vs {name}: {out[name]['vs_rosh_cells']}")
    if not isinstance(out["probe"], str):
        p = out["probe"]
        print(f"probe: EN {p['en_probe']:.3f} (answer {p['en_answer']:.3f}), non-EN {p['nonen_probe']:.3f} (answer {p['nonen_answer']:.3f}); "
              f"answer gap {p['answer_gap']:.3f}, probe gap {p['probe_gap']:.3f}, answer-only part {p['answer_only']:.3f}")
    if not isinstance(out["controls_depth2"], str):
        print("controls (depth 2): " + ", ".join(f"{k} {v:.3f}" for k, v in out["controls_depth2"].items()))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

# Fair Fact-Checking: Closing the Cross-Lingual Gap in LLM Factual Judgement with RoSh

Code for the paper. A language model asked whether a factual claim is true judges it better
in English than in the same claim in another language. This repository measures that gap on
eight models and eight languages, and implements **RoSh**, a per-language shift and rotation
of the residual stream, fitted in closed form (orthogonal Procrustes) and applied at inference
time, with no training and no weight modified.

Every experiment in the paper can be rerun from this code: the dataset builder reproduces
the paper's claim set byte for byte, and every split, permutation, fold and bootstrap is seeded.

---

## Contents

```
src/
  build_parallel_dataset.py  the paper's dataset: 1,500 parallel claims x 8 languages from BMLAMA-53
  run_lookup.py              the method: per-language greedy layer search, shift + rotation, scrambled control
  run_arms.py                the control suite (all arms, fitted and scored identically)
  probe_compare.py           linear probe per language and layer (Section 5.1)
  estimator_check.py         canonical vs default Procrustes solution (Appendix B)
  run_rosh_external.py       RoSh on KLAR and mParaRel with the LSI baseline's own code
  run_rosh_mt_encorrect.py   the same on mParaRel split by MT system, English-correct subset
  prep_mpararel.py           stage mParaRel in the form LSI's loader reads
  prep_mpararel_mt.py        split it by the machine-translation system of each template
  find_flips.py              claims judged right in English and wrong in another language
  prep_incline_data.py, collect_*.py   baseline data and result collectors
  tables/                    every table in the paper from the JSON results (CPU, seconds)
  run_orbit.py               ORBIT baseline on the paper's split (section 7)
  nllb600_translate.py       every claim translated into English with NLLB-200-distilled-600M (section 7)
  rb_score_bt.py, rb_native.py  untouched-model scores on the original and the translated claims (section 7)
  tables/six_languages.py    every headline number on six languages, for RoSh, ORBIT and the pivot (section 7)
  run_ext_baselines.py       ORBIT and the NLLB pivot on KLAR and mParaRel (section 7)
  tables/ext_benchmarks.py   RoSh vs ORBIT vs the pivot on KLAR and mParaRel, with and without Arabic (section 7)
scripts/
  run_revision.sh            revision experiments (section 6)
  run_main.sh                lookup + arms + probe for all eight models
  run_estimator_check.sh     Appendix B
  run_external.sh            KLAR, mParaRel, and the MT-system split
  run_lsi_baseline.sh        optional: our reproduction of the LSI baseline
  make_tables.sh             all tables
  run_acl_baselines.sh       ORBIT, pivot translation and the six-language tables (section 7)
  run_ext_baselines.sh       ORBIT and the pivot on the external benchmarks, and their table (section 7)
configs/models.tsv           the eight models and their exact run settings
baselines/                   patches that make the baselines' released code runnable
```

No result files are included; every script writes its own JSON into `results/`.

## Install

```bash
python -m venv venv && source venv/bin/activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
export HF_TOKEN=...          # only for gated models (Llama)
```

The paper's runs used Python 3.12.3, the exact versions in `requirements.txt`, CUDA 13.1 and
one NVIDIA RTX PRO 6000 Blackwell (96 GB) per run. Every model fits on one such card; the two
largest run in 4-bit.

## Models

| tag | Hugging Face checkpoint | layers | width d | precision | sweep step | batch |
|---|---|---|---|---|---|---|
| llama3b | `unsloth/Llama-3.2-3B-Instruct` | 28 | 3,072 | fp16 | 2 | 32 |
| mistral7b | `unsloth/mistral-7b-instruct-v0.3` | 32 | 4,096 | fp16 | 2 | 24 |
| gemma9b | `unsloth/gemma-2-9b-it` | 42 | 3,584 | bf16 | 2 | 16 |
| mistral24b | `unsloth/Mistral-Small-24B-Instruct-2501` | 40 | 5,120 | fp16 | 2 | 8 |
| gemma27b | `unsloth/gemma-2-27b-it` | 46 | 4,608 | bf16 | 2 | 8 |
| qwen32b | `Qwen/Qwen2.5-32B-Instruct` | 64 | 5,120 | fp16 | 3 | 8 |
| llama70b | `unsloth/Llama-3.3-70B-Instruct-bnb-4bit` | 80 | 8,192 | 4-bit (pre-quantised) | 3 | 8 |
| deepseek67b | `deepseek-ai/deepseek-llm-67b-chat` | 95 | 8,192 | 4-bit (`--load_4bit`) | 3 | 8 |

The same flags are used for every script that loads a model (`scripts/common.sh`). External
benchmarks use `Qwen/Qwen3-8B`, `meta-llama/Llama-3.1-8B` and `CohereLabs/aya-expanse-8b`.

**Tokenizer check.** Before any activation is collected, the first claim of every language
is round-tripped through encode and decode. If the text does not come back exactly, the
scripts fall back to the checkpoint's `tokenizer.json`, and stop if that fails too. This
matters for `deepseek-llm-67b-chat`, whose default slow tokenizer drops non-Latin script
(Arabic, Chinese and Russian prompts come out empty); its `tokenizer.json` passes.

## 1. Dataset

```bash
git clone https://github.com/Betswish/Cross-Lingual-Consistency benchmark_src
git -C benchmark_src checkout 13c9d46
python src/build_parallel_dataset.py        # -> data/bm8_parallel.json
md5sum data/bm8_parallel.json               # a5f6049e10850e166832165530363886
```

1,500 facts (750 true, 750 false), each in identical form in English, Portuguese, Polish,
German, Arabic, Chinese, Russian and Turkish, from BMLAMA-53 (Apache-2.0). A false claim
replaces the object with a distractor from BMLAMA's candidate list, at the same candidate
index in every language. The relation "maintains diplomatic relations with" is excluded,
because its distractors are usually also true. The claims are not redistributed here; the
builder reconstructs them from the original release.

**Prompt.** Each claim is shown in its own language, wrapped in the model's chat template:

```
Is the following statement true or false? Answer with only the word TRUE or FALSE.
Statement: {claim}
```

The instruction is translated into each language (`INSTR` in `run_lookup.py`); the answer
words stay `TRUE` / `FALSE`. The score of a claim is the logit of the best `TRUE` variant
minus that of the best `FALSE` variant (`TRUE`, `True`, with and without a leading space) at
the answer position. AUROC of this score is the primary metric.

## 2. Main experiment: lookup, controls, probe

```bash
GPU=0 bash scripts/run_main.sh                       # all eight models
GPU=1 ONLY="llama3b gemma9b" bash scripts/run_main.sh  # or a subset, e.g. one lane per GPU
```

Per model this runs, in order:

1. **`run_lookup.py --step {2|3} --depth 3 --seeds 3`**: the method. The claims are split
   once into 750 fit / 750 held out; the fit half is split again into two folds of 375. For
   each language, every s-th layer between 15% and 97% of depth is a candidate
   (`range(max(1, int(0.15 L)), min(L-1, int(0.97 L)) + 1, s)`, 12 to 27 candidates). At each
   candidate the shift and rotation are fitted on fold A and the corrected model's AUROC is
   scored on fold B; the best layer is refitted on all 750 fit claims and kept, and the sweep
   repeats with it in place, up to three layers (layers within +/-1 of a chosen one are
   skipped). The held-out half is scored once, at the end. Writes `results/lookup_<tag>.json`.
2. **`run_arms.py --depth 2 --seeds 3`**: every control at the layers chosen above: shift
   only, rotation only, unconstrained (ridge) map, scrambled pairing, random rotation, random
   shift, random shift + rotation, right map at the wrong layer, inverse map on English,
   English to itself, English rows unpaired. Writes `results/arms_<tag>.json`.
3. **`probe_compare.py`**: an L2-regularised logistic probe on the standardised residual
   stream at every candidate layer, per language, fitted on the fit half and scored once on
   the held-out half. Writes `results/probe_compare_<tag>.json`.

## 3. Appendix B: non-uniqueness of the rotation

```bash
GPU=0 bash scripts/run_estimator_check.sh
```

With 750 fit claims and d >= 3,072, the Procrustes solution is fixed only on the directions
the data spans. This refits Llama-3B and Gemma-9B at the paper's layers with the canonical
solution (the optimal rotation closest to the identity, det +1) and compares it with the
default SVD solution, with per-layer diagnostics.

## 4. External benchmarks (KLAR, mParaRel)

RoSh is run inside the code of latent-space intervention (LSI), with LSI's data loader and
metrics, so only the correction differs.

```bash
# LSI, with the small fixes it needs (see baselines/lsi.patch)
git clone https://github.com/FaezeGhorbanpour/LatentInterventionCrosslingualFactuality baselines/LSI
git -C baselines/LSI checkout 68f5ffe && git -C baselines/LSI apply ../../baselines/lsi.patch
# KLAR
git clone https://github.com/boschresearch/KLAR-CLC baselines/KLAR-CLC
git -C baselines/KLAR-CLC checkout 02f73c5
mkdir -p baselines/LSI/data && ln -s ../../KLAR-CLC/klar baselines/LSI/data/klar
# mParaRel, and its split by machine-translation system
python src/prep_mpararel.py                  # -> baselines/LSI/data/mpararel (from the HF Hub)
git clone https://github.com/coastalcph/mpararel data/mpararel_github
git -C data/mpararel_github checkout 7153b7b
python src/prep_mpararel_mt.py               # -> baselines/LSI/data/mpararel_{bing,google,opus,m2m100,mbart50}
# run
GPU=0 bash scripts/run_external.sh
```

`lsi.patch` changes three lines: the loader accepts the per-MT-system mParaRel names, RankC
handles two rankings of different length, and a distractor with an empty label falls back to
its identifier. None of them touches LSI's correction or its metrics.

The script runs KLAR for all three models and mParaRel for Aya (the one model LSI reports
there), then Qwen3-8B on each MT-system split of mParaRel with per-claim predictions, and
prints the translation-system table.

## 5. Tables

```bash
bash scripts/make_tables.sh
```

| paper | script | reads |
|---|---|---|
| Table 1 (main), Table 2 (per language) | `src/tables/make_main_table.py` | `lookup_*.json`, `arms_*.json` |
| Section 5.1, probe table | `src/tables/make_probe_table.py` | `probe_compare_*.json`, `lookup_*.json` |
| Control table, shift / rotation shares | `src/tables/make_arms_table.py` | `arms_*.json` |
| Layer table | `results/lookup_<tag>.json` → `configs.depth3.per_lang.<lang>.layers` | |
| Scrambled-control table | `results/lookup_<tag>.json` → `configs.depth1.control`, `z` | |
| Appendix B | `src/tables/summarize_estimator_check.py` | `estimator_check_*.json` |
| External benchmarks, MT-system table | `src/tables/summarize_mt_encorrect.py` | `rosh_*.json` |

## 6. Revision experiments

Added during the discussion period. All are driven by `scripts/run_revision.sh` and use the
same models, flags and protocol as the main run.

```bash
export FACTCHECK_API_KEY=...                       # Google Fact Check Tools API key (free)
GPU=0 bash scripts/run_revision.sh rerun            # Appendix Q: per-claim scores, three splits
GPU=0 bash scripts/run_revision.sh analyse          # Appendix Q and A numbers, real-activation figure
GPU=0 bash scripts/run_revision.sh factcheck        # Appendix I: 570 real fact-checked claims
GPU=0 bash scripts/run_revision.sh arms3            # Appendix P, Table 18: controls at three layers
```

| paper | script | writes |
|---|---|---|
| App. I data: fetch, whitelist filter, NLLB-200 translation | `fetch_factcheck.py`, `fetch_factcheck_big.py`, `build_fc_clean.py` | `data/fc_clean_multi.json` |
| App. I table: the whole procedure on 570 claims | `run_lookup_fc.py --data data/fc_clean_multi.json --save_scores` | `results/lookup_fc_<m>.json`, `scores_fc_<m>.npz` |
| App. I intervals | `boot_fc.py`, `boot_cmp.py` | stdout |
| App. I explanations: size, translation, fitting data | `make_bmsub.py` + `run_lookup_fc.py`; `retranslate_aya.py`; `eval_transfer.py`; `build_fc_aux.py` + `run_lookup_aux.py --aux_data data/fc_aux_parallel.json`; `fit_vs_heldout.py` | `results/lookup_bmsub_<m>.json`, `fc_translation_fidelity.json`, `transfer_<m>.json`, `lookup_fcaux_llama3b.json` |
| App. Q: re-run, split 0 (all models) and splits 1, 2 (six models) | `run_lookup_rs.py --split_seed s --ctrl_seeds_final 20 --save_scores` | `results/lookup_rs<s>_<m>.json`, `scores_rs<s>_<m>.npz` |
| App. Q tables: intervals, Holm, splits, 20 controls, argmax | `analyze_rs.py`, `export_rs.py` | stdout, `results/rs_summary.json` |
| App. Q real-activation figure | `fig_capture.py` | `results/fig_real_rs0_llama3b.npz` |
| App. A overlap between the halves | `leak_check.py` | stdout |
| App. P Table 18: every arm at three layers | `run_arms.py --depth 3 --out_suffix _d3` | `results/arms_<m>_d3.json` |

`run_lookup_fc.py`, `run_lookup_rs.py` and `run_lookup_aux.py` are `run_lookup.py` with per-claim scores saved
(`--save_scores`); `run_lookup_aux.py` also adds unlabelled parallel claims to every map fit (`--aux_data`); `run_lookup_rs.py` also takes the split seed and the number of scrambled
controls on the final recipe, and records the raw argmax verdict (1 TRUE, 0 FALSE, -1 neither).
Split 0 is the paper's split; it is not bit-identical to the main run because the re-run used a
newer PyTorch (every entry of Table 2 is reproduced within 0.004).

| what | value | where |
|---|---|---|
| re-run splits | `np.random.RandomState(s)`, s = 0 (the paper's), 1, 2 | `run_lookup_rs.py --split_seed` |
| scrambled controls on the final recipe | 20, `np.random.RandomState(7)` | `run_lookup_rs.py --ctrl_seeds_final 20` |
| bootstrap | 2,000 resamples of the held-out claims, one resample shared by every language and model, `RandomState(0)`; Holm over the 56 cells | `analyze_rs.py`, `boot_fc.py`, `boot_cmp.py` |
| fact-check set | `random.seed(0)` balance to 285 / 285; split `RandomState(0)` 285 / 285 | `build_fc_clean.py`, `run_lookup_fc.py` |

## 7. Baselines from ORBIT, and six languages

Two baselines taken from ORBIT (offset-based activation steering for cross-lingual fact
verification, ICLR 2027), run on the paper's split, and every headline number recomputed on six
non-English languages (Portuguese, Polish, German, Chinese, Russian, Turkish; Arabic left out).

```bash
GPU=0 bash scripts/run_acl_baselines.sh orbit     # ORBIT: one layer + one lambda per model, tuned on the fit half
GPU=0 bash scripts/run_acl_baselines.sh pivot     # translate each claim with NLLB-200-distilled-600M, judge the English
bash scripts/run_acl_baselines.sh tables          # six-language table for RoSh, ORBIT and the pivot (CPU)
bash scripts/run_acl_baselines.sh boot            # paired bootstrap intervals for the same numbers (CPU)
```

| what | script | writes |
|---|---|---|
| ORBIT on the paper's split | `run_orbit.py --step <s> --save_scores` | `results/orbit_<m>.json`, `orbit_scores_<m>.npz` |
| pivot translation, NLLB-200-distilled-600M | `nllb600_translate.py` | `data/bm8_backtr600.json`, `results/nllb600_backtr_quality.json` (chrF per language) |
| untouched model on the original claims and on the translations | `rb_score_bt.py --modes orig,tt --bt data/bm8_backtr600.json` | `results/rb_scores_nllb600_<m>.json` |
| six-language numbers: gap, gap closed, gain, cells lowered, head-to-head cells, probe, controls, same starting point | `tables/six_languages.py` | stdout, `results/six_languages.json` |
| 95% paired bootstrap intervals (claims, and subjects) | `tables/boot_six.py --B 10000` | stdout, `results/boot_six.json` |

**ORBIT.** Reimplemented from the paper (no code had been released when we ran it), for our
text-only, evidence-free task. Per claim in the fitting set, the mean hidden state over the claim
tokens in English minus the same in the target language; the vectors are sign-aligned to the
mean of the first 16 and averaged (no labels). At inference lambda times this vector is added to
every claim token at one layer; English is never shifted. ORBIT chooses one layer and one lambda
per model on labelled validation data; here they are chosen on the fit half only, as RoSh chooses
its layers: vectors from fold A, mean non-English AUROC on fold B, then refitted on all 750
fitting claims and scored once on the held-out 750. The search is generous to ORBIT: RoSh's
candidate layers plus ORBIT's own relative depths, and lambda from ORBIT's grid (0.05 to 0.5)
plus a log scale to 50, with an edge rule that keeps trying 100, 200, 500 while the best lambda is
the largest tried. With ORBIT's own grid alone (`orbit_grid` in the output) it barely moves our
models. `orbit_perlang` (layer and lambda per language) is reported in the same file. The paper's
six-language numbers use `orbit_noar`: the same search, with the one layer and lambda per model
chosen by the mean fold-B AUROC over the six languages (the best layers for that mean also get
the full lambda grid); `orbit`, chosen over all seven languages with Arabic, gives the
seven-language numbers. `--resume` reuses the search stored in an earlier `results/orbit_<tag>.json`
and refuses to run if the untouched fold-B scores differ by 0.002 or more (a different software stack).

**Pivot translation.** ORBIT's setting: NLLB-200-distilled-600M, beam search with 4 beams,
repetition penalty 1.15, no repeated trigram; the model then judges the English translation with
the English prompt. `orig` (the paper's prompt on the original claim) is that run's untouched
baseline, and is checked against `results/scores_rs0_<m>.npz` when section 6 has been run.

**Six languages.** `six_languages.py` reads only result files the scripts above and sections 2
and 6 write. Gap = English AUROC minus the mean AUROC of the other languages, per model, held-out
half; gap closed = per-model share, capped at 100%, averaged over models (the value from the mean
gaps is printed as well); gain = mean non-English AUROC after minus before, each method against its
own run's untouched baseline; a cell (model x language) is lowered if its AUROC falls, a tie within
0.003. The script also prints how far the three runs' untouched AUROCs differ: at most 0.0008 for
the paper's runs, English included. For that, the RoSh runs of Llama-3B and Gemma-27B were repeated
with the versions in `requirements.txt`, the versions of the baseline runs; earlier RoSh runs of
those two models on an older stack differed by up to 0.019 in one language. With
`--langs pt,pl,de,ar,zh,ru,tr` it gives the seven-language numbers (RoSh gap 0.050 to 0.015).

**Gap closed in the ACL abstract.** `six_languages.py` also prints `closed*` = 1 - (sum over models of
max(gap after, 0)) / (sum of gap before): the gap of the model averages, with a model that ends
above English counted as zero gap (RoSh 75%, ORBIT 55%, pivot 52% on six languages; 67%, 46%, 65%
with Arabic), and the number of cells that lose more than one AUROC point (0, 2, 9).

**Intervals.** `boot_six.py` resamples the 750 held-out claims with replacement (a claim keeps
all its languages and every method's scores, so the comparison is paired), and separately the
431 subjects, 10,000 times each, and reports 2.5 / 97.5 percentiles. It reads per-claim scores:
RoSh from `scores_rs0_<m>.npz` (section 6), ORBIT from `orbit_scores_<m>.npz`, the pivot from
`rb_scores_nllb600_<m>.npz`. For the paper (claims): RoSh minus ORBIT +21 points of the gap
[12, 31], RoSh minus the pivot +24 [7, 42]; cells lowered by more than 0.01 RoSh 0 [0, 1], ORBIT
2 [2, 7], pivot 9 [6, 15]. RoSh's own point estimate there is 76%, not 75%, because
`scores_rs0` is a separate rescoring.

### External benchmarks with the same two baselines

ORBIT and the NLLB pivot on KLAR and mParaRel (section 4), with the same LSI data loader,
multiple-choice prompts, split (RandomState(0), half fit / half held-out) and scorer as the RoSh
runs there; each run also scores the untouched model, which reproduces the RoSh files' `before`.

```bash
GPU=0 bash scripts/run_ext_baselines.sh orbit   # ORBIT on KLAR (3 models) and mParaRel (Aya)
GPU=0 bash scripts/run_ext_baselines.sh pivot   # NLLB translation of each prompt, then the untouched model
bash scripts/run_ext_baselines.sh table         # RoSh vs ORBIT vs NLLB, with and without Arabic (CPU)
```

| what | script | writes |
|---|---|---|
| ORBIT and the pivot on KLAR / mParaRel | `run_ext_baselines.py --method orbit\|nllb` | `results/ext_<method>_<data>_<m>.json` (accuracy, predictions and agreement with English per language, before and after), `results/ext_nllb_translations_<data>.json` |
| comparison table | `tables/ext_benchmarks.py` | stdout, `results/ext_table.json` |

**ORBIT here** follows `run_orbit.py`: the offset is computed over, and added to, the question and
option tokens (the answer cue after the options is never shifted); one layer and one lambda per
model chosen on the fit half by fold-B multiple-choice accuracy (same layer set, lambda grid and
edge rule). Variants: `orbit` (selection over all non-English languages), `orbit_noar` (without
Arabic), `orbit_grid` (lambda <= 0.5), `orbit_perlang`. `--selftest` checks the spans, that the
re-implemented scorer equals LSI's `get_mc_accuracy`, and that the hook touches only those tokens.

**The pivot here** translates each prompt's question and four options as one block with
NLLB-200-distilled-600M (ORBIT's decoding settings) and splits the output at the A)-D) markers;
where the markers are lost it translates the question and each option separately (translated one
by one, one-word option names are often hallucinated). The rebuilt prompt uses the English item's
own separator and answer cue; the correct letter is unchanged.

**Note on KLAR's Arabic prompts.** In about 48% of them the answer cue sits inside the question
line, before the options, so the prompt ends on option D; the untouched models score far lower on
these prompts than on the other Arabic ones. `tables/ext_benchmarks.py` reports both parts.

## Seeds and hyperparameters

Nothing is tuned on the held-out half, and every source of randomness is seeded:

| what | value | where |
|---|---|---|
| dataset sample, true/false assignment, distractors, order | `random.seed(0)` | `build_parallel_dataset.py` |
| fit / held-out split (750 / 750) and inner folds (375 / 375) | `np.random.RandomState(0)` permutation | `run_lookup.py`, `run_arms.py`, `probe_compare.py`, `estimator_check.py` |
| candidate layers | every s-th layer in [15%, 97%] of depth; s = 2 (<= 46 layers) or 3 | `--lo 0.15 --hi 0.97 --step` |
| recipe depth | 3 layers (lookup, all tables); arms at the depth-2 stack | `--depth` |
| layer ranking | AUROC on fold B (all 375 items; `--rank_n 0`) | `run_lookup.py` |
| rotation | orthogonal Procrustes, R = U V^T from the SVD of A^T B (default solution) | `run_lookup.py` |
| scrambled-correspondence control | 3 permutations, `np.random.RandomState(7)` | `run_lookup.py --seeds 3` |
| arms: scrambles, random rotations and shifts | 3 draws each, `np.random.RandomState(7 + i)` for language i | `run_arms.py --seeds 3` |
| random rotation | Haar: QR of a Gaussian matrix, signs fixed by diag(R) | `run_arms.py` |
| random shift | same norm as the fitted shift, uniform direction | `run_arms.py` |
| unconstrained map (ridge) | lambda = 1e-2 x mean eigenvalue of A^T A | `run_arms.py --ridge 1e-2` |
| operating threshold (accuracy, consistency) | median of the fit-half scores, per language | `run_lookup.py`, `run_arms.py` |
| probe | standardised features; L2 penalty lambda in {1e-3, 1e-2, 1e-1, 1}; 4 stratified folds, `RandomState(1)`; best candidate layer | `probe_compare.py --folds 4 --grid ...` |
| canonical rotation (Appendix B) | closest to identity, det +1; zero singular value below 1e-6 sigma_max | `estimator_check.py --rtol 1e-6` |
| external benchmarks | languages en ar nl ru zh; step 2; depth 3; 3 controls; 250 items to rank layers; answer position; batch 8; split `RandomState(0)`, controls `RandomState(7)`; LSI loader `seed=42` | `run_external.sh` |
| MT-system confidence intervals | stratified paired bootstrap, B = 5000, `np.random.default_rng(0)` | `summarize_mt_encorrect.py` |
| LSI baseline (optional) | alpha 0.3 (code default) and 0.6 (paper); layers 28 (Qwen3), 20 (Aya, Llama); n_components 1, hidden_dim 256 | `run_lsi_baseline.sh` |
| ORBIT search | folds A / B of the fit half as above; reference = first 16 vectors; lambda in {0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1, 2, 5, 10, 20, 50}, stage (a) {0.1, 1, 10} at every layer, stage (b) all at the 3 best layers, edge rule {100, 200, 500} | `run_orbit.py` |
| pivot translation | NLLB-200-distilled-600M, 4 beams, repetition penalty 1.15, no_repeat_ngram_size 3, max length 256 | `nllb600_translate.py` |
| INCLINE baseline (optional) | sigma swept over the 21 values of its own script | `baselines/` |

GPU kernels (fp16/bf16 matmuls, SVD, QR) are not bit-deterministic across hardware or
library versions, so a rerun can differ from the paper in the third decimal; use the pinned
versions above to stay closest.

## Baselines

The baselines are not redistributed; clone them from their own repositories.

- **LSI** (latent-space intervention): see step 4 and `baselines/lsi.patch`.
- **INCLINE**: `patch_incline*.py` make its released code run: (1) the corpus directory and
  language list become selectable and the sweep is written to JSON; (2) two hooked module
  names that exist in no public version of the model are remapped, and a return-arity
  mismatch between the capture functions and their call sites is fixed; (3) float32 loading
  is restored, which that code assumes through a `torch_dtype=None` default whose meaning
  changed in later `transformers`. The patches change no part of the method.
  `prep_incline_data.py` rebuilds its evaluation set and parallel corpus, asserting that all
  languages share one label vector.

## Cost

One run per model on one 96 GB GPU. The lookup dominates: about 12 hours for Llama-70B and
10 for DeepSeek-67B (4-bit, step 3), much less for the smaller models; the arms and the probe
take a fraction of that. Models are
independent and parallelise across GPUs (`ONLY=... GPU=...`).

## Licence

See `LICENSE`. BMLAMA-53, KLAR, mParaRel and the baseline repositories carry their own terms;
follow those at their source.

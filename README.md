# Closing the Cross-Lingual Gap in LLM Factual Judgement with RoSh

Code and result files for the paper. A language model asked whether a factual claim is true judges it better
in English than the same claim in another language. On 1,500 parallel claims from BMLAMA-53, in English and six
other languages (Portuguese, Polish, German, Chinese, Russian, Turkish), every one of eight instruction-tuned
models (3B to 70B) scores higher in English on average. **RoSh** moves the hidden state at the answer position
toward that of the same claim in English: for each language, a rotation and a shift at each of three layers,
each the closed-form orthogonal Procrustes solution on 750 parallel claims. No gradient is taken, no weight is
changed, no strength is tuned, and truth labels only choose the layers.

On the 750 held-out claims, RoSh closes 76% of the gap [64, 85] and lowers no model-language pair by more than
0.01 AUROC. ORBIT (one offset per language, one layer and strength per model) closes 55% and lowers 2 pairs;
translating the claim into English with NLLB closes 52% and lowers 9. Given a layer and a strength for each
language, ORBIT closes 72%, with strengths up to 500 (the ORBIT paper uses 0.05); within its own grid (strength at
most 0.5) it closes 5%.

**Check the paper's numbers (CPU, minutes):** `bash scripts/make_paper.sh` recomputes every table, figure and
number of the paper from the result files in `paper_results/` and says whether they match the shipped ones.
**Rerun the experiments (GPU):** see [Reproduce](#reproduce).

## Contents

```
paper_results/          the result files behind every number in the paper (README inside lists each file)
src/
  build_parallel_dataset.py  the dataset: 1,500 parallel claims from BMLAMA-53
  run_lookup_rs.py           RoSh with per-claim held-out scores (the paper's RoSh numbers, split seed 0)
  run_lookup.py              the first RoSh fit on the same split (layer stacks reused by the controls and the
                             rotation check; candidate layers of the probe)
  probe_compare.py           linear probe per language and candidate layer (Section 3)
  run_arms.py                every control (Section 5.3)
  estimator_check.py         default against canonical Procrustes solution (appendix rotation check)
  run_orbit.py               ORBIT on the paper's split: per model, per language (--perlang_full), own grid (--grid_noar)
  nllb600_translate.py       every claim translated into English with NLLB-200-distilled-600M
  rb_score_bt.py             unmodified scores on the original and on the translated claims (NLLB baseline)
  run_rosh_external.py       RoSh on KLAR inside LSI's code (--save_preds: per-item predictions)
  run_ext_baselines.py       ORBIT and NLLB on KLAR
  date_check.py              Llama-3.2-3B with the date of each run pinned (appendix, same starting point)
  paper/                     every table, figure and number of the paper from the result files (CPU)
    boot_final.py              paired bootstrap: Table 1 intervals, Section 5.2, appendix statistics
    main_table.py              Table 1        fig_gaps.py  Figure 2        fig_overview.py  Figure 1 (schematic)
    orbit_ladder.py            every ORBIT setting against RoSh (Section 5.2)   orbit_table.py  its appendix table
    depth_foldB.py             why three layers (Section 4)
    probe_share.py             appendix probe table
    appendix_tables.py         the other appendix tables
    klar_bootstrap.py          KLAR without Arabic (Section 5.4)   klar_arabic_format.py  KLAR's Arabic prompt format
    paper_numbers.py           every number in the text -> paper_results/paper_numbers.json
scripts/
  run_paper.sh               every GPU run of RoSh, the probe, the controls, the rotation check and KLAR
  run_acl_baselines.sh       ORBIT per model, per language, own grid, and NLLB
  run_ext_baselines.sh       ORBIT and NLLB on KLAR
  make_paper.sh              every table, figure and number (CPU)
  common.sh                  models and per-model flags used by every script
configs/models.tsv           the eight models and their run settings
baselines/                   patches that make baseline code runnable (LSI is needed for KLAR)
```

The rest of `src/` and `scripts/` belongs to an earlier version of the paper (see [Other code](#other-code)).

## Install

```bash
python -m venv venv && source venv/bin/activate
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
export HF_TOKEN=...          # only for gated models (Llama)
```

The runs used Python 3.12.3, the versions in `requirements.txt`, CUDA 13.1 and one NVIDIA RTX PRO 6000
Blackwell (96 GB) per run. Every model fits on one such card; the two largest run in 4 bits. `make_paper.sh`
needs only `numpy`, `scikit-learn` and `matplotlib`.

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

The same flags are used by every script that loads a model (`scripts/common.sh`). KLAR uses `Qwen/Qwen3-8B`,
`meta-llama/Llama-3.1-8B` and `CohereLabs/aya-expanse-8b`.

**Tokenizer check.** Before any activation is collected, the first claim of every language is round-tripped
through encode and decode. If the text does not come back exactly, the scripts fall back to the checkpoint's
`tokenizer.json` (the fast tokenizer), and stop if that fails too. This matters for `deepseek-llm-67b-chat`,
whose default slow tokenizer drops non-Latin script.

**The date in two chat templates.** The templates of Llama-3.2-3B and Mistral-Small-24B write today's date into
the system prompt, so their scores depend slightly on the day of a run. Every script that builds a prompt takes
`--date_string 23_Dec_2026` (`DATE=23_Dec_2026` in the run scripts); `paper_results/README.md` gives the day of
each of the paper's runs. Pinning Llama-3.2-3B's date reproduces its runs exactly; on Mistral-Small-24B runs on
different days agree within 0.001 AUROC.

## Dataset

```bash
bash scripts/run_paper.sh data              # clones BMLAMA's release at 13c9d46, then:
python src/build_parallel_dataset.py        # -> data/bm8_parallel.json
md5sum data/bm8_parallel.json               # a5f6049e10850e166832165530363886
```

1,500 facts (750 true, 750 false) from BMLAMA-53 (Apache-2.0), each in the same form in English, Portuguese,
Polish, German, Arabic, Chinese, Russian and Turkish. A false claim replaces the object with another candidate
from BMLAMA's list, at the same candidate index in every language. The relation "maintains diplomatic relations
with" is excluded, because its distractors are usually also true. The paper leaves Arabic out (Section 2); the
file keeps it. The claims are not redistributed here; the builder reconstructs them from the original release.

**Prompt.** Each claim is shown in its own language, as one user turn through the model's chat template:

```
Is the following statement true or false? Answer with only the word TRUE or FALSE.
Statement: {claim}
```

The instruction is translated into each language (`INSTR` in `run_lookup_rs.py`); the answer words stay `TRUE` /
`FALSE`. The score of a claim is the logit of the best `TRUE` variant minus that of the best `FALSE` variant
(`TRUE`, `True`, with and without a leading space) at the answer position. AUROC of this score is the metric.

## Where each part of the paper comes from

| Paper | Result files (`paper_results/`) | Run | Table / number |
|---|---|---|---|
| Table 1, Figure 2, gap closed and lowered pairs, Section 5.2 | `scores/` (RoSh, ORBIT per model, NLLB), `boot_final.json` | `run_paper.sh rosh`, `run_acl_baselines.sh orbit`, `run_acl_baselines.sh pivot` | `main_table.py`, `fig_gaps.py`, `boot_final.py`, `paper_numbers.py` |
| Section 3, appendix probe table | `probe_compare_<m>.json` | `run_paper.sh stacks`, `run_paper.sh probe` | `paper_numbers.py`, `probe_share.py` |
| Section 4, why three layers | `scores/lookup_rs0*_<m>.json`, `perlang_full/depth_foldB.json` | `run_paper.sh rosh` | `depth_foldB.py` |
| Section 5.2, ORBIT per language and within its own grid | `perlang_full/orbit_<m>_perlang.*`, `perlang_full/orbit_<m>_gridnoar.*`, `perlang_full/orbit_ladder_numbers.json` | `run_acl_baselines.sh orbit_perlang`, `orbit_grid` | `orbit_ladder.py`, `orbit_table.py` |
| Section 5.3, controls | `arms_<m>_d3.json` | `run_paper.sh controls` | `paper_numbers.py`, `appendix_tables.py` |
| Section 5.4, KLAR | `klar/`, `klar_bootstrap_noar.json` | `run_paper.sh klar`, `run_ext_baselines.sh orbit` / `pivot` | `klar_bootstrap.py`, `klar_arabic_format.py`, `appendix_tables.py` |
| Appendix: models and layers, overlap between the halves, statistics, results per language | `scores/`, `boot_final.json`, `data/bm8_parallel.json` | as above | `appendix_tables.py` |
| Appendix: prompts and claims | `INSTR` in `run_lookup_rs.py`, `data/bm8_parallel.json` | `run_paper.sh data` | - |
| Appendix: rotation check | `estimator_check/` | `run_paper.sh rotation` | `appendix_tables.py` |
| Appendix: ORBIT's choices, same starting point | `orbit_<m>.json`, `scores/`, `perlang_full/date_check_llama3b.json`, `orbit_llama70b_ext/` | `run_acl_baselines.sh orbit`, `src/date_check.py` | `appendix_tables.py` |

## Reproduce

Steps, in order (each loops over the eight models; `GPU=<id>` picks the card, `ONLY="llama3b gemma9b"` a subset):

```bash
bash scripts/run_paper.sh data
GPU=0 bash scripts/run_paper.sh rosh            # RoSh, per-claim scores (split seed 0, three layers)
GPU=0 bash scripts/run_paper.sh stacks          # first fit on the same split: layer stacks and candidate layers
GPU=0 bash scripts/run_paper.sh probe           # linear probe
GPU=0 bash scripts/run_paper.sh controls        # every control at three layers
GPU=0 bash scripts/run_paper.sh rotation        # rotation check (Llama-3.2-3B, Gemma-2-9B)
GPU=0 bash scripts/run_acl_baselines.sh orbit           # ORBIT per model
GPU=0 bash scripts/run_acl_baselines.sh orbit_perlang   # ORBIT per language (resumes the orbit run)
GPU=0 bash scripts/run_acl_baselines.sh orbit_grid      # ORBIT within its own grid (resumes the orbit run)
GPU=0 bash scripts/run_acl_baselines.sh pivot           # NLLB
```

**What happens in a RoSh run** (`run_lookup_rs.py --split_seed 0 --step {2|3} --depth 3`). The claims are split
once into 750 fit and 750 held-out claims, and the fit half again into folds A and B of 375. For each language,
every s-th layer between 15% and 97% of depth is a candidate. At each candidate the shift and rotation are fitted
on fold A and the corrected model's AUROC is scored on fold B; the best layer is refitted on all 750 fit claims
and kept, and the search repeats with it in place until three layers are chosen. The held-out half is scored once,
at the end.

**Collect the result files** of a rerun in one folder with the layout of `paper_results/` (file names in
`paper_results/README.md`; `scores/SOURCES.json` names each method's file per model), then
`RES=<folder> bash scripts/make_paper.sh`.

**KLAR.** RoSh runs inside the code of latent-space intervention (LSI), with LSI's data loader and accuracy scorer,
so only the correction differs:

```bash
git clone https://github.com/FaezeGhorbanpour/LatentInterventionCrosslingualFactuality baselines/LSI
git -C baselines/LSI checkout 68f5ffe && git -C baselines/LSI apply ../../baselines/lsi.patch
git clone https://github.com/boschresearch/KLAR-CLC baselines/KLAR-CLC
git -C baselines/KLAR-CLC checkout 02f73c5
mkdir -p baselines/LSI/data && ln -s ../../KLAR-CLC/klar baselines/LSI/data/klar
GPU=0 bash scripts/run_paper.sh klar                    # RoSh, with per-item predictions
GPU=0 bash scripts/run_ext_baselines.sh orbit           # ORBIT
GPU=0 bash scripts/run_ext_baselines.sh pivot           # NLLB
python src/paper/klar_bootstrap.py <folder with the KLAR result files>
```

`lsi.patch` changes three lines (dataset names, RankC with two rankings of different length, a distractor with an
empty label); none touches LSI's correction or its metrics. KLAR's Arabic is fitted but left out of every number
(`klar_arabic_format.py`: 47.6% of its Arabic prompts put the answer cue before the options).

## Seeds and hyperparameters

Nothing is chosen on the held-out half, and every source of randomness is seeded:

| what | value | where |
|---|---|---|
| dataset sample, true/false assignment, distractors, order | `random.seed(0)` | `build_parallel_dataset.py` |
| fit / held-out split (750 / 750) and folds A / B (375 / 375) | `np.random.RandomState(0)` permutation | every script that fits or scores |
| candidate layers | every s-th layer in [15%, 97%] of depth; s = 2 (<= 46 layers) or 3 | `--lo 0.15 --hi 0.97 --step` |
| layers per language | 3, chosen greedily by fold-B AUROC | `--depth 3` |
| rotation | orthogonal Procrustes, R = U V^T from the SVD of A^T B (default solution), after centring | `run_lookup_rs.py` |
| controls | at the three-layer stacks; scrambles, random rotations and shifts: 3 draws, `np.random.RandomState(7 + i)` for language i; random rotation Haar (QR of a Gaussian matrix, signs fixed by diag(R)); random shift with the fitted shift's norm; free linear map: ridge with lambda = 1e-2 x mean eigenvalue of A^T A | `run_arms.py --depth 3 --seeds 3` |
| probe | standardised features; L2 penalty lambda in {1e-3, 1e-2, 1e-1, 1} by 4 stratified folds on the fit half, `RandomState(1)`; every candidate layer | `probe_compare.py` |
| canonical rotation (rotation check) | closest to identity, det +1; zero singular value below 1e-6 sigma_max | `estimator_check.py --rtol 1e-6` |
| ORBIT per model | offset from folds A, scored on fold B; reference = first 16 vectors; lambda in {0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1, 2, 5, 10, 20, 50}; stage (a) {0.1, 1, 10} at every candidate layer (RoSh's plus ORBIT's relative depths 1, 2, 4, 8, 16, 32 of 36), stage (b) every lambda at the 3 best layers; edge rule {100, 200, 500}; chosen on the six languages | `run_orbit.py` |
| ORBIT per language | from the per-model search, every lambda tried for a language at its own 3 best stage-(a) layers, the edge rule per language | `run_orbit.py --perlang_full` |
| ORBIT within its own grid | as per model, lambda <= 0.5 | `run_orbit.py --grid_noar` |
| NLLB | NLLB-200-distilled-600M, 4 beams, repetition penalty 1.15, no_repeat_ngram_size 3, max length 256; only the claim is translated, the English instruction is placed around it | `nllb600_translate.py`, `rb_score_bt.py` |
| bootstrap | 10,000 paired resamples of the 750 held-out claims, and of their 431 subjects, `np.random.default_rng(0)`; 2.5 / 97.5 percentiles | `src/paper/boot_final.py` |
| KLAR | languages en ar nl ru zh (Arabic left out of every number); step 2; depth 3; 250 fold-B items rank layers; answer position; batch 8; split `RandomState(0)`; LSI loader `seed=42`; bootstrap over questions, 10,000 resamples, seed 0 | `run_paper.sh klar`, `src/paper/klar_bootstrap.py` |

GPU kernels (fp16/bf16 matmuls, SVD, QR) are not bit-deterministic across hardware or library versions, so a rerun
can differ in the third decimal; the pinned versions stay closest.

## Cost

One run per model on one 96 GB GPU. The RoSh layer search dominates: about 12 hours for Llama-3.3-70B and 10 for
DeepSeek-67B (4-bit, step 3), much less for the smaller models. Models are independent and run in parallel across
GPUs (`ONLY=... GPU=...`). `make_paper.sh` runs in about 15 minutes on CPU.

## Other code

From an earlier version of the paper, kept for reference and not used for any number in this one: real
fact-checked claims (`fetch_factcheck*.py`, `build_fc_*.py`, `run_lookup_fc.py`, `run_lookup_aux.py`,
`eval_transfer.py`, `boot_fc.py`, `boot_cmp.py`, `retranslate_aya.py`, `make_bmsub.py`, `fit_vs_heldout.py`,
`scripts/run_revision.sh factcheck`), splits 1 and 2 of the re-run (`analyze_rs.py`, `export_rs.py`), mParaRel and
its split by translation system (`prep_mpararel*.py`, `run_rosh_mt_encorrect.py`), the LSI and INCLINE baselines
(`run_lsi_baseline.sh`, `collect_*.py`, `prep_incline_data.py`, `baselines/patch_incline*.py`), `find_flips.py`,
`fig_capture.py`, `rb_native.py`, `leak_check.py` (the appendix overlap table now comes from
`src/paper/appendix_tables.py`), and `src/tables/` with `scripts/make_tables.sh` (seven languages and the first
RoSh runs). `scripts/run_main.sh` runs the first fit, the controls at two layers and the probe.

## Licence

See `LICENSE`. BMLAMA-53, KLAR and the baseline repositories carry their own terms; follow those at their source.

# paper_results: the result files behind every number in the paper

These are the files the paper's tables, figures and numbers are computed from. `bash scripts/make_paper.sh`
recomputes all of them from this folder; `python src/paper/paper_numbers.py` writes every number the text
prints to `paper_numbers.json`. All scores are on the held-out half (750 claims, split seed 0), six languages
(Portuguese, Polish, German, Chinese, Russian, Turkish) against English. No claim text is included.

| Path | What it holds | Written by |
|---|---|---|
| `scores/SOURCES.json` | which file below is each method's run for each model (the paper's runs) | - |
| `scores/scores_rs0_<m>.npz`, `scores/scores_rs0dec23_llama3b.npz` | **RoSh**, per-claim scores: `base_te_<l>` unmodified, `d3_te_<l>` after RoSh (three layers); `tr`, `te`, `y` | `src/run_lookup_rs.py --split_seed 0 --save_scores` (`scripts/run_paper.sh rosh`) |
| `scores/lookup_rs0*_<m>.json` | those runs' chosen layers and the fold-B score after each round of the layer search | same |
| `scores/orbit_scores_<m>[_noar].npz` | **ORBIT per model** (Table 1): `base_te_<l>`, and `orbit_noar_te_<l>` or `orbit_te_<l>` as `SOURCES.json` `orbit_key` says | `src/run_orbit.py --save_scores` |
| `scores/rb_scores_nllb600_<m>.npz` | **NLLB**: `orig_<l>` unmodified, `tt_<l>` claim translated into English, English prompt | `src/nllb600_translate.py`, `src/rb_score_bt.py --modes orig,tt` |
| `boot_final.json`, `boot_final.log` | paired bootstrap over claims and over subjects (10,000 resamples): Table 1, Section 5.2, appendix statistics | `src/paper/boot_final.py` |
| `orbit_<m>.json` | ORBIT's search scores, choices and held-out results (appendix table of ORBIT's choices) | `src/run_orbit.py` |
| `rb_scores_nllb600_<m>.json` | NLLB's held-out AUROCs | `src/rb_score_bt.py` |
| `lookup_<m>.json` | the first RoSh fit on the same split; its layer stacks are reused by the controls and the rotation check, and the probe reads its candidate layers | `src/run_lookup.py` (`scripts/run_paper.sh stacks`) |
| `probe_compare_<m>.json` | linear probe per language and candidate layer (Section 3, appendix probe table) | `src/probe_compare.py` |
| `arms_<m>_d3.json` | every control at three layers (Section 5.3, appendix controls table) | `src/run_arms.py --depth 3 --out_suffix _d3` |
| `estimator_check/` | default against canonical Procrustes solution, Llama-3.2-3B and Gemma-2-9B (appendix rotation check) | `src/estimator_check.py` |
| `perlang_full/orbit_<m>_perlang.json`, `orbit_scores_<m>_perlang.npz` | **ORBIT per language** (Section 5.2): `orbit_perlang_full` | `src/run_orbit.py --resume --perlang_full` |
| `perlang_full/orbit_<m>_gridnoar.json`, `.npz` | **ORBIT within its own grid** (strength at most 0.5), the three models whose six-language choice differs from `orbit_grid` | `src/run_orbit.py --resume --grid_noar` |
| `perlang_full/orbit_ladder_numbers.json` | every ORBIT setting against RoSh (Section 5.2, appendix table) | `src/paper/orbit_ladder.py` |
| `perlang_full/depth_foldB.json` | fold-B gain of each of the three greedy rounds (Section 4, why three layers) | `src/paper/depth_foldB.py` |
| `perlang_full/date_check_llama3b.json` | Llama-3.2-3B unmodified, with the date pinned to each run's day (appendix, same starting point) | `src/date_check.py` |
| `orbit_llama70b_ext/` | ORBIT on Llama-3.3-70B with strengths 1,000 and 2,000 added; the paper keeps the run with 500 (appendix) | `src/run_orbit.py --resume --ext_lams 100,200,500,1000,2000` |
| `klar/rosh_klar_<t>_last_preds.json` | **KLAR**, RoSh with per-item predictions (Section 5.4) | `src/run_rosh_external.py --save_preds --no_control` (`scripts/run_paper.sh klar`) |
| `klar/ext_orbit_klar_<t>.json`, `klar/ext_nllb_klar_<t>.json` | KLAR, ORBIT (`orbit_noar`) and NLLB | `src/run_ext_baselines.py` |
| `klar/ar_format_split.json` | KLAR's Arabic prompts with the answer cue before the options (why Arabic is left out) | `src/paper/klar_arabic_format.py` |
| `klar_bootstrap_noar.json` | KLAR without Arabic, paired bootstrap over questions (Section 5.4, appendix KLAR table) | `src/paper/klar_bootstrap.py` |

## The day of each run, for the two date-dependent chat templates

The chat templates of Llama-3.2-3B and Mistral-Small-24B write today's date into the system prompt, so their
scores depend slightly on the day a run was made (the others contain no date, or a fixed one). Every script that
builds a prompt takes `--date_string` (e.g. `--date_string 23_Dec_2026`; `DATE=23_Dec_2026` in the run scripts).
The runs behind the paper finished on these days (UTC; a run that crosses midnight starts the day before):

| Run | Llama-3.2-3B | Mistral-Small-24B |
|---|---|---|
| RoSh (`scores/`) | 23 Dec 2026 (`rs0dec23`; checked) | 9 Oct 2026 |
| ORBIT per model | 21 Dec 2026 (checked) | 21 Dec 2026 |
| ORBIT per language | resumed with the date pinned to 21 Dec 2026 | resumed on 25 Dec 2026 |
| NLLB | 17 Dec 2026 | 17 Dec 2026 |
| Probe | 21 Sep 2026 | 21 Sep 2026 |
| Controls | 12 Oct 2026 | 12 Oct 2026 |

Pinning Llama-3.2-3B's date to the ORBIT run's day, and to the RoSh run's day, reproduces each run's unmodified
scores exactly (`perlang_full/date_check_llama3b.json`). On Mistral-Small-24B the runs agree within 0.001 AUROC
whatever the day.

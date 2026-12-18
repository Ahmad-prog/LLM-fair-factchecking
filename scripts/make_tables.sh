#!/usr/bin/env bash
# Every table in the paper from the JSON files the run scripts write. CPU only, seconds.
source "$(dirname "$0")/common.sh"
$PY src/tables/make_main_table.py results      # Table 1 and Table 2
$PY src/tables/make_probe_table.py results     # Section 5.1 and the probe appendix table
$PY src/tables/make_arms_table.py results      # control table, shift / rotation shares
[ -f results/estimator_check_llama3b.json ] && \
  $PY src/tables/summarize_estimator_check.py results/estimator_check_llama3b.json results/estimator_check_gemma9b.json
[ -f results/rosh_mpararel_bing_qwen3_8b_bing_encorrect_last.json ] && \
  $PY src/tables/summarize_mt_encorrect.py results
[ -f results/orbit_llama3b.json ] && [ -f results/rb_scores_nllb600_llama3b.json ] && \
  $PY src/tables/six_languages.py --results results --out results/six_languages.json   # section 7
exit 0

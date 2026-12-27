#!/usr/bin/env bash
# Tables of the EARLIER version of the paper (seven languages, the first RoSh runs), kept for reference.
# The tables and numbers of this paper: scripts/make_paper.sh.
source "$(dirname "$0")/common.sh"
$PY src/tables/make_main_table.py results      # (earlier version)
$PY src/tables/make_probe_table.py results     # (earlier version)
$PY src/tables/make_arms_table.py results      # control table, shift / rotation shares
[ -f results/estimator_check_llama3b.json ] && \
  $PY src/tables/summarize_estimator_check.py results/estimator_check_llama3b.json results/estimator_check_gemma9b.json
[ -f results/rosh_mpararel_bing_qwen3_8b_bing_encorrect_last.json ] && \
  $PY src/tables/summarize_mt_encorrect.py results
[ -f results/orbit_llama3b.json ] && [ -f results/rb_scores_nllb600_llama3b.json ] && \
  $PY src/tables/six_languages.py --results results --out results/six_languages.json   # section 7
exit 0

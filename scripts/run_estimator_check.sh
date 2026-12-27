#!/usr/bin/env bash
# Appendix rotation check: refit Llama-3B and Gemma-9B at the paper's layers with the canonical
# (closest-to-identity, det = +1) rotation and compare with the default SVD solution.
# Needs results/lookup_llama3b.json and results/lookup_gemma9b.json from run_main.sh.
source "$(dirname "$0")/common.sh"
for m in llama3b gemma9b; do
  CUDA_VISIBLE_DEVICES=$GPU $PY -u src/estimator_check.py --model "${HF[$m]}" --tag "$m" \
      ${FLAGS[$m]} > "logs/estimator_check_$m.log" 2>&1 || exit 1
done
$PY src/tables/summarize_estimator_check.py results/estimator_check_llama3b.json results/estimator_check_gemma9b.json

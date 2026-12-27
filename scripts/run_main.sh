#!/usr/bin/env bash
# The first RoSh fit for all eight models (lookup: the layer stacks the controls and the rotation check reuse),
# the controls at two layers (not reported in the paper; it reports three, run_paper.sh controls) and the linear
# probe (Section 3). Each model's arms and probe read the recipe that its lookup run writes, so the order matters.
# scripts/run_paper.sh runs exactly the paper's steps.
#
#   GPU=0 bash scripts/run_main.sh                    # all eight models, one after another
#   GPU=1 ONLY="llama3b gemma9b" bash scripts/run_main.sh
#
# Settings are exactly the paper's: --depth 3 --seeds 3 for the lookup (step 2, or 3 for the
# 64-95-layer models), --depth 2 --seeds 3 for the arms, 4-fold CV over
# lambda in {1e-3, 1e-2, 1e-1, 1} for the probe. Every split, permutation and fold is seeded
# inside the scripts (see README, "Seeds and hyperparameters").
source "$(dirname "$0")/common.sh"
for m in "${MODELS[@]}"; do
  echo "$(date +%H:%M) $m lookup" | tee -a logs/main.log
  CUDA_VISIBLE_DEVICES=$GPU $PY -u src/run_lookup.py --model "${HF[$m]}" --tag "$m" \
      --step "${STEP[$m]}" --depth 3 --seeds 3 ${FLAGS[$m]} > "logs/lookup_$m.log" 2>&1 || exit 1
  echo "$(date +%H:%M) $m arms" | tee -a logs/main.log
  CUDA_VISIBLE_DEVICES=$GPU $PY -u src/run_arms.py --model "${HF[$m]}" --tag "$m" \
      --depth 2 --seeds 3 ${FLAGS[$m]} > "logs/arms_$m.log" 2>&1 || exit 1
  echo "$(date +%H:%M) $m probe" | tee -a logs/main.log
  CUDA_VISIBLE_DEVICES=$GPU $PY -u src/probe_compare.py --model "${HF[$m]}" --tag "$m" \
      ${FLAGS[$m]} > "logs/probe_$m.log" 2>&1 || exit 1
done
echo "$(date +%H:%M) done" | tee -a logs/main.log

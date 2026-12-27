#!/usr/bin/env bash
# Every GPU run behind the paper, with the paper's settings, in the order the later steps need.
# Results go to results/ and logs to logs/; the paper's own result files are in paper_results/.
#
#   bash scripts/run_paper.sh data                  # Section 2: data/bm8_parallel.json from BMLAMA (CPU)
#   GPU=0 bash scripts/run_paper.sh rosh            # Table 1: RoSh with per-claim held-out scores (split seed 0)
#   GPU=0 bash scripts/run_paper.sh stacks          # the first RoSh fit on the same split, whose candidate layers the
#                                                   # probe uses and whose layer stacks the controls and the rotation
#                                                   # check reuse (results/lookup_<m>.json)
#   GPU=0 bash scripts/run_paper.sh probe           # Section 3 and the appendix probe table (needs stacks)
#   GPU=0 bash scripts/run_paper.sh controls        # Section 5.3: every control at three layers (needs stacks)
#   GPU=0 bash scripts/run_paper.sh rotation        # appendix rotation check, Llama-3.2-3B and Gemma-2-9B (needs stacks)
#   GPU=0 bash scripts/run_paper.sh klar            # Section 5.4: RoSh on KLAR (needs the LSI clone, README "KLAR")
# The baselines: scripts/run_acl_baselines.sh (ORBIT, its two further settings, NLLB) and
# scripts/run_ext_baselines.sh (ORBIT and NLLB on KLAR). Tables and numbers: scripts/make_paper.sh.
# DATE=23_Dec_2026 pins the date that Llama-3.2-3B's and Mistral-Small-24B's chat templates write into the prompt
# (paper_results/README.md lists the day of each run). ONLY="llama3b gemma9b" restricts the models.
source "$(dirname "$0")/common.sh"
what=${1:?data | rosh | stacks | probe | controls | rotation | klar}
DATEFLAG=${DATE:+--date_string $DATE}
run() {   # run <log name> <python args...>
  local log=$1; shift
  echo "$(date +%H:%M) $log" | tee -a logs/paper.log
  CUDA_VISIBLE_DEVICES=$GPU $PY -u "$@" > "logs/$log.log" 2>&1 || { echo "failed: logs/$log.log"; exit 1; }
}
case $what in
data)
  [ -d benchmark_src ] || { git clone https://github.com/Betswish/Cross-Lingual-Consistency benchmark_src && git -C benchmark_src checkout 13c9d46; }
  $PY src/build_parallel_dataset.py ;;
rosh)
  for m in "${MODELS[@]}"; do
    run "lookup_rs0_$m" src/run_lookup_rs.py --model "${HF[$m]}" --tag "rs0_$m" --split_seed 0 --step "${STEP[$m]}" \
        --depth 3 --seeds 3 --ctrl_seeds_final 20 --save_scores --save_weights ${FLAGS[$m]} $DATEFLAG
  done ;;
stacks)
  for m in "${MODELS[@]}"; do
    run "lookup_$m" src/run_lookup.py --model "${HF[$m]}" --tag "$m" --step "${STEP[$m]}" --depth 3 --seeds 3 ${FLAGS[$m]} $DATEFLAG
  done ;;
probe)
  for m in "${MODELS[@]}"; do run "probe_$m" src/probe_compare.py --model "${HF[$m]}" --tag "$m" ${FLAGS[$m]} $DATEFLAG; done ;;
controls)
  for m in "${MODELS[@]}"; do
    run "arms_${m}_d3" src/run_arms.py --model "${HF[$m]}" --tag "$m" --depth 3 --seeds 3 --out_suffix _d3 ${FLAGS[$m]} $DATEFLAG
  done ;;
rotation)
  for m in llama3b gemma9b; do run "estimator_check_$m" src/estimator_check.py --model "${HF[$m]}" --tag "$m" ${FLAGS[$m]} $DATEFLAG; done ;;
klar)
  K="--langs en ar nl ru zh --step 2 --depth 3 --rank_n 250 --bs 8 --apply last --save_preds --no_control"
  run external_qwen3_8b_klar   src/run_rosh_external.py --model Qwen/Qwen3-8B --tag qwen3_8b --data_name klar $K
  run external_llama31_8b_klar src/run_rosh_external.py --model meta-llama/Llama-3.1-8B --tag llama31_8b --data_name klar $K
  run external_aya_8b_klar     src/run_rosh_external.py --model CohereLabs/aya-expanse-8b --tag aya_8b --data_name klar $K ;;
*) echo "unknown step $what"; exit 1 ;;
esac

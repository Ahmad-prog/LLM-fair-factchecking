#!/usr/bin/env bash
# The two baselines taken from ORBIT (ORBIT itself, and translation with NLLB-200-distilled-600M), on the
# external benchmarks KLAR and mParaRel, with the same data loader, split and scorer as the RoSh runs there
# (scripts/run_external.sh, section 4 of the README). Needs the LSI clone set up as in section 4.
#   GPU=0 bash scripts/run_ext_baselines.sh orbit    # ORBIT, one layer + one lambda per model (and variants)
#   GPU=0 bash scripts/run_ext_baselines.sh pivot    # NLLB translation of each prompt, then the untouched model
#   bash scripts/run_ext_baselines.sh table          # RoSh vs ORBIT vs NLLB, with and without Arabic (CPU)
# The paper reports KLAR x Qwen3-8B, Llama-3.1-8B, Aya-8B without Arabic (Section 5.4; the table: src/paper/klar_bootstrap.py
# and src/paper/appendix_tables.py). mParaRel x Aya-8B and the 'table' mode belong to an earlier version.
source "$(dirname "$0")/common.sh"
what=${1:-}
CONF=("qwen3_8b Qwen/Qwen3-8B klar" "llama31_8b meta-llama/Llama-3.1-8B klar"
      "aya_8b CohereLabs/aya-expanse-8b klar" "aya_8b CohereLabs/aya-expanse-8b mpararel")
run() {   # run <method>
  for c in "${CONF[@]}"; do
    set -- $1 $c
    local method=$1 tag=$2 model=$3 data=$4
    [ -f "results/ext_${method}_${data}_${tag}.json" ] && grep -q '"done": true' "results/ext_${method}_${data}_${tag}.json" && continue
    echo "$(date +%H:%M) $method $data $tag"
    CUDA_VISIBLE_DEVICES=$GPU $PY -u src/run_ext_baselines.py --method "$method" --model "$model" --tag "$tag" \
        --data_name "$data" > "logs/ext_${method}_${data}_${tag}.log" 2>&1 || echo "$method $data $tag failed, see logs"
  done
}
case "$what" in
  orbit) run orbit ;;
  pivot) run nllb ;;
  table) $PY src/tables/ext_benchmarks.py ;;
  *) echo "usage: GPU=<id> bash scripts/run_ext_baselines.sh orbit|pivot|table"; exit 1 ;;
esac

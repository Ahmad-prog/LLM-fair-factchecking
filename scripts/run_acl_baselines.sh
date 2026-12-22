#!/usr/bin/env bash
# The two baselines taken from ORBIT, and the six-language tables (section 7 of the README).
#   GPU=0 bash scripts/run_acl_baselines.sh orbit    # ORBIT on the paper's split, one layer + one lambda per model
#   GPU=0 bash scripts/run_acl_baselines.sh pivot    # NLLB-200-distilled-600M translation, then the English prompt
#   bash scripts/run_acl_baselines.sh tables         # six-language numbers (CPU, seconds)
#   bash scripts/run_acl_baselines.sh boot           # paired bootstrap intervals (CPU, about a minute)
# Same models, flags and held-out half as the main run (scripts/common.sh). Models: ONLY="llama3b mistral7b" ...
source "$(dirname "$0")/common.sh"
what=${1:-}

case "$what" in
  orbit)
    for m in "${MODELS[@]}"; do
      [ -f "results/orbit_$m.json" ] && grep -q '"done": true' "results/orbit_$m.json" && continue
      echo "ORBIT $m"
      CUDA_VISIBLE_DEVICES=$GPU $PY src/run_orbit.py --model "${HF[$m]}" --tag "$m" --step "${STEP[$m]}" \
        --save_scores ${FLAGS[$m]} > "logs/orbit_$m.log" 2>&1 || echo "ORBIT $m failed, see logs/orbit_$m.log"
    done ;;
  pivot)
    # needs data/bm8_parallel.json (section 1); if results/scores_rs0_<m>.npz (section 6) exists, orig is checked against it
    [ -f data/bm8_backtr600.json ] || CUDA_VISIBLE_DEVICES=$GPU $PY src/nllb600_translate.py > logs/nllb600_translate.log 2>&1
    for m in "${MODELS[@]}"; do
      [ -f "results/rb_scores_nllb600_$m.json" ] && continue
      echo "pivot $m"
      CUDA_VISIBLE_DEVICES=$GPU $PY src/rb_score_bt.py --model "${HF[$m]}" --tag "nllb600_$m" --rs_tag "$m" \
        --modes orig,tt --bt data/bm8_backtr600.json ${FLAGS[$m]} > "logs/pivot_$m.log" 2>&1 \
        || echo "pivot $m failed, see logs/pivot_$m.log"
    done ;;
  tables)
    $PY src/tables/six_languages.py --results results --out results/six_languages.json
    echo; echo "same script with Arabic, the seven languages of Table 1 (checks it):"
    $PY src/tables/six_languages.py --results results --langs pt,pl,de,ar,zh,ru,tr | head -5 ;;
  boot)
    # needs results/scores_rs0_<m>.npz (section 6), orbit_scores_<m>.npz (orbit) and rb_scores_nllb600_<m>.npz (pivot)
    OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} $PY src/tables/boot_six.py --B 10000 --out results/boot_six.json ;;
  *) echo "usage: GPU=<id> bash scripts/run_acl_baselines.sh orbit|pivot|tables|boot"; exit 1 ;;
esac

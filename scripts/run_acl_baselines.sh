#!/usr/bin/env bash
# The two baselines (ORBIT and translation with NLLB) on the paper's split, and the two further ORBIT settings of
# Section 5.2. Same models, flags and held-out half as the main run (scripts/common.sh). Models: ONLY="llama3b ..."
#   GPU=0 bash scripts/run_acl_baselines.sh orbit          # ORBIT per model (Table 1): one layer + one strength per model
#   GPU=0 bash scripts/run_acl_baselines.sh orbit_perlang  # ORBIT per language (Section 5.2), resumes the orbit run
#   GPU=0 bash scripts/run_acl_baselines.sh orbit_grid     # ORBIT within its own grid, strength <= 0.5 (Section 5.2)
#   GPU=0 bash scripts/run_acl_baselines.sh pivot          # NLLB-200-distilled-600M into English, then the English prompt
# Then bash scripts/make_paper.sh rebuilds every table and number from the results (CPU).
# Llama-3.2-3B and Mistral-Small-24B write today's date into the prompt: DATE=21_Dec_2026 pins it (passed as
# --date_string); a resumed run needs the date of the run it resumes (paper_results/README.md lists the days).
source "$(dirname "$0")/common.sh"
what=${1:-}
DATEFLAG=${DATE:+--date_string $DATE}

case "$what" in
  orbit)
    for m in "${MODELS[@]}"; do
      [ -f "results/orbit_$m.json" ] && grep -q '"done": true' "results/orbit_$m.json" && continue
      echo "ORBIT $m"
      CUDA_VISIBLE_DEVICES=$GPU $PY src/run_orbit.py --model "${HF[$m]}" --tag "$m" --step "${STEP[$m]}" \
        --save_scores ${FLAGS[$m]} $DATEFLAG > "logs/orbit_$m.log" 2>&1 || echo "ORBIT $m failed, see logs/orbit_$m.log"
    done ;;
  orbit_perlang|orbit_grid)
    # both resume the search scores of the orbit run (copied to results/orbit_<m>_<suffix>.json first)
    if [ "$what" = orbit_perlang ]; then suf=perlang; flag=--perlang_full; else suf=gridnoar; flag=--grid_noar; fi
    for m in "${MODELS[@]}"; do
      out="results/orbit_${m}_${suf}.json"
      [ -f "$out" ] && grep -q '"done": true' "$out" && grep -q "orbit_${suf/gridnoar/grid_noar}" "$out" && continue
      [ -f "results/orbit_$m.json" ] || { echo "run 'orbit' for $m first"; continue; }
      [ -f "$out" ] || cp "results/orbit_$m.json" "$out"
      echo "ORBIT $suf $m"
      CUDA_VISIBLE_DEVICES=$GPU $PY src/run_orbit.py --model "${HF[$m]}" --tag "${m}_${suf}" --step "${STEP[$m]}" \
        --save_scores --resume $flag ${FLAGS[$m]} $DATEFLAG > "logs/orbit_${m}_${suf}.log" 2>&1 \
        || echo "ORBIT $suf $m failed, see logs/orbit_${m}_${suf}.log"
    done ;;
  pivot)
    # needs data/bm8_parallel.json (README, Dataset)
    [ -f data/bm8_backtr600.json ] || CUDA_VISIBLE_DEVICES=$GPU $PY src/nllb600_translate.py > logs/nllb600_translate.log 2>&1
    for m in "${MODELS[@]}"; do
      [ -f "results/rb_scores_nllb600_$m.json" ] && continue
      echo "pivot $m"
      CUDA_VISIBLE_DEVICES=$GPU $PY src/rb_score_bt.py --model "${HF[$m]}" --tag "nllb600_$m" --rs_tag "$m" \
        --modes orig,tt --bt data/bm8_backtr600.json ${FLAGS[$m]} $DATEFLAG > "logs/pivot_$m.log" 2>&1 \
        || echo "pivot $m failed, see logs/pivot_$m.log"
    done ;;
  *) echo "usage: GPU=<id> [DATE=21_Dec_2026] bash scripts/run_acl_baselines.sh orbit|orbit_perlang|orbit_grid|pivot"; exit 1 ;;
esac

#!/usr/bin/env bash
# Further experiments: real fact-checked claims (not in this paper), the re-run with per-claim scores and three
# splits (split 0 gives the paper's RoSh numbers; splits 1 and 2 are not reported), the split-overlap check and every
# control at three layers (Section 5.3). scripts/run_paper.sh runs exactly the paper's steps.
#
#   GPU=0 bash scripts/run_revision.sh factcheck     # fact-checked claims: data, 8 models, bootstrap, diagnostics
#   GPU=0 bash scripts/run_revision.sh rerun         # split 0 (8 models; the paper's RoSh runs) + splits 1, 2 (6 models)
#   GPU=0 bash scripts/run_revision.sh analyse       # split summaries, overlap check, activation figure (needs rerun)
#   GPU=0 bash scripts/run_revision.sh arms3         # controls at three layers (needs results/lookup_<m>.json)
#   ONLY="llama3b gemma9b" restricts the model loop, as in run_main.sh.
source "$(dirname "$0")/common.sh"
what=${1:?factcheck | rerun | analyse | arms3}

lookup_fc() {   # <tag prefix> <data> <model>
  CUDA_VISIBLE_DEVICES=$GPU $PY -u src/run_lookup_fc.py --model "${HF[$3]}" --tag "$1_$3" --data "$2" \
      --save_scores --step "${STEP[$3]}" --depth 3 --seeds 3 ${FLAGS[$3]} > "logs/lookup_$1_$3.log" 2>&1
}

case $what in
factcheck)
  # 1. data: Google Fact Check Tools API (needs FACTCHECK_API_KEY), whitelist filter, NLLB translation
  [ -f data/factcheck_corpus.json ] || $PY src/fetch_factcheck.py || exit 1
  [ -f data/factcheck_corpus_big.json ] || $PY src/fetch_factcheck_big.py || exit 1
  [ -f data/fc_clean_multi.json ] || CUDA_VISIBLE_DEVICES=$GPU $PY src/build_fc_clean.py || exit 1
  # 2. the whole procedure on the 570 claims, every model
  for m in "${MODELS[@]}"; do lookup_fc fc data/fc_clean_multi.json "$m" || exit 1; done
  $PY src/boot_fc.py; $PY src/boot_cmp.py                 # gap / gain with 95% intervals
  # 3. four explanations of the fact-checked results (Llama-3B, Mistral-7B, Gemma-9B)
  $PY src/make_bmsub.py                                   # size: 570 BMLAMA claims, same five languages
  for m in llama3b mistral7b; do lookup_fc bmsub data/bm_sub570_5l.json "$m" || exit 1; done
  CUDA_VISIBLE_DEVICES=$GPU $PY src/retranslate_aya.py --bs 16 || exit 1   # translation: Aya round trip
  lookup_fc fcaya data/fc_aya_multi.json llama3b || exit 1
  for m in llama3b mistral7b gemma9b; do                  # fitting data: BMLAMA maps on fact-check claims
    CUDA_VISIBLE_DEVICES=$GPU $PY -u src/eval_transfer.py --model "${HF[$m]}" --tag "$m" \
        --recipe "results/lookup_rs0_$m.npz" ${FLAGS[$m]} > "logs/transfer_$m.log" 2>&1 || exit 1
  done                                                    # (needs the split-0 re-run weights: run "rerun" first)
  $PY src/build_fc_aux.py                                 # the further 2,172 translated fact-checked claims
  CUDA_VISIBLE_DEVICES=$GPU $PY -u src/run_lookup_aux.py --model "${HF[llama3b]}" --tag fcaux_llama3b \n      --data data/fc_clean_multi.json --aux_data data/fc_aux_parallel.json --save_scores \n      --step "${STEP[llama3b]}" --depth 3 --seeds 3 ${FLAGS[llama3b]} > logs/lookup_fcaux_llama3b.log 2>&1 || exit 1
  $PY src/fit_vs_heldout.py                               # gain on the fit half vs the held-out half
  ;;
rerun)
  # split 0 is the paper's split (weights saved for the figure and the transfer check); splits 1 and 2
  # on the six models up to 32B. 20 scrambled controls at depth 3, per-claim scores and argmax codes saved.
  for s in 0 1 2; do
    for m in "${MODELS[@]}"; do
      if [ "$s" != 0 ] && { [ "$m" = llama70b ] || [ "$m" = deepseek67b ]; }; then continue; fi
      w=""; [ "$s" = 0 ] && w="--save_weights"
      CUDA_VISIBLE_DEVICES=$GPU $PY -u src/run_lookup_rs.py --model "${HF[$m]}" --tag "rs${s}_$m" \
          --split_seed "$s" --step "${STEP[$m]}" --depth 3 --seeds 3 --ctrl_seeds_final 20 --save_scores $w \
          ${FLAGS[$m]} > "logs/lookup_rs${s}_$m.log" 2>&1 || exit 1
    done
  done
  ;;
analyse)
  $PY src/analyze_rs.py                                   # intervals, Holm, splits, 20 controls, argmax
  $PY src/export_rs.py                                    # results/rs_summary.json
  $PY src/leak_check.py                                   # overlap between the halves (appendix overlap table)
  CUDA_VISIBLE_DEVICES=$GPU $PY -u src/fig_capture.py     # results/fig_real_rs0_llama3b.npz
  ;;
arms3)
  for m in "${MODELS[@]}"; do
    CUDA_VISIBLE_DEVICES=$GPU $PY -u src/run_arms.py --model "${HF[$m]}" --tag "$m" --depth 3 --seeds 3 \
        --out_suffix _d3 ${FLAGS[$m]} > "logs/arms_${m}_d3.log" 2>&1 || exit 1
  done
  ;;
*) echo "unknown: $what"; exit 1 ;;
esac
echo "$(date +%H:%M) $what done"

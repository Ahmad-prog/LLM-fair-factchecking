#!/usr/bin/env bash
# External benchmarks: RoSh on the two benchmarks of latent-space intervention (LSI), scored
# with LSI's own data loader and metric code. The paper reports KLAR without Arabic (Section 5.4), from the runs of
# scripts/run_paper.sh klar (the same settings plus --save_preds --no_control); mParaRel and the translation-system
# runs below belong to an earlier version. Needs the LSI clone set up as in the README
# (baselines/LSI, with lsi.patch applied and data/klar, data/mpararel* staged).
#
# Settings for every run: languages en ar nl ru zh, step 2, depth 3, 3 scrambled-control
# repeats, 250 inner-fold items to rank layers, batch 8, correction at the answer position
# (--apply last). LSI's loader is called with its own seed=42; our split is RandomState(0).
source "$(dirname "$0")/common.sh"
COMMON="--langs en ar nl ru zh --step 2 --depth 3 --seeds 3 --rank_n 250 --bs 8 --apply last"
go() {   # go <tag> <hf model> <data_name> [script]
  local script=${4:-src/run_rosh_external.py}
  echo "$(date +%H:%M) $1 $3" | tee -a logs/external.log
  CUDA_VISIBLE_DEVICES=$GPU $PY -u "$script" --model "$2" --tag "$1" --data_name "$3" $COMMON \
      > "logs/external_$1_$3.log" 2>&1 || exit 1
}
# KLAR, the three models LSI reports
go qwen3_8b   Qwen/Qwen3-8B              klar
go llama31_8b meta-llama/Llama-3.1-8B    klar
go aya_8b     CohereLabs/aya-expanse-8b  klar
# mParaRel: LSI reports Aya only (not in this paper)
go aya_8b     CohereLabs/aya-expanse-8b  mpararel
# Translation systems (not in this paper): Qwen3-8B on mParaRel split by MT system, with per-claim
# predictions so the English-correct subset can be scored
for mt in google bing opus m2m100 mbart50; do
  echo "$(date +%H:%M) qwen3_8b mpararel_$mt (English-correct)" | tee -a logs/external.log
  CUDA_VISIBLE_DEVICES=$GPU $PY -u src/run_rosh_mt_encorrect.py --model Qwen/Qwen3-8B \
      --tag "qwen3_8b_${mt}_encorrect" --data_name "mpararel_$mt" --no_rank $COMMON \
      > "logs/external_mt_$mt.log" 2>&1 || exit 1
done
$PY src/tables/summarize_mt_encorrect.py results

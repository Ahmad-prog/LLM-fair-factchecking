#!/usr/bin/env bash
# OPTIONAL. Our reproduction of the LSI baseline on KLAR (multiple choice). The paper's LSI
# numbers are the ones LSI reports; this script only lets you check them.
#
# LSI's correction strength alpha: its code defaults to 0.3, its paper (Appendix B) states
# 0.6, so both are run. Layers are those of LSI's released autoencoders (one per model):
# Qwen3-8B layer 28, Aya-8B layer 20, Llama-3.1-8B layer 20. Other settings follow LSI's own
# scripts/subspace/*.sh: per_relation false, n_components 1, pivot mean, embed_target prompt,
# hidden_dim 256, input_dim 4096, pooling mean.
#
# Needs the LSI clone at baselines/LSI (see README) with its autoencoders in baselines/LSI/aes/.
source "$(dirname "$0")/common.sh"
cd baselines/LSI || exit 1
export PYTHONPATH="$PWD"
go() {  # go <tag> <hf model> <layer> <autoencoder file> <alpha>
  local tag=$1 model=$2 layer=$3 ae=$4 alpha=$5
  local COMMON=(--model_name_or_path "$model" --data_dir ./data --data_name klar
                --languages ar en nl ru zh --layer "$layer" --embed_target prompt
                --pivot_lang mean --per_relation false --n_components 1 --hidden_dim 256
                --input_dim 4096 --pooling mean --ae_model_path "$PWD/aes/$ae"
                --persistent_dir "./runs_a${alpha}" --output_dir "./runs_a${alpha}")
  CUDA_VISIBLE_DEVICES=$GPU $PY -u experiments/factual_inconsistency_subspace.py "${COMMON[@]}" \
      --mode multiple_choice --subspace_method pca --latent true --batch_size 128 --max_length 128 \
      > "../../logs/lsi_${tag}_a${alpha}_subspace.log" 2>&1
  for meth in identity random pca mean_shift; do
    local lat=true; [ "$meth" = identity ] && lat=false
    CUDA_VISIBLE_DEVICES=$GPU $PY -u experiments/factual_inconsistency_debias.py "${COMMON[@]}" \
        --mode multiple_choice --subspace_method "$meth" --latent "$lat" --alpha "$alpha" \
        --batch_size 8 > "../../logs/lsi_${tag}_${meth}_a${alpha}.log" 2>&1
  done
}
for a in 0.3 0.6; do
  go qwen3_8b  Qwen/Qwen3-8B             28 qwen3-8b_layer28.pth       $a
  go aya_8b    CohereLabs/aya-expanse-8b 20 aya-expanse-8b_layer20.pth $a
  go llama31_8b meta-llama/Llama-3.1-8B  20 llama-3.1-8b_layer20.pth   $a
done
cd ../..
# collect_lsi.py reads baselines/LSI/runs/results; point it at one alpha at a time
for a in 0.3 0.6; do
  echo "== alpha $a"; ln -sfn "runs_a${a}" baselines/LSI/runs && $PY src/collect_lsi.py
done

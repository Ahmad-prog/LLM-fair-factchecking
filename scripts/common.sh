# Shared by the run_*.sh scripts. Source it; do not run it.
# Runs from the repository root; results/ and logs/ are created there.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p results logs
PY=${PYTHON:-python}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
GPU=${GPU:-0}

# Per-model flags used for every run in the paper (see configs/models.tsv).
# step 2 for models up to 46 layers, 3 for the 64-95-layer models.
declare -A HF FLAGS STEP
HF[llama3b]=unsloth/Llama-3.2-3B-Instruct;            FLAGS[llama3b]="--bs 32";                          STEP[llama3b]=2
HF[mistral7b]=unsloth/mistral-7b-instruct-v0.3;       FLAGS[mistral7b]="--bs 24";                        STEP[mistral7b]=2
HF[gemma9b]=unsloth/gemma-2-9b-it;                    FLAGS[gemma9b]="--bs 16 --dtype bfloat16";         STEP[gemma9b]=2
HF[mistral24b]=unsloth/Mistral-Small-24B-Instruct-2501; FLAGS[mistral24b]="--bs 8";                      STEP[mistral24b]=2
HF[gemma27b]=unsloth/gemma-2-27b-it;                  FLAGS[gemma27b]="--bs 8 --dtype bfloat16";         STEP[gemma27b]=2
HF[qwen32b]=Qwen/Qwen2.5-32B-Instruct;                FLAGS[qwen32b]="--bs 8";                           STEP[qwen32b]=3
HF[llama70b]=unsloth/Llama-3.3-70B-Instruct-bnb-4bit; FLAGS[llama70b]="--bs 8";                          STEP[llama70b]=3
HF[deepseek67b]=deepseek-ai/deepseek-llm-67b-chat;    FLAGS[deepseek67b]="--bs 8 --load_4bit";           STEP[deepseek67b]=3
MODELS=(llama3b mistral7b gemma9b mistral24b gemma27b qwen32b llama70b deepseek67b)
if [ -n "$ONLY" ]; then read -r -a MODELS <<< "$ONLY"; fi   # e.g. ONLY="llama3b gemma9b"

#!/bin/bash
# Single editing on CounterFact+ (Table: ROME / R-ROME and their STEAM variants).
# Usage: bash scripts/run_single_editing.sh [GPU] [TRIAL]
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=${1:-0}
TRIAL=${2:-1}
LAMBDA=5.0          # weight of the alignment loss
KNOWLEDGE_CNT=64    # max. number of semantic anchors per edit
ALIGN_START=13      # alignment layers: hidden states [ALIGN_START, ALIGN_END)
ALIGN_END=18

MODELS=("EleutherAI/gpt-j-6B" "meta-llama/Meta-Llama-3-8B" "Qwen/Qwen2-7B")
HPARAMS=("gpt-j-6b.json" "meta-llama_Llama-3-8B.json" "Qwen_Qwen2-7B.json")
METHODS=("ROME" "STEAM_ROME" "R-ROME" "STEAM_R_ROME")

for i in "${!MODELS[@]}"; do
  for method in "${METHODS[@]}"; do
    python evaluate.py \
      --alg_name "${method}" \
      --model_name "${MODELS[$i]}" \
      --hparams_fname "${HPARAMS[$i]}" \
      --ds_name cf-plus \
      --num_edits 1 \
      --device "${GPU}" \
      --trial "${TRIAL}" \
      --lambda_weight "${LAMBDA}" \
      --knowledge_cnt "${KNOWLEDGE_CNT}" \
      --alignment_start "${ALIGN_START}" \
      --alignment_end "${ALIGN_END}"
  done
done

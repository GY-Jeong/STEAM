#!/bin/bash
# Batch editing on CounterFact+ with GPT-J (PMET vs. STEAM_PMET).
# Usage: bash scripts/run_batch_editing.sh [GPU] [TRIAL]
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=${1:-0}
TRIAL=${2:-1}
BATCH_SIZES=(1 10 100 816)   # 816 = all GPT-J edits

for num_edits in "${BATCH_SIZES[@]}"; do
  for method in PMET STEAM_PMET; do
    python evaluate.py \
      --alg_name "${method}" \
      --model_name EleutherAI/gpt-j-6B \
      --hparams_fname gpt-j-6b.json \
      --ds_name cf-plus \
      --num_edits "${num_edits}" \
      --device "${GPU}" \
      --trial "${TRIAL}" \
      --lambda_weight 5.0 \
      --knowledge_cnt 64 \
      --alignment_start 13 \
      --alignment_end 18
  done
done

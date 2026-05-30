#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

CONFIG=${CONFIG:-configs/msmu_qgeo_7b.yaml}

python -m geotok_bias.scripts.run_train_eval \
  --config "${CONFIG}" \
  --stage all \
  --gpus "${CUDA_VISIBLE_DEVICES}" \
  --openai_key "${OPENAI_API_KEY:-}"

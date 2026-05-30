#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

CONFIG=${CONFIG:-configs/msmu_qgeo_7b.yaml}
CHECKPOINT=${CHECKPOINT:-outputs/msmu_qgeo_7b}

python -m geotok_bias.scripts.run_train_eval \
  --config "${CONFIG}" \
  --stage generate \
  --checkpoint "${CHECKPOINT}" \
  --gpus "${CUDA_VISIBLE_DEVICES}"

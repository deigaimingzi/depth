# geotok_bias

Single-image MSMU -> MSMU-Bench experiment for:

```text
Qwen2.5-VL-7B-Instruct
+ LoRA
+ Q-Geo-XYZ Adapter
+ correct VGGT xyz/conf
```

The project injects VGGT `xyz/conf` as token-token geometry bias after the Qwen2.5-VL visual encoder:

```text
Attention = Softmax(QK^T + B_xyz) V
```

It does not feed xyz/depth as an extra image.

## What you need to fill

Edit `configs/msmu_qgeo_7b.yaml` before running:

- `model.base_model`: local Qwen2.5-VL-7B-Instruct path or HF id.
- `data.dataset_root`: local MSMU dataset root.
- `data.xyz_h5_glob_train`: VGGT train H5 glob.
- `data.xyz_h5_glob_test`: VGGT test H5 glob.
- `eval.sdvlm_eval_dir`: directory that contains SD-VLM `llm_generate.py` and `evaluate_final.py`.

The expected H5 layout is:

```text
/items/{idx:06d}/xyz   [H, W, 3]
/items/{idx:06d}/conf  [H, W]
```

where `idx` aligns with the MSMU row index, unless you set `data.row_idx_key`.

## Install

```bash
pip install -e .
```

## Sanity check

Run this first. It verifies dataset loading, H5 lookup, Qwen image grid, xyz resize, and optionally a forward pass.

```bash
python -m geotok_bias.scripts.debug_one_batch --config configs/msmu_qgeo_7b.yaml
```

With a usable model environment, add:

```bash
python -m geotok_bias.scripts.debug_one_batch --config configs/msmu_qgeo_7b.yaml --forward
```

You want to see shapes like:

```text
image_grid_thw: [[1, 64, 64]]
spatial_merge_size: 2
xyz_tokens: [1, 1024, 3]
conf_tokens: [1, 1024]
```

## Train 100 steps first

```bash
python -m geotok_bias.scripts.run_train_eval \
  --config configs/msmu_qgeo_7b.yaml \
  --stage train \
  --gpus 0,1,2,3,4,5
```

For a smoke run, set `train.max_steps: 100` in the config.

## Generate predictions

```bash
python -m geotok_bias.scripts.run_train_eval \
  --config configs/msmu_qgeo_7b.yaml \
  --stage generate \
  --gpus 0
```

## Official SD-VLM evaluation

Set `OPENAI_API_KEY`, then:

```bash
python -m geotok_bias.scripts.run_train_eval \
  --config configs/msmu_qgeo_7b.yaml \
  --stage official_eval \
  --gpus 0
```

## One command

```bash
bash scripts/run_msmu_qgeo_all.sh
```

## Notes

- The training script saves LoRA weights and `qgeo_adapter.pt` separately.
- The generation script loads the base Qwen model from the config, then restores LoRA and Q-Geo weights from the checkpoint directory.
- `configs/msmu_qgeo_7b.yaml` keeps paths as placeholders because this machine does not have your training environment or data mounted.

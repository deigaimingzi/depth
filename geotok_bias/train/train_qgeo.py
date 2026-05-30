import os
import shutil

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, get_cosine_schedule_with_warmup

from geotok_bias.data.h5_xyz_reader import H5XYZReader
from geotok_bias.data.msmu_collator import MSMUQGeoCollator
from geotok_bias.data.msmu_dataset import MSMUDataset
from geotok_bias.models.lora_utils import add_lora, freeze_base_except_qgeo_and_lora
from geotok_bias.models.qwen25vl_geowrap import (
    get_geo_visual_wrapper,
    install_geo_visual_wrapper,
    save_qgeo_adapter,
)
from geotok_bias.utils import load_config, seed_everything


def _torch_dtype(cfg: dict):
    return torch.bfloat16 if cfg["model"].get("bf16", True) else torch.float16


def _set_tokenizer_padding(processor) -> None:
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "right"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token


def _save_checkpoint(accelerator: Accelerator, model, processor, output_dir: str, config_path: str) -> None:
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        return

    os.makedirs(output_dir, exist_ok=True)
    raw_model = accelerator.unwrap_model(model)
    raw_model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    save_qgeo_adapter(raw_model, output_dir)
    shutil.copyfile(config_path, os.path.join(output_dir, "training_config.yaml"))
    print(f"[save] checkpoint saved to {output_dir}")


def _get_wrapper(model):
    return get_geo_visual_wrapper(model)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["train"]["seed"]))

    accelerator = Accelerator(
        gradient_accumulation_steps=int(cfg["train"]["gradient_accumulation_steps"]),
        mixed_precision="bf16" if cfg["model"].get("bf16", True) else "no",
    )

    model_path = cfg["model"]["base_model"]
    processor = AutoProcessor.from_pretrained(
        model_path,
        min_pixels=int(cfg["data"]["min_pixels"]),
        max_pixels=int(cfg["data"]["max_pixels"]),
        trust_remote_code=bool(cfg["model"].get("trust_remote_code", True)),
    )
    _set_tokenizer_padding(processor)

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=_torch_dtype(cfg),
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["model"].get("trust_remote_code", True)),
    )
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    if cfg["model"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()

    install_geo_visual_wrapper(
        model,
        num_heads=int(cfg["qgeo"]["num_heads"]),
        mlp_ratio=float(cfg["qgeo"].get("mlp_ratio", 2.0)),
        num_layers=int(cfg["qgeo"].get("num_layers", 1)),
        init_lambda=float(cfg["qgeo"].get("init_lambda", 0.0)),
        use_conf_bias=bool(cfg["qgeo"].get("use_conf_bias", True)),
    )

    if cfg["model"].get("freeze_vision", True):
        wrapper = get_geo_visual_wrapper(model)
        for _, param in wrapper.visual.named_parameters():
            param.requires_grad = False

    if cfg["lora"].get("enabled", True):
        model = add_lora(model, cfg["lora"])

    freeze_base_except_qgeo_and_lora(model)

    if accelerator.is_main_process:
        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()
        for name, param in model.named_parameters():
            if param.requires_grad:
                print("[trainable]", name, tuple(param.shape))

    train_set = MSMUDataset(
        dataset_root=cfg["data"]["dataset_root"],
        split=cfg["data"]["train_split"],
        image_root=cfg["data"].get("image_root"),
        row_idx_key=cfg["data"].get("row_idx_key"),
    )
    xyz_reader = H5XYZReader(cfg["data"]["xyz_h5_glob_train"])

    spatial_merge_size = getattr(model.config.vision_config, "spatial_merge_size", 2)
    collator = MSMUQGeoCollator(
        processor=processor,
        xyz_reader=xyz_reader,
        spatial_merge_size=int(spatial_merge_size),
        max_pixels=int(cfg["data"]["max_pixels"]),
        min_pixels=int(cfg["data"]["min_pixels"]),
        max_seq_length=cfg["data"].get("max_seq_length"),
        normalize_xyz=bool(cfg["qgeo"].get("normalize_xyz", True)),
        mask_user_tokens=bool(cfg["data"].get("mask_user_tokens", True)),
        train=True,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=int(cfg["train"]["per_device_train_batch_size"]),
        shuffle=True,
        num_workers=int(cfg["train"]["dataloader_num_workers"]),
        collate_fn=collator,
        pin_memory=True,
    )

    qgeo_params = []
    lora_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "qgeo_adapter" in name:
            qgeo_params.append(param)
        else:
            lora_params.append(param)

    if not qgeo_params:
        raise RuntimeError("No qgeo_adapter trainable parameters found")
    if cfg["lora"].get("enabled", True) and not lora_params:
        raise RuntimeError("LoRA is enabled but no LoRA trainable parameters were found")

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": float(cfg["train"]["learning_rate_lora"])},
            {"params": qgeo_params, "lr": float(cfg["train"]["learning_rate_qgeo"])},
        ],
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    grad_accum = int(cfg["train"]["gradient_accumulation_steps"])
    updates_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    configured_max_steps = int(cfg["train"].get("max_steps", -1))
    if configured_max_steps > 0:
        total_steps = configured_max_steps
    else:
        total_steps = updates_per_epoch * int(cfg["train"]["num_train_epochs"])
    warmup_steps = int(total_steps * float(cfg["train"]["warmup_ratio"]))

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    model, optimizer, train_loader, scheduler = accelerator.prepare(model, optimizer, train_loader, scheduler)

    out_dir = cfg["train"]["output_dir"]
    save_steps = int(cfg["train"]["save_steps"])
    logging_steps = int(cfg["train"]["logging_steps"])
    global_step = 0
    model.train()

    for epoch in range(int(cfg["train"]["num_train_epochs"])):
        progress = tqdm(train_loader, disable=not accelerator.is_main_process)
        for batch in progress:
            batch.pop("sample_meta", None)
            xyz_tokens = batch.pop("xyz_tokens")
            conf_tokens = batch.pop("conf_tokens")
            valid_mask = batch.pop("geo_valid_mask")

            raw_model = accelerator.unwrap_model(model)
            wrapper = _get_wrapper(raw_model)
            wrapper.set_geometry(xyz_tokens=xyz_tokens, conf_tokens=conf_tokens, valid_mask=valid_mask)

            with accelerator.accumulate(model):
                try:
                    outputs = model(**batch)
                    loss = outputs.loss
                    accelerator.backward(loss)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                finally:
                    wrapper.clear_geometry()

            if accelerator.sync_gradients:
                global_step += 1

            if accelerator.is_main_process and (global_step == 1 or global_step % logging_steps == 0):
                progress.set_description(f"epoch={epoch} step={global_step}/{total_steps} loss={loss.item():.4f}")

            if global_step > 0 and save_steps > 0 and global_step % save_steps == 0:
                _save_checkpoint(
                    accelerator,
                    model,
                    processor,
                    os.path.join(out_dir, f"checkpoint-{global_step}"),
                    args.config,
                )

            if configured_max_steps > 0 and global_step >= configured_max_steps:
                break

        if configured_max_steps > 0 and global_step >= configured_max_steps:
            break

    _save_checkpoint(accelerator, model, processor, out_dir, args.config)


if __name__ == "__main__":
    main()

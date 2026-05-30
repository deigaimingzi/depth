import json
import os

import torch
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from geotok_bias.data.h5_xyz_reader import H5XYZReader
from geotok_bias.data.msmu_collator import MSMUQGeoCollator
from geotok_bias.data.msmu_dataset import MSMUDataset
from geotok_bias.models.qwen25vl_geowrap import (
    get_geo_visual_wrapper,
    install_geo_visual_wrapper,
    load_qgeo_adapter,
)
from geotok_bias.utils import load_config


def _torch_dtype(cfg: dict):
    return torch.bfloat16 if cfg["model"].get("bf16", True) else torch.float16


def _model_input_device(model) -> torch.device:
    if hasattr(model, "device"):
        return torch.device(model.device)
    for param in model.parameters():
        if not param.is_meta:
            return param.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_device(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _load_processor(cfg: dict, checkpoint: str):
    source = checkpoint if os.path.exists(os.path.join(checkpoint, "preprocessor_config.json")) else cfg["model"]["base_model"]
    processor = AutoProcessor.from_pretrained(
        source,
        min_pixels=int(cfg["data"]["min_pixels"]),
        max_pixels=int(cfg["data"]["max_pixels"]),
        trust_remote_code=bool(cfg["model"].get("trust_remote_code", True)),
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "right"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return processor


def _load_model(cfg: dict, checkpoint: str):
    has_lora = os.path.exists(os.path.join(checkpoint, "adapter_config.json"))
    load_source = cfg["model"]["base_model"] if has_lora else checkpoint

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        load_source,
        torch_dtype=_torch_dtype(cfg),
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
        device_map="auto",
        trust_remote_code=bool(cfg["model"].get("trust_remote_code", True)),
    )

    install_geo_visual_wrapper(
        model,
        num_heads=int(cfg["qgeo"]["num_heads"]),
        mlp_ratio=float(cfg["qgeo"].get("mlp_ratio", 2.0)),
        num_layers=int(cfg["qgeo"].get("num_layers", 1)),
        init_lambda=float(cfg["qgeo"].get("init_lambda", 0.0)),
        use_conf_bias=bool(cfg["qgeo"].get("use_conf_bias", True)),
    )

    if has_lora:
        model = PeftModel.from_pretrained(model, checkpoint)

    loaded_qgeo = load_qgeo_adapter(model, checkpoint, strict=True)
    if not loaded_qgeo:
        raise FileNotFoundError(f"Missing qgeo_adapter.pt in checkpoint: {checkpoint}")

    return model.eval()


@torch.no_grad()
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    processor = _load_processor(cfg, args.checkpoint)
    model = _load_model(cfg, args.checkpoint)
    wrapper = get_geo_visual_wrapper(model)
    device = _model_input_device(model)

    eval_limit = args.limit if args.limit is not None else cfg["eval"].get("limit")
    test_set = MSMUDataset(
        dataset_root=cfg["data"]["dataset_root"],
        split=cfg["data"]["test_split"],
        image_root=cfg["data"].get("image_root"),
        row_idx_key=cfg["data"].get("row_idx_key"),
        limit=eval_limit,
    )
    xyz_reader = H5XYZReader(cfg["data"]["xyz_h5_glob_test"])

    spatial_merge_size = getattr(model.config.vision_config, "spatial_merge_size", 2)
    collator = MSMUQGeoCollator(
        processor=processor,
        xyz_reader=xyz_reader,
        spatial_merge_size=int(spatial_merge_size),
        max_pixels=int(cfg["data"]["max_pixels"]),
        min_pixels=int(cfg["data"]["min_pixels"]),
        max_seq_length=cfg["data"].get("max_seq_length"),
        normalize_xyz=bool(cfg["qgeo"].get("normalize_xyz", True)),
        mask_user_tokens=False,
        train=False,
    )

    loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        collate_fn=collator,
    )

    preds = []
    temperature = float(cfg["eval"].get("temperature", 0.0))
    do_sample = temperature > 0.0

    for batch in tqdm(loader):
        meta = batch.pop("sample_meta")[0]
        xyz_tokens = batch.pop("xyz_tokens")
        conf_tokens = batch.pop("conf_tokens")
        valid_mask = batch.pop("geo_valid_mask")

        wrapper.set_geometry(
            xyz_tokens=xyz_tokens.to(device),
            conf_tokens=conf_tokens.to(device),
            valid_mask=valid_mask.to(device),
        )
        try:
            batch = _to_device(batch, device)
            generate_kwargs = {
                "max_new_tokens": int(cfg["eval"]["max_new_tokens"]),
                "do_sample": do_sample,
                "use_cache": True,
            }
            if do_sample:
                generate_kwargs["temperature"] = temperature
            generated_ids = model.generate(**batch, **generate_kwargs)
        finally:
            wrapper.clear_geometry()

        input_len = batch["input_ids"].shape[1]
        gen = generated_ids[:, input_len:]
        text = processor.batch_decode(
            gen,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        preds.append(
            {
                "question_id": meta["qid"],
                "row_idx": meta["row_idx"],
                "question": meta["question"],
                "answer": meta["answer"],
                "prediction": text,
                "category": meta["category"],
            }
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)
    print(f"Saved predictions to {args.out}")


if __name__ == "__main__":
    main()

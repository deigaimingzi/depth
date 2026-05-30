import argparse

import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration

from geotok_bias.data.h5_xyz_reader import H5XYZReader
from geotok_bias.data.msmu_collator import MSMUQGeoCollator
from geotok_bias.data.msmu_dataset import MSMUDataset
from geotok_bias.models.qwen25vl_geowrap import get_geo_visual_wrapper, install_geo_visual_wrapper
from geotok_bias.utils import load_config


def _torch_dtype(cfg: dict):
    return torch.bfloat16 if cfg["model"].get("bf16", True) else torch.float16


def _set_tokenizer_padding(processor) -> None:
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "right"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--forward", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_path = cfg["model"]["base_model"]
    processor = AutoProcessor.from_pretrained(
        model_path,
        min_pixels=int(cfg["data"]["min_pixels"]),
        max_pixels=int(cfg["data"]["max_pixels"]),
        trust_remote_code=bool(cfg["model"].get("trust_remote_code", True)),
    )
    _set_tokenizer_padding(processor)

    model_config = AutoConfig.from_pretrained(
        model_path,
        trust_remote_code=bool(cfg["model"].get("trust_remote_code", True)),
    )
    spatial_merge_size = getattr(model_config.vision_config, "spatial_merge_size", 2)

    split_name = cfg["data"]["train_split"] if args.split == "train" else cfg["data"]["test_split"]
    h5_glob = cfg["data"]["xyz_h5_glob_train"] if args.split == "train" else cfg["data"]["xyz_h5_glob_test"]

    dataset = MSMUDataset(
        dataset_root=cfg["data"]["dataset_root"],
        split=split_name,
        image_root=cfg["data"].get("image_root"),
        row_idx_key=cfg["data"].get("row_idx_key"),
        limit=1,
    )
    xyz_reader = H5XYZReader(h5_glob)
    collator = MSMUQGeoCollator(
        processor=processor,
        xyz_reader=xyz_reader,
        spatial_merge_size=int(spatial_merge_size),
        max_pixels=int(cfg["data"]["max_pixels"]),
        min_pixels=int(cfg["data"]["min_pixels"]),
        max_seq_length=cfg["data"].get("max_seq_length"),
        normalize_xyz=bool(cfg["qgeo"].get("normalize_xyz", True)),
        mask_user_tokens=bool(cfg["data"].get("mask_user_tokens", True)),
        train=args.split == "train",
    )
    batch = next(iter(DataLoader(dataset, batch_size=1, collate_fn=collator, num_workers=0)))

    meta = batch["sample_meta"][0]
    print("row_idx:", meta["row_idx"])
    print("qid:", meta["qid"])
    print("image_grid_thw:", batch["image_grid_thw"].tolist())
    print("spatial_merge_size:", spatial_merge_size)
    print("h_token:", meta.get("h_token"))
    print("w_token:", meta.get("w_token"))
    print("input_ids:", list(batch["input_ids"].shape))
    print("xyz_tokens:", list(batch["xyz_tokens"].shape))
    print("conf_tokens:", list(batch["conf_tokens"].shape))
    print("geo_valid_mask:", list(batch["geo_valid_mask"].shape), "valid=", int(batch["geo_valid_mask"].sum()))

    if not args.forward:
        return

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=_torch_dtype(cfg),
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
        trust_remote_code=bool(cfg["model"].get("trust_remote_code", True)),
    ).to(device)
    install_geo_visual_wrapper(
        model,
        num_heads=int(cfg["qgeo"]["num_heads"]),
        mlp_ratio=float(cfg["qgeo"].get("mlp_ratio", 2.0)),
        num_layers=int(cfg["qgeo"].get("num_layers", 1)),
        init_lambda=float(cfg["qgeo"].get("init_lambda", 0.0)),
        use_conf_bias=bool(cfg["qgeo"].get("use_conf_bias", True)),
    )
    wrapper = get_geo_visual_wrapper(model)
    wrapper.set_geometry(
        xyz_tokens=batch.pop("xyz_tokens").to(device),
        conf_tokens=batch.pop("conf_tokens").to(device),
        valid_mask=batch.pop("geo_valid_mask").to(device),
    )
    batch.pop("sample_meta", None)
    batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}

    model.eval()
    with torch.no_grad():
        outputs = model(**batch)
    wrapper.clear_geometry()
    if hasattr(outputs, "loss") and outputs.loss is not None:
        print("forward_loss:", float(outputs.loss.detach().cpu()))
    else:
        print("forward_ok: true")


if __name__ == "__main__":
    main()

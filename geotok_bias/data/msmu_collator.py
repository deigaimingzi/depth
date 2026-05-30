from typing import Any

import torch
from qwen_vl_utils import process_vision_info

from geotok_bias.geometry.resize_xyz import normalize_xyz_per_image, resize_xyz_conf_to_grid


class MSMUQGeoCollator:
    def __init__(
        self,
        processor,
        xyz_reader,
        spatial_merge_size: int,
        max_pixels: int,
        min_pixels: int,
        max_seq_length: int | None = None,
        normalize_xyz: bool = True,
        mask_user_tokens: bool = True,
        train: bool = True,
    ):
        self.processor = processor
        self.xyz_reader = xyz_reader
        self.spatial_merge_size = spatial_merge_size
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.max_seq_length = max_seq_length
        self.normalize_xyz = normalize_xyz
        self.mask_user_tokens = mask_user_tokens
        self.train = train

    def build_user_message(self, sample: dict[str, Any]) -> dict[str, Any]:
        return {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": sample["image"],
                    "min_pixels": self.min_pixels,
                    "max_pixels": self.max_pixels,
                },
                {"type": "text", "text": f"Question: {sample['question']}\nAnswer briefly."},
            ],
        }

    def build_messages(self, sample: dict[str, Any]) -> list[dict[str, Any]]:
        messages = [self.build_user_message(sample)]
        if self.train:
            messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": sample["answer"]}],
                }
            )
        return messages

    def _processor_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "padding": True,
            "return_tensors": "pt",
        }
        if self.max_seq_length:
            kwargs["truncation"] = True
            kwargs["max_length"] = int(self.max_seq_length)
        return kwargs

    def _build_labels(
        self,
        inputs: dict[str, torch.Tensor],
        prompt_texts: list[str],
        image_inputs,
        video_inputs,
    ) -> torch.Tensor:
        labels = inputs["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        labels[labels == pad_id] = -100

        if not self.mask_user_tokens:
            return labels

        prompt_inputs = self.processor(
            text=prompt_texts,
            images=image_inputs,
            videos=video_inputs,
            **self._processor_kwargs(),
        )

        prompt_mask = prompt_inputs["attention_mask"]
        for i in range(labels.shape[0]):
            prompt_len = int(prompt_mask[i].sum().item())
            prompt_len = min(prompt_len, labels.shape[1])
            labels[i, :prompt_len] = -100
        return labels

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        messages = [self.build_messages(sample) for sample in batch]
        prompt_messages = [[self.build_user_message(sample)] for sample in batch]

        texts = [
            self.processor.apply_chat_template(
                message,
                tokenize=False,
                add_generation_prompt=not self.train,
            )
            for message in messages
        ]
        prompt_texts = [
            self.processor.apply_chat_template(
                message,
                tokenize=False,
                add_generation_prompt=True,
            )
            for message in prompt_messages
        ]

        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            **self._processor_kwargs(),
        )

        if self.train:
            inputs["labels"] = self._build_labels(inputs, prompt_texts, image_inputs, video_inputs)

        meta = []
        for sample in batch:
            meta.append(
                {
                    "row_idx": sample["row_idx"],
                    "qid": sample["qid"],
                    "question": sample["question"],
                    "answer": sample.get("answer", ""),
                    "category": sample.get("category", "unknown"),
                }
            )

        if self.xyz_reader is None:
            inputs["sample_meta"] = meta
            return inputs

        if "image_grid_thw" not in inputs:
            raise KeyError("Qwen processor output has no image_grid_thw")

        grid = inputs["image_grid_thw"]
        if len(grid) != len(batch):
            raise ValueError(
                "This first implementation expects exactly one image per sample: "
                f"got {len(grid)} image grids for batch size {len(batch)}"
            )

        xyz_tokens = []
        conf_tokens = []
        lengths = []

        for i, sample in enumerate(batch):
            row_idx = int(sample["row_idx"])
            xyz_np, conf_np = self.xyz_reader.read(row_idx)

            t, gh, gw = [int(x) for x in grid[i].tolist()]
            if t != 1:
                raise ValueError(f"single-image MSMU expects image_grid_thw T=1, got {t}")

            h_token = gh // self.spatial_merge_size
            w_token = gw // self.spatial_merge_size
            length = h_token * w_token

            xyz, conf = resize_xyz_conf_to_grid(
                xyz_np,
                conf_np,
                h_token=h_token,
                w_token=w_token,
                device=None,
                dtype=torch.float32,
            )
            if self.normalize_xyz:
                xyz = normalize_xyz_per_image(xyz, conf)

            if xyz.shape[0] != length:
                raise ValueError(f"xyz token length mismatch: got {xyz.shape[0]}, expected {length}")

            xyz_tokens.append(xyz)
            conf_tokens.append(conf)
            lengths.append(length)
            meta[i]["h_token"] = h_token
            meta[i]["w_token"] = w_token

        max_len = max(lengths)
        padded_xyz = []
        padded_conf = []
        valid_masks = []

        for xyz, conf, length in zip(xyz_tokens, conf_tokens, lengths):
            pad = max_len - length
            if pad > 0:
                xyz = torch.cat([xyz, torch.zeros(pad, 3, dtype=xyz.dtype)], dim=0)
                conf = torch.cat([conf, torch.zeros(pad, dtype=conf.dtype)], dim=0)
            valid = torch.cat(
                [
                    torch.ones(length, dtype=torch.bool),
                    torch.zeros(max_len - length, dtype=torch.bool),
                ],
                dim=0,
            )
            padded_xyz.append(xyz)
            padded_conf.append(conf)
            valid_masks.append(valid)

        inputs["xyz_tokens"] = torch.stack(padded_xyz, dim=0)
        inputs["conf_tokens"] = torch.stack(padded_conf, dim=0)
        inputs["geo_valid_mask"] = torch.stack(valid_masks, dim=0)
        inputs["sample_meta"] = meta
        return inputs

import glob
import os
from io import BytesIO
from typing import Any, Iterable

from datasets import Dataset, load_dataset, load_from_disk
from PIL import Image


def _first_existing(paths: Iterable[str]) -> list[str]:
    found: list[str] = []
    for pattern in paths:
        found.extend(sorted(glob.glob(pattern)))
    return found


def load_msmu_split(dataset_root: str, split: str) -> Dataset:
    """Load MSMU from a local DatasetDict, split directory, or common files."""
    try:
        dataset_or_dict = load_from_disk(dataset_root)
        if hasattr(dataset_or_dict, "keys") and split in dataset_or_dict:
            return dataset_or_dict[split]
        if isinstance(dataset_or_dict, Dataset):
            return dataset_or_dict
    except Exception:
        pass

    split_dir = os.path.join(dataset_root, split)
    if os.path.isdir(split_dir):
        try:
            return load_from_disk(split_dir)
        except Exception:
            pass

        parquet_files = _first_existing([os.path.join(split_dir, "*.parquet")])
        if parquet_files:
            return load_dataset("parquet", data_files=parquet_files, split="train")

        json_files = _first_existing([os.path.join(split_dir, "*.json"), os.path.join(split_dir, "*.jsonl")])
        if json_files:
            return load_dataset("json", data_files=json_files, split="train")

        arrow_files = _first_existing([os.path.join(split_dir, "*.arrow")])
        if len(arrow_files) == 1:
            return Dataset.from_file(arrow_files[0])

    parquet_files = _first_existing(
        [
            os.path.join(dataset_root, f"{split}.parquet"),
            os.path.join(dataset_root, f"{split}-*.parquet"),
        ]
    )
    if parquet_files:
        return load_dataset("parquet", data_files=parquet_files, split="train")

    json_files = _first_existing(
        [
            os.path.join(dataset_root, f"{split}.json"),
            os.path.join(dataset_root, f"{split}.jsonl"),
            os.path.join(dataset_root, f"{split}-*.json"),
            os.path.join(dataset_root, f"{split}-*.jsonl"),
        ]
    )
    if json_files:
        return load_dataset("json", data_files=json_files, split="train")

    raise FileNotFoundError(f"Cannot load MSMU split='{split}' from {dataset_root}")


def pick_first(row: dict[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    if default is not None:
        return default
    raise KeyError(f"None of keys found: {list(keys)}; available={list(row.keys())}")


def _resolve_image_path(path: str, image_root: str | None) -> str:
    if os.path.isabs(path):
        return path
    if image_root:
        return os.path.join(image_root, path)
    return path


def to_pil_image(value: Any, image_root: str | None = None) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")

    if isinstance(value, str):
        return Image.open(_resolve_image_path(value, image_root)).convert("RGB")

    if isinstance(value, bytes):
        return Image.open(BytesIO(value)).convert("RGB")

    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(BytesIO(value["bytes"])).convert("RGB")
        if value.get("path") is not None:
            return Image.open(_resolve_image_path(value["path"], image_root)).convert("RGB")

    return Image.fromarray(value).convert("RGB")


class MSMUDataset:
    def __init__(
        self,
        dataset_root: str,
        split: str,
        image_root: str | None = None,
        row_idx_key: str | None = None,
        limit: int | None = None,
    ):
        self.dataset_root = dataset_root
        self.image_root = image_root or dataset_root
        self.row_idx_key = row_idx_key
        self.ds = load_msmu_split(dataset_root, split)
        if limit is not None:
            self.ds = self.ds.select(range(min(int(limit), len(self.ds))))

    def __len__(self) -> int:
        return len(self.ds)

    def _row_idx(self, row: dict[str, Any], idx: int) -> int:
        if self.row_idx_key and self.row_idx_key in row:
            return int(row[self.row_idx_key])
        for key in ("row_idx", "idx", "index"):
            if key in row and row[key] is not None:
                return int(row[key])
        return int(idx)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.ds[idx]

        image_value = pick_first(row, ["image", "img", "pil_image", "image_path", "path"])
        question = pick_first(row, ["question", "query", "prompt"])
        answer = pick_first(row, ["answer", "response", "gt_answer", "label"], default="")
        category = row.get("category", row.get("type", row.get("task", "unknown")))
        qid = row.get("id", row.get("question_id", self._row_idx(row, idx)))

        return {
            "row_idx": self._row_idx(row, idx),
            "qid": str(qid),
            "image": to_pil_image(image_value, self.image_root),
            "question": str(question),
            "answer": str(answer),
            "category": str(category),
        }

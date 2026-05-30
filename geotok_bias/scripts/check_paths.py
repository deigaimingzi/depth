import argparse
import glob
import os
from pathlib import Path

from geotok_bias.utils import is_placeholder, load_config


def _require_not_placeholder(name: str, value) -> None:
    if is_placeholder(value):
        raise ValueError(f"Config value '{name}' is not set: {value}")


def _require_dir(name: str, value: str) -> None:
    _require_not_placeholder(name, value)
    if not os.path.isdir(value):
        raise FileNotFoundError(f"Config directory '{name}' does not exist: {value}")


def _require_glob(name: str, pattern: str) -> None:
    _require_not_placeholder(name, pattern)
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"Config glob '{name}' matched no files: {pattern}")


def _require_base_model(value: str) -> None:
    _require_not_placeholder("model.base_model", value)
    if os.path.isabs(value) or Path(value).drive:
        if not os.path.exists(value):
            raise FileNotFoundError(f"Local base model path does not exist: {value}")


def validate_config(cfg: dict, stage: str) -> None:
    _require_base_model(cfg["model"]["base_model"])

    if stage in {"debug", "train", "generate", "all"}:
        _require_dir("data.dataset_root", cfg["data"]["dataset_root"])

    if stage in {"debug", "train", "all"}:
        _require_glob("data.xyz_h5_glob_train", cfg["data"]["xyz_h5_glob_train"])

    if stage in {"generate", "all"}:
        _require_glob("data.xyz_h5_glob_test", cfg["data"]["xyz_h5_glob_test"])

    if stage in {"official_eval", "all"}:
        eval_dir = cfg["eval"]["sdvlm_eval_dir"]
        _require_dir("eval.sdvlm_eval_dir", eval_dir)
        for filename in ("llm_generate.py", "evaluate_final.py"):
            path = os.path.join(eval_dir, filename)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"SD-VLM evaluation file missing: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", default="all", choices=["debug", "train", "generate", "official_eval", "all"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    validate_config(cfg, args.stage)
    print("Config path check passed.")


if __name__ == "__main__":
    main()

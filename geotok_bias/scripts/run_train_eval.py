import argparse
import os
import subprocess
from pathlib import Path

from geotok_bias.scripts.check_paths import validate_config
from geotok_bias.utils import is_placeholder, load_config


def run(cmd: list[str], cwd: Path) -> None:
    print("\n[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(cwd))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", default="all", choices=["debug", "train", "generate", "official_eval", "all"])
    parser.add_argument("--gpus", default="0,1,2,3,4,5")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--openai_key", default=None)
    parser.add_argument("--skip_path_check", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (project_root / config_path).resolve()

    cfg = load_config(str(config_path))
    if not args.skip_path_check:
        validate_config(cfg, args.stage)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    out_dir = cfg["train"]["output_dir"]
    pred_path = cfg["eval"]["pred_path"]
    converted_path = pred_path.replace(".json", "_sdvlm.json")
    checkpoint = args.checkpoint or out_dir

    if args.stage == "debug":
        run(
            [
                "python",
                "-m",
                "geotok_bias.scripts.debug_one_batch",
                "--config",
                str(config_path),
            ],
            project_root,
        )
        return

    if args.stage in {"train", "all"}:
        run(
            [
                "accelerate",
                "launch",
                "--num_processes",
                str(len(args.gpus.split(","))),
                "--config_file",
                str(project_root / "configs" / "accelerate_zero2.yaml"),
                "-m",
                "geotok_bias.train.train_qgeo",
                "--config",
                str(config_path),
            ],
            project_root,
        )

    if args.stage in {"generate", "all"}:
        run(
            [
                "python",
                "-m",
                "geotok_bias.eval.generate_msmu",
                "--config",
                str(config_path),
                "--checkpoint",
                checkpoint,
                "--out",
                pred_path,
            ],
            project_root,
        )
        run(
            [
                "python",
                "-m",
                "geotok_bias.eval.convert_to_sdvlm_eval",
                "--in_path",
                pred_path,
                "--out_path",
                converted_path,
            ],
            project_root,
        )

    if args.stage in {"official_eval", "all"}:
        key = args.openai_key or os.environ.get("OPENAI_API_KEY") or cfg["eval"].get("openai_key")
        if is_placeholder(key) or key == "${OPENAI_API_KEY}":
            raise RuntimeError("Need --openai_key or OPENAI_API_KEY for SD-VLM llm_generate.py")

        sdvlm_eval_dir = cfg["eval"]["sdvlm_eval_dir"]
        run(
            [
                "python",
                os.path.join(sdvlm_eval_dir, "llm_generate.py"),
                "--path",
                converted_path,
                "--key",
                key,
            ],
            project_root,
        )

        gpt_path = converted_path.replace(".json", "_gpt.json")
        run(
            [
                "python",
                os.path.join(sdvlm_eval_dir, "evaluate_final.py"),
                "--path",
                gpt_path,
            ],
            project_root,
        )


if __name__ == "__main__":
    main()

"""Train or evaluate the shipped dataset using a separate PaddleOCR checkout."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paddle-root", type=Path, required=True)
    parser.add_argument("--task", choices=["rec", "det"], default="rec")
    parser.add_argument("--variant", choices=["original", "review"], default="original")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paddle = args.paddle_root.resolve()
    if args.variant == "review" and args.task != "rec":
        parser.error("The review experiment fine-tuned recognition only")
    config_name = (
        "warframe_review_rec.yml"
        if args.variant == "review"
        else "warframe_game_" + args.task + ".yml"
    )
    config = yaml.safe_load(
        (ROOT / "training/configs" / config_name).read_text(encoding="utf8")
    )
    data = ROOT / "dataset/warframe"
    variant = "game_review_20261204" if args.variant == "review" else "game_20261202"
    for section, split in [("Train", "train"), ("Eval", "val")]:
        index = data / variant / (args.task + "_" + split + ".txt")
        if not index.exists():
            parser.error("Run scripts/download_data.py first; missing " + str(index))
        from cleanup_dataset import BAD_REC, BAD_DET

        if any(
            row.split("\t", 1)[0] in BAD_REC | BAD_DET
            for row in index.read_text(encoding="utf8").splitlines()
        ):
            parser.error("Invalid samples remain; run scripts/cleanup_dataset.py")
        config[section]["dataset"].update(
            data_dir=str(data), label_file_list=[str(index)]
        )
    g = config["Global"]
    if args.mode == "eval":
        checkpoint = (
            "output/warframe_review_rec/best_accuracy"
            if args.variant == "review"
            else "output/warframe_game_" + args.task + "/best_accuracy"
        )
    elif args.variant == "review":
        checkpoint = "output/warframe_game_rec/best_accuracy"
    else:
        checkpoint = (
            "pretrain_models/warframe_game_rec_init"
            if args.task == "rec"
            else "output/warframe_det_finetune/best_accuracy"
        )
    weights = ROOT / "training-checkpoints" / checkpoint
    if not weights.with_suffix(".pdparams").exists():
        parser.error("Training checkpoint missing: " + str(weights))
    output = paddle / "output" / ("warframe_public_" + args.variant + "_" + args.task)
    g.update(
        use_gpu=args.device == "gpu",
        pretrained_model=str(weights),
        checkpoints=None,
        save_model_dir=str(output),
        save_inference_dir=str(output) + "_inference",
        save_res_path=str(output / "predictions.txt"),
    )
    if args.task == "rec":
        g["character_dict_path"] = str(data / "game_20261202/game_dict.txt")
    if args.epochs is not None:
        g["epoch_num"] = args.epochs
    for transform in config["Train"]["dataset"]["transforms"]:
        for options in transform.values():
            if isinstance(options, dict) and "total_epoch" in options:
                options["total_epoch"] = g["epoch_num"]
    temp = ROOT / "local/training-configs"
    temp.mkdir(parents=True, exist_ok=True)
    file = temp / (args.variant + "_" + args.task + ".yml")
    file.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf8"
    )
    command = [
        sys.executable,
        str(paddle / "tools" / ("train.py" if args.mode == "train" else "eval.py")),
        "-c",
        str(file),
    ]
    print(
        json.dumps(
            {"command": command, "data": str(data), "output": str(output)},
            ensure_ascii=False,
            indent=2,
        )
    )
    if not args.dry_run:
        subprocess.run(command, cwd=paddle, check=True)


if __name__ == "__main__":
    main()

"""Export a published Paddle checkpoint to a dynamic FP32 ONNX tiny model.

Run in a separate Paddle 3.1.1 + Paddle2ONNX 2.1.0 conversion environment.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import paddle
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paddle-root", type=Path, required=True)
    parser.add_argument("--task", choices=["rec", "det"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path, default=ROOT / "models/keys.txt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.paddle_root.resolve()))
    from ppocr.modeling.architectures import build_model

    paddle.set_device("cpu")
    config = yaml.safe_load(
        (ROOT / "training/configs" / ("warframe_game_" + args.task + ".yml")).read_text(
            encoding="utf8"
        )
    )
    characters = args.dictionary.read_text(encoding="utf8").splitlines()
    arch = config["Architecture"]
    if args.task == "rec":
        arch["Head"]["out_channels_list"] = {
            "CTCLabelDecode": len(characters) + 2,
            "NRTRLabelDecode": len(characters) + 5,
        }
    model = build_model(arch)
    source = paddle.load(str(args.weights))
    target = model.state_dict()
    if set(source) != set(target) or any(
        list(source[k].shape) != list(target[k].shape) for k in target
    ):
        raise ValueError("Checkpoint architecture/dictionary mismatch")
    model.set_state_dict(source)
    model.eval()
    for layer in model.sublayers():
        if hasattr(layer, "rep") and not getattr(layer, "is_repped", False):
            layer.rep()
    shape = [None, 3, 48, None] if args.task == "rec" else [None, 3, None, None]
    sample = (
        np.random.default_rng(20261202)
        .standard_normal((1, 3, 48, 480) if args.task == "rec" else (1, 3, 64, 96))
        .astype("float32")
    )
    with paddle.no_grad():
        reference = model(paddle.to_tensor(sample))
        if isinstance(reference, dict):
            reference = reference["maps"]
        reference = reference.numpy()
    static = paddle.jit.to_static(
        model,
        input_spec=[paddle.static.InputSpec(shape, "float32", "x")],
        full_graph=True,
    )
    paddle.jit.save(static, str(args.output / "inference"))
    converter = Path(sys.executable).parent / (
        "paddle2onnx.exe" if os.name == "nt" else "paddle2onnx"
    )
    path = args.output / (args.task + ".onnx")
    subprocess.run(
        [
            str(converter),
            "--model_dir",
            str(args.output),
            "--model_filename",
            "inference.json",
            "--params_filename",
            "inference.pdiparams",
            "--save_file",
            str(path),
            "--opset_version",
            "17",
            "--enable_onnx_checker",
            "True",
            "--optimize_tool",
            "None",
        ],
        check=True,
    )
    exported = onnx.load(str(path))
    if args.task == "rec":
        prop = exported.metadata_props.add()
        prop.key, prop.value = "character", "\n".join(characters)
    onnx.checker.check_model(exported)
    onnx.save(exported, str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    actual = session.run(None, {session.get_inputs()[0].name: sample})[0]
    error = float(np.max(np.abs(actual - reference)))
    if not np.isfinite(actual).all() or error >= 0.001:
        raise ValueError("Numerical parity failed: " + str(error))
    report = {
        "task": args.task,
        "opset": 17,
        "precision": "FP32",
        "training_checkpoint_sha256": hashlib.sha256(
            args.weights.read_bytes()
        ).hexdigest(),
        "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "max_abs_error": error,
        "passed": True,
    }
    (args.output / "validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

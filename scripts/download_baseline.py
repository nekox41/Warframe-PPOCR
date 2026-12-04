"""Download the unmodified generic PP-OCRv6 tiny ONNX baseline, SHA256 pinned."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

MODELS = {
    "det": (
        "det/PP-OCRv6_det_tiny.onnx",
        "f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5",
    ),
    "rec": (
        "rec/PP-OCRv6_rec_tiny.onnx",
        "e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b",
    ),
}
BASE = (
    "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/"
)


def download(destination):
    import onnxruntime as ort

    destination.mkdir(parents=True, exist_ok=True)
    info = {}
    for task, (remote, expected) in MODELS.items():
        path = destination / (task + ".onnx")
        if not path.exists():
            urllib.request.urlretrieve(BASE + remote, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError("Upstream checksum mismatch: " + path.name)
        info[task] = {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": digest,
            "url": BASE + remote,
        }
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(destination / "rec.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    characters = session.get_modelmeta().custom_metadata_map["character"].splitlines()
    (destination / "keys.txt").write_text("\n".join(characters) + "\n", encoding="utf8")
    classes = session.get_outputs()[0].shape[-1]
    if classes != len(characters) + 2:
        raise ValueError("Baseline dictionary does not match native CTC channels")
    manifest = {
        "architecture": "PP-OCRv6 tiny (generic upstream)",
        "smoke_only": False,
        "dictionary_characters": len(characters),
        "ctc_classes": classes,
        "models": info,
        "source": "RapidAI/RapidOCR v3.10.0 default_models.yaml; original FP32 ONNX and dictionary",
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "local/upstream-tiny",
    )
    args = parser.parse_args()
    print(download(args.output))

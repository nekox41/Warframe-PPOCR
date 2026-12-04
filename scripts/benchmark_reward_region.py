"""Measure reward-strip OCR on existing full-frame fixtures without changing datasets."""

import argparse
import collections
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from warframe_ocr import load_engine
from warframe_ocr.reward_region import REWARD_REGION, crop_reward_region, screen_boxes
from benchmark import accuracy, cpu_name, load, read, summary, write
from download_baseline import download


class RecordSession:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.shape = None

    def __call__(self, image):
        self.shape = list(image.shape)
        return self.wrapped(image)

    def __getattr__(self, name):
        return getattr(self.wrapped, name)


def seal(data):
    files = [
        data / name for name in ("recognition.jsonl", "detection.jsonl", "full.jsonl")
    ]
    files += [ROOT / "datasets/manifest.json", ROOT / "datasets/source-regions.jsonl"]
    files += [data / row["image"] for row in read(data / "full.jsonl")]
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "benchmark-data")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "benchmarks/reward-region-20261204"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    before = seal(args.data)
    rows = [r for r in read(args.data / "full.jsonl") if r["domain"] == "rewards"]
    # Metadata is used for reporting player counts only, never crop placement.
    players = {}
    for row in read(ROOT / "datasets/source-regions.jsonl"):
        if row["domain"] == "rewards":
            players[hashlib.sha256(row["image"].encode()).hexdigest()[:18]] = row[
                "players"
            ]
    upstream = download(ROOT / "local/upstream-tiny")
    reports = {}
    for case, model_dir in [
        ("generic-context", upstream),
        ("warframe-context", ROOT / "models"),
    ]:
        engine = load_engine(model_dir, threads=args.threads, crop_scale=1.1)
        engine.text_det.session = RecordSession(engine.text_det.session)
        for row in rows[:5]:
            roi, _ = crop_reward_region(load(args.data / row["image"]))
            engine(roi)
        predictions, targets = [], []
        for row in rows:
            original = load(args.data / row["image"])
            roi, box = crop_reward_region(original)
            timings, detector, recognition, shapes = [], [], [], []
            for _ in range(args.repeats):
                start = time.perf_counter()
                out = engine(roi)
                timings.append((time.perf_counter() - start) * 1000)
                detector.append(float(out.elapse_list[0]) * 1000)
                recognition.append(float(out.elapse_list[-1]) * 1000)
                shapes.append(engine.text_det.session.shape)
            boxes = (
                screen_boxes(out.boxes, box).tolist() if out.boxes is not None else []
            )
            results = [
                {"box": b, "text": t, "score": float(s)}
                for b, t, s in zip(
                    boxes, out.txts or [], out.scores if out.scores is not None else []
                )
            ]
            for target in row["targets"]:
                x1, y1, x2, y2 = target["bbox"]
                lines = [
                    r
                    for r in results
                    if x1 - 3 <= Polygon(r["box"]).centroid.x <= x2 + 3
                    and y1 - 3 <= Polygon(r["box"]).centroid.y <= y2 + 3
                ]
                lines.sort(
                    key=lambda r: (
                        min(p[1] for p in r["box"]),
                        min(p[0] for p in r["box"]),
                    )
                )
                targets.append(
                    {
                        "image": row["image"],
                        "domain": "rewards",
                        "expected": target["text"],
                        "predicted": " ".join(r["text"] for r in lines),
                        "bbox": target["bbox"],
                        "ms": 0,
                    }
                )
            predictions.append(
                {
                    "image": row["image"],
                    "players": players[Path(row["image"]).stem],
                    "source_size": [original.shape[1], original.shape[0]],
                    "input_size": [roi.shape[1], roi.shape[0]],
                    "crop_box": box,
                    "detector_tensor_shapes": shapes,
                    "timings_ms": timings,
                    "detector_ms": detector,
                    "recognition_ms": recognition,
                    "predictions": results,
                }
            )
        folder = args.output / case
        folder.mkdir(exist_ok=True)
        write(folder / "predictions.jsonl", predictions)
        write(folder / "targets.jsonl", targets)
        score = accuracy(targets)
        score.pop("latency")
        resolution = collections.Counter(
            (
                tuple(r["source_size"]),
                tuple(r["input_size"]),
                tuple(r["detector_tensor_shapes"][0]),
            )
            for r in predictions
        )
        report = {
            "target_accuracy": score,
            "latency": summary([t for r in predictions for t in r["timings_ms"]]),
            "detection_latency": summary(
                [t for r in predictions for t in r["detector_ms"]]
            ),
            "recognition_latency": summary(
                [t for r in predictions for t in r["recognition_ms"]]
            ),
            "resolutions": [
                {"source": s, "ocr_input": i, "detector_tensor": d, "images": n}
                for (s, i, d), n in resolution.items()
            ],
            "by_players": {
                str(p): {
                    "images": sum(r["players"] == p for r in predictions),
                    "latency": summary(
                        [
                            t
                            for r in predictions
                            if r["players"] == p
                            for t in r["timings_ms"]
                        ]
                    ),
                }
                for p in [2, 3, 4]
            },
            "model_sha256": {
                name: hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
                for name in ["det.onnx", "rec.onnx", "keys.txt"]
            },
        }
        (folder / "benchmark.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        reports[case] = report
        print(
            case,
            json.dumps({"accuracy": score, "latency": report["latency"]}),
            flush=True,
        )
    after = seal(args.data)
    if before != after:
        raise RuntimeError("Dataset metadata changed during benchmark")
    report = {
        "profile": "fixed_reward_name_strip",
        "normalized_roi": REWARD_REGION,
        "repeats": args.repeats,
        "threads": args.threads,
        "cpu": cpu_name(),
        "runtime": {
            "python": platform.python_version(),
            "rapidocr": importlib.metadata.version("rapidocr"),
            "onnxruntime": importlib.metadata.version("onnxruntime"),
            "precision": "FP32",
            "provider": "CPUExecutionProvider",
            "crop_scale": 1.1,
        },
        "images": len(rows),
        "models": reports,
        "dataset_seal_before": before,
        "dataset_seal_after": after,
        "dataset_unchanged": True,
        "method": "One fixed normalized crop per screenshot in memory, same for 2/3/4 players. Native pixels, no resize or per-label crop. Timing begins at ready ROI numpy image, includes detection/recognition; screenshot capture, disk decode and slicing are excluded. Target scoring and full-screen coordinates are unchanged; only 32 held-out names are scored.",
    }
    (args.output / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()

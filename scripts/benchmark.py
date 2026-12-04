"""Benchmark the deployed RapidOCR ONNX models on versioned held-out fixtures."""

import argparse, collections, hashlib, importlib.metadata, json, platform, random, sys, time, datetime, subprocess
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from warframe_ocr import load_engine
from warframe_ocr.eval_det_iou import DetectionIoUEvaluator
from rapidocr.ch_ppocr_rec.typings import TextRecInput


def normal(text):
    return "".join(text.split())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


def summary(values):
    x = np.asarray(values, dtype=float)
    return {
        "n": len(values),
        "mean_ms": float(x.mean()),
        "median_ms": float(np.median(x)),
        "p95_ms": float(np.percentile(x, 95)),
        "min_ms": float(x.min()),
        "max_ms": float(x.max()),
    }


def accuracy(rows):
    gt = lambda item: item.get("expected", item.get("text", ""))
    return {
        "n": len(rows),
        "strict_correct": sum(gt(x) == x["predicted"] for x in rows),
        "strict_exact": sum(gt(x) == x["predicted"] for x in rows) / len(rows),
        "whitespace_ignored_correct": sum(
            normal(gt(x)) == normal(x["predicted"]) for x in rows
        ),
        "whitespace_ignored_exact": sum(
            normal(gt(x)) == normal(x["predicted"]) for x in rows
        )
        / len(rows),
        "character_error_rate": sum(distance(gt(x), x["predicted"]) for x in rows)
        / sum(len(gt(x)) for x in rows),
        "whitespace_ignored_cer": sum(
            distance(normal(gt(x)), normal(x["predicted"])) for x in rows
        )
        / sum(len(normal(gt(x))) for x in rows),
        "latency": summary([x["ms"] for x in rows]),
    }


def read(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]


def write(path, rows):
    path.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf8"
    )


def load(path):
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(str(path))
    return im


def cpu_name():
    if sys.platform == "win32":
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name",
            ],
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
            check=True,
        )
        return result.stdout.strip()
    return platform.processor()


def publish_report(
    args,
    engine,
    cold,
    rec_results,
    det_results,
    metrics,
    full_results,
    latencies,
    target_results,
):
    evaluator = DetectionIoUEvaluator(iou_constraint=0.5, area_precision_constraint=0.5)
    rec_summary = {
        d: accuracy([x for x in rec_results if x["domain"] == d])
        for d in ("riven", "rewards", "inventory")
    }
    rec_summary["all"] = accuracy(rec_results)
    detection_summary = {
        d: {
            **evaluator.combine_results(v),
            "images": len(v),
            "latency": summary([x["ms"] for x in det_results if x["domain"] == d]),
        }
        for d, v in metrics.items()
    }
    detection_summary["all"] = {
        **evaluator.combine_results([x for v in metrics.values() for x in v]),
        "images": len(det_results),
    }
    target_summary = {
        d: accuracy([x for x in target_results if x["domain"] == d])
        for d in ("riven", "rewards", "inventory")
    }
    for v in target_summary.values():
        v.pop("latency")
    report = {
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "seed": 20261202,
        "runtime": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "cpu": cpu_name(),
            "onnxruntime": importlib.metadata.version("onnxruntime"),
            "rapidocr": importlib.metadata.version("rapidocr"),
            "providers": engine.text_rec.session.session.get_providers(),
            "intra_op_threads": args.threads,
            "inter_op_threads": 1,
            "model_precision": "FP32",
            "rec_image_shape": [3, 48, 480],
            "det_max_side": 2560,
            "det_thresh": 0.2,
            "box_thresh": 0.4,
            "unclip_ratio": 1.4,
            "text_score": 0.5,
            "recognition_crop_scale": args.crop_scale,
        },
        "models": {
            name: hashlib.sha256((args.models / name).read_bytes()).hexdigest()
            for name in ("det.onnx", "rec.onnx", "keys.txt")
        },
        "cold_start_and_first_frame_ms": cold,
        "recognition": rec_summary,
        "detection": detection_summary,
        "full_frame_target_accuracy": target_summary,
        "full_frame_latency": {d: summary(v) for d, v in latencies.items()},
        "full_frame_images": dict(
            collections.Counter(x["domain"] for x in full_results)
        ),
        "full_frame_repeats": args.repeats,
        "definitions": {
            "recognition": "Held-out ground-truth crops; wrapped rows unfolded from original game pixels. Strict is case/punctuation/space sensitive.",
            "detection": "218 held-out ROIs/cards, official PaddleOCR polygon IoU matching >0.5, micro aggregation.",
            "full_frame_accuracy": "65 untouched screenshots jointly held out from detection and recognition training. Native domains: exact target-block text ignoring whitespace, prediction centroid within its annotated native block; unrelated HUD text is not scored. Riven: line polygon IoU >0.5 and whitespace-ignored exact transcription.",
            "latency": "In-memory numpy image to OCR result, batch one request, sequential calls, CPUExecutionProvider; file decode, network and browser excluded. Full frame warm timings repeated three times; Python imports excluded from cold-start measurement.",
            "split_caveat": "These held-out splits were used for model selection, not a new external blind test. Small Riven split; corpus coverage limited to Riven/relic/inventory interfaces.",
        },
    }
    (args.output / "benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(
        json.dumps(
            {
                "recognition": rec_summary,
                "detection": detection_summary,
                "full_frame_target_accuracy": target_summary,
                "full_frame_latency": report["full_frame_latency"],
            },
            ensure_ascii=True,
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "benchmark-data")
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--crop-scale", type=float, default=1.0)
    p.add_argument("--output", type=Path, default=ROOT / "benchmarks/results")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    recognition = read(args.data / "recognition.jsonl")
    from cleanup_dataset import BAD_BENCH

    if any(row["image"] in BAD_BENCH for row in recognition):
        raise ValueError(
            "Known invalid benchmark inputs remain; run scripts/cleanup_dataset.py"
        )
    detection = read(args.data / "detection.jsonl")
    full = read(args.data / "full.jsonl")
    start = time.perf_counter()
    engine = load_engine(
        model_dir=args.models, threads=args.threads, crop_scale=args.crop_scale
    )
    first = engine(load(args.data / full[0]["image"]))
    cold = (time.perf_counter() - start) * 1000
    if args.summarize:
        rec_results = read(args.output / "recognition-predictions.jsonl")
        det_results = read(args.output / "detection-predictions.jsonl")
        full_results = read(args.output / "full-predictions.jsonl")
        target_results = read(args.output / "full-target-predictions.jsonl")
        metrics = collections.defaultdict(list)
        latencies = collections.defaultdict(list)
        for item in det_results:
            metrics[item["domain"]].append(
                {
                    "gtCare": item["gt"],
                    "detCare": item["predicted"],
                    "detMatched": item["matched"],
                }
            )
        for item in full_results:
            latencies[item["domain"]].extend(item["timings_ms"])
        publish_report(
            args,
            engine,
            cold,
            rec_results,
            det_results,
            metrics,
            full_results,
            latencies,
            target_results,
        )
        return
    # Five actual images per domain warm the same sessions used throughout the run.
    for domain in ("riven", "rewards", "inventory"):
        for row in [x for x in recognition if x["domain"] == domain][:5]:
            engine.text_rec(TextRecInput(img=[load(args.data / row["image"])]))
    rec_results = []
    for i, row in enumerate(recognition):
        image = load(args.data / row["image"])
        start = time.perf_counter()
        res = engine.text_rec(TextRecInput(img=[image]))
        ms = (time.perf_counter() - start) * 1000
        rec_results.append(
            {
                **row,
                "predicted": res.txts[0] if res.txts else "",
                "score": float(res.scores[0]) if len(res.scores) else 0,
                "ms": ms,
            }
        )
        if (i + 1) % 300 == 0:
            print("recognition", i + 1, len(recognition), flush=True)
    write(args.output / "recognition-predictions.jsonl", rec_results)
    evaluator = DetectionIoUEvaluator(iou_constraint=0.5, area_precision_constraint=0.5)
    det_results = []
    metrics = collections.defaultdict(list)
    for i, row in enumerate(detection):
        image = load(args.data / row["image"])
        start = time.perf_counter()
        res = engine.text_det(image)
        ms = (time.perf_counter() - start) * 1000
        boxes = res.boxes.tolist() if res.boxes is not None else []
        gt = [
            {"points": x["points"], "ignore": x["transcription"] in ("###", "*")}
            for x in row["annotations"]
        ]
        pred = [{"points": x} for x in boxes]
        metric = evaluator.evaluate_image(gt, pred)
        metrics[row["domain"]].append(metric)
        det_results.append(
            {
                "image": row["image"],
                "domain": row["domain"],
                "ms": ms,
                "gt": metric["gtCare"],
                "predicted": metric["detCare"],
                "matched": metric["detMatched"],
                "boxes": boxes,
            }
        )
        if (i + 1) % 50 == 0:
            print("detection", i + 1, len(detection), flush=True)
    write(args.output / "detection-predictions.jsonl", det_results)
    full_results = []
    latencies = collections.defaultdict(list)
    target_results = []
    shuffled = full.copy()
    random.Random(20261202).shuffle(shuffled)
    for i, row in enumerate(shuffled):
        image = load(args.data / row["image"])
        out = None
        durations = []
        for repeat in range(args.repeats):
            start = time.perf_counter()
            out = engine(image)
            elapsed = (time.perf_counter() - start) * 1000
            durations.append(elapsed)
            latencies[row["domain"]].append(elapsed)
        boxes = out.boxes.tolist() if out.boxes is not None else []
        texts = list(out.txts or [])
        pred = [{"box": b, "text": t} for b, t in zip(boxes, texts)]
        if row["evaluation"] == "held_out_target_blocks":
            for target in row["targets"]:
                x1, y1, x2, y2 = target["bbox"]
                lines = []
                for item in pred:
                    poly = Polygon(item["box"])
                    cx, cy = poly.centroid.x, poly.centroid.y
                    if x1 - 3 <= cx <= x2 + 3 and y1 - 3 <= cy <= y2 + 3:
                        lines.append(item)
                lines.sort(
                    key=lambda x: (
                        min(p[1] for p in x["box"]),
                        min(p[0] for p in x["box"]),
                    )
                )
                target_results.append(
                    {
                        "image": row["image"],
                        "domain": row["domain"],
                        "expected": target["text"],
                        "predicted": " ".join(x["text"] for x in lines),
                        "ms": 0,
                        "bbox": target["bbox"],
                    }
                )
        else:
            gts = [
                {"points": x["points"], "ignore": x["transcription"] in ("###", "*")}
                for x in row["annotations"]
            ]
            m = evaluator.evaluate_image(gts, [{"points": b} for b in boxes])
            matched = {x["gt"]: x["det"] for x in m["pairs"]}
            for j, gt in enumerate(row["annotations"]):
                if gt["transcription"] in ("###", "*"):
                    continue
                target_results.append(
                    {
                        "image": row["image"],
                        "domain": "riven",
                        "expected": gt["transcription"],
                        "predicted": texts[matched[j]] if j in matched else "",
                        "ms": 0,
                    }
                )
        full_results.append(
            {
                "image": row["image"],
                "domain": row["domain"],
                "size": [image.shape[1], image.shape[0]],
                "timings_ms": durations,
                "predictions": pred,
            }
        )
        if (i + 1) % 10 == 0:
            print("full", i + 1, len(full), flush=True)
    write(args.output / "full-predictions.jsonl", full_results)
    write(args.output / "full-target-predictions.jsonl", target_results)
    publish_report(
        args,
        engine,
        cold,
        rec_results,
        det_results,
        metrics,
        full_results,
        latencies,
        target_results,
    )


if __name__ == "__main__":
    main()

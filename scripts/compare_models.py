"""Run a serial 2 x 2 comparison: generic/fine-tuned weights x crop context."""

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

from download_baseline import download

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "benchmark-data")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "benchmarks/comparison-20261204"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from cleanup_dataset import BAD_BENCH

    rows = [
        json.loads(s)
        for s in (args.data / "recognition.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    if any(r["image"] in BAD_BENCH for r in rows):
        raise ValueError(
            "Invalid inputs remain; run scripts/cleanup_dataset.py or download the cleaned benchmark package"
        )
    baseline = download(ROOT / "local/upstream-tiny")
    cases = [
        ("generic-tight", baseline, 1.0),
        ("warframe-tight", ROOT / "models", 1.0),
        ("generic-context", baseline, 1.1),
        ("warframe-context", ROOT / "models", 1.1),
    ]
    reports = {}
    for name, models, scale in cases:
        status = {
            "time": datetime.datetime.now().astimezone().isoformat(),
            "stage": name,
            "running": True,
        }
        (ROOT / "local/comparison-status.json").write_text(
            json.dumps(status), encoding="utf8"
        )
        command = [
            sys.executable,
            str(ROOT / "scripts/benchmark.py"),
            "--data",
            str(args.data),
            "--models",
            str(models),
            "--crop-scale",
            str(scale),
            "--threads",
            str(args.threads),
            "--repeats",
            str(args.repeats),
            "--output",
            str(args.output / name),
        ]
        with (ROOT / "local" / (name + ".log")).open("w", encoding="utf8") as log:
            subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUTF8": "1"},
                check=True,
            )
        reports[name] = json.loads(
            (args.output / name / "benchmark.json").read_text(encoding="utf8")
        )
    (args.output / "comparison.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf8"
    )
    (ROOT / "local/comparison-status.json").write_text(
        json.dumps({"stage": "complete", "running": False, "ok": True}), encoding="utf8"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        (ROOT / "local/comparison-status.json").write_text(
            json.dumps(
                {"stage": "failed", "running": False, "ok": False, "error": str(error)}
            ),
            encoding="utf8",
        )
        raise

"""Remove the confirmed invalid crops and their contaminated detector ROIs."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAD_REC = {
    "game_20261202/rec_lines/rewards/b16663fe6a3bf0dac9edb569.png",
    "game_20261202/rec_lines/inventory/f16823cb354fb123fcf12685.png",
}
BAD_NATIVE = {
    "game_20261202/native-crops/rewards/text-crops/players_4/001448_04.png",
    "game_20261202/native-crops/inventory/text-crops/relics/000030_07.png",
}
BAD_DET = {
    "game_20261202/det_roi/rewards/ef8a8944ffa83d371a.png",
    "game_20261202/det_roi/inventory/b82155ecd53f60d611.png",
}
BAD_BENCH = {
    "recognition/rewards/b16663fe6a3bf0dac9edb569.png",
    "recognition/inventory/f16823cb354fb123fcf12685.png",
}


def backup(path, base, label):
    target = ROOT / "local/cleanup-backup" / label / path.relative_to(base)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(path, target)


def clean(base, label):
    if not (base / "game_20261202/manifest.jsonl").exists():
        print(label, "dataset not installed; skipped")
        return
    for relative in BAD_REC | BAD_NATIVE | BAD_DET:
        path = (base / relative).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError(path)
        if path.exists():
            backup(path, base, label)
            path.unlink()
    for folder in ["game_20261202", "game_review_20261204"]:
        for index in (base / folder).glob("*.txt"):
            if not index.name.startswith(("rec_", "det_")):
                continue
            rows = index.read_text(encoding="utf8").splitlines()
            kept = [r for r in rows if r.split("\t", 1)[0] not in BAD_REC | BAD_DET]
            if len(kept) != len(rows):
                backup(index, base, label)
                index.write_text("\n".join(kept) + "\n", encoding="utf8")
    manifest = base / "game_20261202/manifest.jsonl"
    rows = [json.loads(s) for s in manifest.read_text(encoding="utf8").splitlines()]
    backup(manifest, base, label)
    manifest.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in rows
            if r["path"] not in BAD_REC
        ),
        encoding="utf8",
    )
    counts = {"rec": {}, "det": {}}
    for task in counts:
        for split in ["train", "val"]:
            counts[task][split] = len(
                (base / "game_20261202" / (task + "_" + split + ".txt"))
                .read_text(encoding="utf8")
                .splitlines()
            )
    for name in ["validation.json", "preparation.json"]:
        path = base / "game_20261202" / name
        if path.exists():
            backup(path, base, label)
        path.write_text(
            json.dumps(
                {
                    "current_cleaned_dataset": True,
                    **counts,
                    "native_source_regions": 13546,
                    "confirmed_invalid_rec_removed": 2,
                    "contaminated_det_train_rois_removed": 2,
                    "historical_training_counts": {"rec_val": 1313, "det_train": 2165},
                    "detection_geometry_not_fully_certified": True,
                },
                indent=2,
            ),
            encoding="utf8",
        )
    review = base / "game_review_20261204/preparation.json"
    if review.exists():
        info = json.loads(review.read_text(encoding="utf8"))
        info.update(
            validation_unchanged=False,
            validation_count=1311,
            validation_cleanup_exclusions=2,
        )
        review.write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8"
        )
    print(label, counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paddle-root", type=Path)
    args = parser.parse_args()
    clean(ROOT / "dataset/warframe", "published")
    if args.paddle_root:
        clean(args.paddle_root / "train_data/warframe", "paddle")
    base = ROOT / "benchmark-data"
    for relative in BAD_BENCH:
        path = (base / relative).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError(path)
        if path.exists():
            backup(path, base, "benchmark")
            path.unlink()
    index = base / "recognition.jsonl"
    if not index.exists():
        return
    rows = [json.loads(s) for s in index.read_text(encoding="utf8").splitlines()]
    backup(index, base, "benchmark")
    index.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in rows
            if r["image"] not in BAD_BENCH
        ),
        encoding="utf8",
    )
    metadata = ROOT / "benchmarks/data-manifest.json"
    info = json.loads(metadata.read_text(encoding="utf8"))
    info["recognition"] = len(rows) - sum(r["image"] in BAD_BENCH for r in rows)
    info["indexes"]["recognition.jsonl"] = hashlib.sha256(
        index.read_bytes()
    ).hexdigest()
    info["cleanup"] = (
        "Two independently confirmed truncated/occluded recognition samples physically removed; detector validation and full frames unchanged."
    )
    metadata.write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

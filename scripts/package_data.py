"""Package every image referenced by the original/review training and validation indexes."""

import argparse
import hashlib
import json
import zipfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plan(paddle):
    base = paddle / "train_data/warframe"
    indexes = {
        split: [
            base / "game_20261202" / (task + "_" + split + ".txt")
            for task in ("rec", "det")
        ]
        + [base / "game_review_20261204" / ("rec_" + split + ".txt")]
        for split in ("train", "val")
    }
    groups = {}
    counts = {}
    metadata = [
        base / "game_20261202/game_dict.txt",
        base / "warframe_riven_dict_full.txt",
    ]
    for folder in ("game_20261202", "game_review_20261204"):
        metadata.extend(
            p
            for p in (base / folder).iterdir()
            if p.is_file() and p.suffix in (".json", ".jsonl", ".txt")
        )
    metadata = sorted(set(metadata))
    for split in ("train", "val"):
        paths = set()
        counts[split] = {}
        for index in indexes[split]:
            rows = index.read_text(encoding="utf8").splitlines()
            counts[split][index.relative_to(base).as_posix()] = len(rows)
            paths.update(base / row.split("\t", 1)[0] for row in rows)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        from cleanup_dataset import BAD_REC, BAD_DET, BAD_NATIVE

        forbidden = {base / p for p in BAD_REC | BAD_DET | BAD_NATIVE}
        if paths & forbidden or any(p.exists() for p in forbidden):
            raise ValueError(
                "Confirmed invalid samples still present; run cleanup_dataset.py first"
            )
        entries = {
            path: "dataset/warframe/" + path.relative_to(base).as_posix()
            for path in sorted(paths | set(metadata))
        }
        groups["training-data.zip" if split == "train" else "validation-data.zip"] = (
            entries
        )
    groups["source-crops.zip"] = {
        p: "dataset/warframe/" + p.relative_to(base).as_posix()
        for p in sorted((base / "game_20261202/native-crops").rglob("*.png"))
    }
    checkpoints = [
        "pretrain_models/warframe_game_rec_init.pdparams",
        "output/warframe_det_finetune/best_accuracy.pdparams",
        "output/warframe_game_rec/best_accuracy.pdparams",
        "output/warframe_game_det/best_accuracy.pdparams",
        "output/warframe_review_rec/best_accuracy.pdparams",
    ]
    groups["training-checkpoints.zip"] = {
        paddle / name: "training-checkpoints/" + name for name in checkpoints
    }
    return groups, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paddle-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "local/release-v0.2.1")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--wait-for-comparison", action="store_true")
    args = parser.parse_args()
    if args.wait_for_comparison:
        deadline = time.monotonic() + 7200
        while True:
            status = json.loads(
                (ROOT / "local/comparison-status.json").read_text(encoding="utf8")
            )
            if status.get("ok"):
                break
            if status.get("stage") == "failed" or time.monotonic() > deadline:
                raise RuntimeError("Comparison failed or exceeded wait deadline")
            time.sleep(15)
    groups, counts = plan(args.paddle_root)
    print(
        json.dumps(
            {
                "indexes": counts,
                "groups": {
                    name: {
                        "files": len(entries),
                        "source_bytes": sum(p.stat().st_size for p in entries),
                    }
                    for name, entries in groups.items()
                },
            },
            indent=2,
        ),
        flush=True,
    )
    if args.plan_only:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "release": "v0.2.1",
        "indexes": counts,
        "assets": {},
        "scope": "Every directly referenced image in original/review rec and det indexes, exact original labels, dictionaries, provenance metadata, all native source crops, and initialization/final training weights. Full-screen benchmark frames are supplied separately by benchmark-data.zip.",
    }
    for name, entries in groups.items():
        archive = args.output / name
        with zipfile.ZipFile(
            archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True
        ) as z:
            files = []
            for path, relative in entries.items():
                z.write(path, relative)
                files.append(
                    {
                        "path": relative,
                        "bytes": path.stat().st_size,
                        "sha256": sha(path),
                    }
                )
            z.writestr(
                "package-index/" + name + ".json", json.dumps(files, ensure_ascii=False)
            )
        digest = sha(archive)
        archive.with_name(name + ".sha256").write_text(
            digest + "  " + name + "\n", encoding="utf8"
        )
        manifest["assets"][name] = {
            "sha256": digest,
            "bytes": archive.stat().st_size,
            "files": len(entries),
            "url": "https://github.com/nekox41/Warframe-PPOCR/releases/download/v0.2.1/"
            + name,
        }
        print(name, archive.stat().st_size, digest, flush=True)
    (args.output / "data-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()

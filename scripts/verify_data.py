"""Verify published image indexes, dictionary coverage and annotation structure."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "dataset/warframe")
    parser.add_argument("--decode-images", action="store_true")
    args = parser.parse_args()
    from cleanup_dataset import BAD_REC, BAD_NATIVE, BAD_DET

    for relative in BAD_REC | BAD_NATIVE | BAD_DET:
        if (args.data / relative).exists():
            raise ValueError("Confirmed invalid sample remains: " + relative)
    manifest = json.loads((ROOT / "datasets/manifest.json").read_text(encoding="utf8"))
    characters = set(
        (args.data / "game_20261202/game_dict.txt")
        .read_text(encoding="utf8")
        .splitlines()
    ) | {" "}
    counts, images = {}, set()
    for split, indexes in manifest["indexes"].items():
        for name, expected in indexes.items():
            rows = (args.data / name).read_text(encoding="utf8").splitlines()
            if len(rows) != expected:
                raise ValueError("Index count mismatch: " + name)
            for row in rows:
                relative, label = row.split("\t", 1)
                path = (args.data / relative).resolve()
                if not path.is_relative_to(args.data.resolve()) or not path.is_file():
                    raise ValueError("Invalid or missing image: " + relative)
                images.add(path)
                if "/rec_" in name:
                    if not label or set(label) - characters:
                        raise ValueError("Recognition dictionary mismatch: " + label)
                else:
                    for entry in json.loads(label):
                        points = np.asarray(entry["points"])
                        if (
                            points.ndim != 2
                            or points.shape[1] != 2
                            or not np.isfinite(points).all()
                        ):
                            raise ValueError("Invalid detection polygon: " + relative)
            counts[name] = len(rows)
    if args.decode_images:
        for path in images:
            if cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR) is None:
                raise ValueError("Cannot decode image: " + str(path))
    print(
        json.dumps(
            {
                "passed": True,
                "counts": counts,
                "unique_referenced_images": len(images),
                "decoded": args.decode_images,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

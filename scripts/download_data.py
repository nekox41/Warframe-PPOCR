"""Download and verify complete published training/validation assets."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "training": "training-data.zip",
    "validation": "validation-data.zip",
    "sources": "source-crops.zip",
    "checkpoints": "training-checkpoints.zip",
}


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def install(name, info):
    cache = ROOT / "local/downloads"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / name
    if not archive.exists() or sha(archive) != info["sha256"]:
        partial = archive.with_suffix(".part")
        print("Downloading", name, flush=True)
        urllib.request.urlretrieve(info["url"], partial)
        if sha(partial) != info["sha256"]:
            raise ValueError("Download checksum mismatch: " + name)
        partial.replace(archive)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            target = (ROOT / entry.filename).resolve()
            if (
                not target.is_relative_to(ROOT.resolve())
                or entry.filename.split("/")[0]
                not in ("dataset", "training-checkpoints", "package-index")
                or (entry.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe archive entry: " + entry.filename)
        files = json.loads(z.read("package-index/" + name + ".json"))
        members = set(z.namelist())
        for row in files:
            target = (ROOT / row["path"]).resolve()
            if not target.is_relative_to(ROOT.resolve()) or row["path"] not in members:
                raise ValueError("Unsafe package index entry: " + row["path"])
            if target.exists():
                if sha(target) != row["sha256"]:
                    raise ValueError(
                        "Existing local file differs; preserve or move it first: "
                        + str(target)
                    )
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(row["path"]) as src, target.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            if sha(target) != row["sha256"]:
                raise ValueError("Extracted file checksum mismatch: " + row["path"])
    print("Verified", name, len(files), "files", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=list(GROUPS),
        default=["training", "validation", "checkpoints"],
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Also include source crops and the full-frame benchmark fixtures",
    )
    args = parser.parse_args()
    manifest = json.loads((ROOT / "datasets/manifest.json").read_text(encoding="utf8"))
    for group in GROUPS if args.all else args.groups:
        name = GROUPS[group]
        install(name, manifest["assets"][name])
    if args.all:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/download_benchmark.py")],
            check=True,
            cwd=ROOT,
        )


if __name__ == "__main__":
    main()

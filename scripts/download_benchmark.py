"""Download the versioned, SHA256-verified validation fixture archive from GitHub Releases."""

import hashlib, urllib.request, zipfile, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/nekox41/Warframe-PPOCR/releases/download/v0.2.1/"
expected = (
    urllib.request.urlopen(BASE + "benchmark-data.zip.sha256")
    .read()
    .decode()
    .split()[0]
)
with tempfile.TemporaryDirectory() as temp:
    archive = Path(temp) / "benchmark-data.zip"
    urllib.request.urlretrieve(BASE + archive.name, archive)
    assert (
        hashlib.sha256(archive.read_bytes()).hexdigest() == expected
    ), "Archive checksum mismatch"
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            destination = (ROOT / name).resolve()
            assert destination.is_relative_to(ROOT.resolve()) and name.startswith(
                "benchmark-data/"
            ), name
        z.extractall(ROOT)
from cleanup_dataset import BAD_BENCH

for relative in BAD_BENCH:
    obsolete = (ROOT / "benchmark-data" / relative).resolve()
    if not obsolete.is_relative_to((ROOT / "benchmark-data").resolve()):
        raise ValueError(relative)
    obsolete.unlink(missing_ok=True)
print("Verified benchmark data available at", ROOT / "benchmark-data")

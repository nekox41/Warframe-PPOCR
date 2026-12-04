"""Verify exact artifact checksums and real ONNX inference on the three demo domains."""

import hashlib, json, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from warframe_ocr import load_engine

manifest = json.loads((ROOT / "models/manifest.json").read_text(encoding="utf8"))
assert manifest["smoke_only"] is False
for task in ("rec", "det"):
    assert (
        hashlib.sha256((ROOT / "models" / (task + ".onnx")).read_bytes()).hexdigest()
        == manifest["models"][task]["sha256"]
    )
engine = load_engine()
for name, anchor in (
    ("riven.png", "伤害"),
    ("relic-rewards.png", "Prime"),
    ("inventory.png", "Prime"),
):
    image = cv2.imdecode(
        np.fromfile(ROOT / "examples" / name, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    result = engine(image)
    assert result.boxes is not None and np.isfinite(result.boxes).all(), name
    assert any(anchor in text for text in result.txts), name
    assert len(result.boxes) == len(result.txts) == len(result.scores)
    print(name, len(result.txts), "regions; anchor present")
print("Tiny ONNX / RapidOCR smoke test passed")

# The original riven regression has a clipped final 'n' with tight context.
# Recognition-only context must fix it while preserving detector coordinates.
riven = cv2.imdecode(
    np.fromfile(ROOT / "examples/riven.png", dtype=np.uint8), cv2.IMREAD_COLOR
)
tight = load_engine(crop_scale=1.0)(riven)
context = load_engine(crop_scale=1.1)(riven)
assert any("鳄神Crita-visican" == "".join(text.split()) for text in context.txts)
assert np.array_equal(
    tight.boxes, context.boxes
), "Recognition context changed detection coordinates"
print("Recognition context / original-coordinate regression passed")

"""Warframe-specific tiny OCR models for RapidOCR."""

from pathlib import Path
import json
from rapidocr import EngineType, OCRVersion
from .context import ContextRapidOCR


def load_engine(model_dir=None, threads=4, crop_scale=1.0):
    root = (
        Path(model_dir) if model_dir else Path(__file__).resolve().parents[1] / "models"
    )
    params = {
        "Global.use_cls": False,
        "Global.text_score": 0.5,
        "Global.max_side_len": 4096,
        "Global.min_side_len": 16,
        "Global.log_level": "warning",
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_path": str(root / "det.onnx"),
        "Rec.model_path": str(root / "rec.onnx"),
        "Rec.rec_keys_path": str(root / "keys.txt"),
        "Det.limit_type": "max",
        "Det.limit_side_len": 2560,
        "Det.mean": [0.485, 0.456, 0.406],
        "Det.std": [0.229, 0.224, 0.225],
        "Det.thresh": 0.2,
        "Det.box_thresh": 0.4,
        "Det.unclip_ratio": 1.4,
        "Det.use_dilation": False,
        "Rec.rec_img_shape": [3, 48, 480],
        "Rec.rec_batch_num": 8,
    }
    engine = ContextRapidOCR(params=params, crop_scale=crop_scale)
    engine._load_det_model()
    engine._load_rec_model()
    expected = len((root / "keys.txt").read_text(encoding="utf8").splitlines()) + 2
    if len(engine.text_rec.postprocess_op.character) != expected:
        raise ValueError("CTC dictionary does not match model output")
    return engine

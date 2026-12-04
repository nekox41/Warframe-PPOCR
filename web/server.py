"""Local Warframe OCR viewer using the trained RapidOCR tiny ONNX bundle."""

import base64
import binascii
import hashlib
import json
import math
import mimetypes
import os
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
from rapidocr import EngineType, OCRVersion, RapidOCR
from rapidocr.ch_ppocr_rec.typings import TextRecInput

WEB_DIR = Path(__file__).resolve().parent
PROJECT_DIR = WEB_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))
from warframe_ocr.context import ContextRapidOCR

CROP_SCALE = float(os.environ.get("WF_OCR_CROP_SCALE", "1.1"))
MODEL_DIR = Path(os.environ.get("WF_OCR_MODELS", str(PROJECT_DIR / "models"))).resolve()
DATA = PROJECT_DIR / "examples"
SAMPLES = {
    "紫卡示例.png": DATA / "riven.png",
    "遗物奖励示例.png": DATA / "relic-rewards.png",
    "仓库示例.png": DATA / "inventory.png",
}


def bounded(req, key, default, low, high, integer=False):
    value = float(req.get(key, default))
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{key} 必须介于 {low} 和 {high} 之间")
    return int(value) if integer else value


class Predictor:
    def __init__(self, threads):
        params = json.loads(
            (MODEL_DIR / "rapidocr_params.json").read_text(encoding="utf8")
        )
        params.update(
            {
                "Det.model_path": str(MODEL_DIR / "det.onnx"),
                "Rec.model_path": str(MODEL_DIR / "rec.onnx"),
                "Rec.rec_keys_path": str(MODEL_DIR / "keys.txt"),
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Rec.ocr_version": OCRVersion.PPOCRV6,
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )
        self.engine = ContextRapidOCR(params=params, crop_scale=CROP_SCALE)
        self.lock = threading.Lock()
        self.threads = threads
        self.engine._load_det_model()
        self.engine._load_rec_model()
        assert (
            len(self.engine.text_rec.postprocess_op.character)
            == MANIFEST["ctc_classes"]
        ), "CTC 字典与模型不匹配"
        self.engine.text_det(np.zeros((480, 640, 3), dtype=np.uint8))
        self.engine.text_rec(TextRecInput(img=[np.zeros((48, 480, 3), dtype=np.uint8)]))

    def predict(self, image, req):
        threshold = bounded(req, "det_db_thresh", 0.2, 0.05, 0.8)
        box_threshold = bounded(req, "det_db_box_thresh", 0.4, 0.05, 0.95)
        unclip = bounded(req, "det_db_unclip_ratio", 1.4, 1, 3)
        score = bounded(req, "drop_score", 0.5, 0, 1)
        limit = bounded(req, "det_limit_side_len", 2560, 640, 4096, True)
        queued = time.perf_counter()
        with self.lock:
            start = time.perf_counter()
            self.engine.text_det.limit_side_len = limit
            self.engine.text_det.postprocess_op.thresh = threshold
            result = self.engine(
                image, text_score=score, box_thresh=box_threshold, unclip_ratio=unclip
            )
            total_ms = (time.perf_counter() - start) * 1000
        items = []
        if result.boxes is not None:
            for index, (box, text, confidence) in enumerate(
                zip(result.boxes, result.txts, result.scores), 1
            ):
                items.append(
                    {
                        "id": index,
                        "box": np.round(box, 2).tolist(),
                        "text": text,
                        "score": round(float(confidence), 5),
                    }
                )
        times = list(result.elapse_list or [])
        ms = lambda x: round(float(x or 0) * 1000, 2)
        return {
            "device": f"RapidOCR · ONNX CPU · {self.threads}线程",
            "model": "Warframe PP-OCRv6 tiny",
            "recognition_crop_scale": CROP_SCALE,
            "width": image.shape[1],
            "height": image.shape[0],
            "det_ms": ms(times[0]) if times else 0,
            "rec_ms": ms(times[-1]) if len(times) > 1 else 0,
            "total_ms": round(total_ms, 2),
            "queue_ms": round((start - queued) * 1000, 2),
            "items": items,
        }


MANIFEST = {}
ENGINES = {}
ENGINE_LOCK = threading.Lock()


def get_engine(threads):
    if threads not in (2, 4, 8, 12):
        raise ValueError("请选择 2、4、8 或 12 个 CPU 线程")
    with ENGINE_LOCK:
        if threads not in ENGINES:
            ENGINES[threads] = Predictor(threads)
        return ENGINES[threads]


class Handler(BaseHTTPRequestHandler):
    def json(self, status, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def file(self, path):
        if not path.is_file():
            self.send_error(404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type",
            mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self.file(WEB_DIR / "index.html")
        elif path == "/api/health":
            self.json(
                200,
                {
                    "ok": True,
                    "engine": "RapidOCR / ONNX Runtime CPU",
                    "model": MANIFEST["architecture"],
                    "dictionary_characters": MANIFEST["dictionary_characters"],
                    "rec_image_shape": [3, 48, 480],
                    "trained": not MANIFEST["smoke_only"],
                    "recognition_crop_scale": CROP_SCALE,
                },
            )
        elif path == "/api/samples":
            self.json(
                200,
                {"samples": [name for name, file in SAMPLES.items() if file.is_file()]},
            )
        elif path.startswith("/api/sample/") and unquote(path[12:]) in SAMPLES:
            self.file(SAMPLES[unquote(path[12:])])
        else:
            self.send_error(404)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/ocr":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 50 * 1024 * 1024:
                raise ValueError("图片请求过大或为空（最大 50 MB）")
            req = json.loads(self.rfile.read(size))
            if not isinstance(req, dict) or not isinstance(req.get("image"), str):
                raise ValueError("请求缺少图片")
            data = (
                req["image"].split(",", 1)[-1]
                if req["image"].startswith("data:")
                else req["image"]
            )
            raw = base64.b64decode(data, validate=True)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("无法读取图片，请选择 PNG、JPG 或 WebP 图片")
            threads = bounded(req, "cpu_threads", 4, 2, 12, True)
            self.json(200, get_engine(threads).predict(image, req))
        except (ValueError, KeyError, TypeError, binascii.Error) as error:
            self.json(400, {"error": str(error)})
        except Exception as error:
            self.log_error("OCR failed: %s", error)
            self.json(500, {"error": "识别失败：" + str(error)})


def main():
    global MANIFEST
    MANIFEST = json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf8"))
    if MANIFEST.get("smoke_only", True):
        raise RuntimeError("需要最终训练模型，不能加载导出测试模型")
    for task in ("det", "rec"):
        path = MODEL_DIR / f"{task}.onnx"
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == MANIFEST["models"][task]["sha256"]
        ), f"{task} 模型校验失败"
    get_engine(4)
    host = os.environ.get("WF_OCR_HOST", "127.0.0.1")
    port = int(os.environ.get("WF_OCR_PORT", "8765"))
    with ThreadingHTTPServer((host, port), Handler) as server:
        print(f"Warframe RapidOCR ready: http://{host}:{port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

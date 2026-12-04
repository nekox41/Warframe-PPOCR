"""Read text from an image with the bundled tiny ONNX models."""

import argparse, json
import cv2, numpy as np
from warframe_ocr import load_engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--crop-scale", type=float, default=1.0)
    args = parser.parse_args()
    image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error("Unable to decode image")
    result = load_engine(threads=args.threads, crop_scale=args.crop_scale)(image)
    items = []
    if result.boxes is not None:
        for box, text, score in zip(result.boxes, result.txts, result.scores):
            items.append({"text": text, "score": float(score), "box": box.tolist()})
    print(
        json.dumps(
            {"items": items, "elapse_seconds": result.elapse_list},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

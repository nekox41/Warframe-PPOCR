"""Read text from an image with the bundled tiny ONNX models."""

import argparse, json, sys
import cv2, numpy as np
from warframe_ocr import load_engine
from warframe_ocr.reward_region import (
    crop_reward_region,
    screen_boxes,
    group_reward_lines,
)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--crop-scale", type=float, default=1.0)
    parser.add_argument("--scene", choices=["full", "rewards"], default="full")
    parser.add_argument("--players", type=int, choices=[2, 3, 4], default=4)
    args = parser.parse_args()
    image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error("Unable to decode image")
    input_image, crop_box = (
        crop_reward_region(image) if args.scene == "rewards" else (image, None)
    )
    result = load_engine(threads=args.threads, crop_scale=args.crop_scale)(input_image)
    rewards = None
    if crop_box is not None and result.boxes is not None:
        rewards = group_reward_lines(
            result.boxes, result.txts, input_image.shape[1], args.players
        )
        result.boxes = screen_boxes(result.boxes, crop_box)
    items = []
    if result.boxes is not None:
        for box, text, score in zip(result.boxes, result.txts, result.scores):
            items.append({"text": text, "score": float(score), "box": box.tolist()})
    print(
        json.dumps(
            {
                "items": items,
                "elapse_seconds": result.elapse_list,
                "scene": args.scene,
                "source_resolution": [image.shape[1], image.shape[0]],
                "input_resolution": [input_image.shape[1], input_image.shape[0]],
                "crop_box": crop_box,
                "rewards": rewards,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

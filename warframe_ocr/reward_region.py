"""Fixed normalized reward-name strip, derived from the supplied four-player example."""

import math

# Reference matched to approximately [633,527,1914,613] on 2560x1440.
# A small fixed safety margin preserves the first/last glyph and both text rows.
# This geometry is independent of labels and OCR predictions.
REWARD_REGION = (0.245, 0.36, 0.755, 0.43)


def crop_reward_region(image):
    """Crop a full screenshot; an already cropped reward strip goes straight to OCR."""
    height, width = image.shape[:2]
    left, top, right, bottom = REWARD_REGION
    box = (
        math.floor(left * width),
        math.floor(top * height),
        math.ceil(right * width),
        math.ceil(bottom * height),
    )
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2].copy(), box


def screen_boxes(boxes, crop_box):
    """Convert ROI-local line boxes back to original screenshot coordinates."""
    result = boxes.copy()
    result[..., 0] += crop_box[0]
    result[..., 1] += crop_box[1]
    return result


def group_reward_lines(boxes, texts, roi_width, players=4):
    """Group detected text rows by fixed reward-column centers, with no name dictionary."""
    if players not in (2, 3, 4):
        raise ValueError("players must be 2, 3 or 4")
    columns = [[] for _ in range(players)]
    slot_width = roi_width / 4
    active_left = (4 - players) * slot_width / 2
    for box, text in zip(boxes, texts):
        center_x = float(box[:, 0].mean())
        slot = max(0, min(players - 1, int((center_x - active_left) / slot_width)))
        columns[slot].append((float(box[:, 1].mean()), text.strip()))
    return [" ".join(text for _, text in sorted(rows)) for rows in columns]

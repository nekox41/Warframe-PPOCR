"""Recognition context for RapidOCR 3.10 line boxes."""

import numpy as np
from rapidocr import RapidOCR
from rapidocr.main import get_rotate_crop_image


class ContextRapidOCR(RapidOCR):
    """Add recognition context without changing reported detection coordinates."""

    def __init__(self, *args, crop_scale=1.0, **kwargs):
        if not 1.0 <= crop_scale <= 1.25:
            raise ValueError("crop_scale must be between 1.0 and 1.25")
        self.crop_scale = crop_scale
        super().__init__(*args, **kwargs)

    def crop_text_regions(self, img, det_boxes):
        if self.crop_scale == 1.0:
            return super().crop_text_regions(img, det_boxes)
        if self.return_word_box:
            raise ValueError("Recognition context currently supports line boxes only")
        crops = []
        for source in det_boxes:
            box = np.asarray(source, dtype=np.float32).copy()
            center = box.mean(axis=0)
            box = (box - center) * self.crop_scale + center
            box[:, 0] = np.clip(box[:, 0], 0, img.shape[1] - 1)
            box[:, 1] = np.clip(box[:, 1], 0, img.shape[0] - 1)
            crops.append(get_rotate_crop_image(img, box))
        return crops

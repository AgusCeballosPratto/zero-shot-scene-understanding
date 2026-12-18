"""[EVAL] Mask-level evaluation helpers."""

from __future__ import annotations

import cv2
import numpy as np

from scene_understanding.io.rle import rle_decode


def mask_iou(rle1: dict, rle2: dict) -> float:
    m1, m2 = rle_decode(rle1), rle_decode(rle2)
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def polygon_to_mask(segmentation, h, w):
    """Rasterize COCO polygons (GT) into a boolean (h, w) mask."""
    m = np.zeros((h, w), dtype=np.uint8)
    for poly in segmentation:
        pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
        cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)

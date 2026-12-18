"""Box geometry helpers. Boxes are COCO ``[x, y, w, h]`` unless stated otherwise."""

from __future__ import annotations


def xywh_to_xyxy(b):
    x, y, w, h = b
    return x, y, x + w, y + h


def box_iou(b1, b2):
    x1, y1, x2, y2 = xywh_to_xyxy(b1)
    X1, Y1, X2, Y2 = xywh_to_xyxy(b2)
    ix1, iy1 = max(x1, X1), max(y1, Y1)
    ix2, iy2 = min(x2, X2), min(y2, Y2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    a1 = max(0, x2 - x1) * max(0, y2 - y1)
    a2 = max(0, X2 - X1) * max(0, Y2 - Y1)
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def _box_iom_and_scale_ratio(b1, b2):
    """Return ``(inter / min(area1, area2), min(area1, area2) / max(area1, area2))``."""
    x1, y1, x2, y2 = xywh_to_xyxy(b1)
    X1, Y1, X2, Y2 = xywh_to_xyxy(b2)
    ix1, iy1 = max(x1, X1), max(y1, Y1)
    ix2, iy2 = min(x2, X2), min(y2, Y2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    a1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a2 = max(0.0, X2 - X1) * max(0.0, Y2 - Y1)
    min_a, max_a = min(a1, a2), max(a1, a2)
    if min_a <= 0 or max_a <= 0:
        return 0.0, 0.0
    return inter / min_a, min_a / max_a

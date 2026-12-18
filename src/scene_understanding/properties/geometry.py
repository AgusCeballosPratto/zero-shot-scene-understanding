"""Geometric properties of a binary mask: area, centroid, bbox, 3x3 grid position, size bucket."""

from __future__ import annotations

import numpy as np

GRID = ["top_left", "top_center", "top_right", "middle_left", "center", "middle_right",
        "bottom_left", "bottom_center", "bottom_right"]


def mask_area(mask: np.ndarray) -> int:
    return int(mask.sum())


def mask_area_ratio(mask: np.ndarray) -> float:
    h, w = mask.shape
    return mask_area(mask) / (h * w)


def mask_centroid(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [float("nan"), float("nan")]
    return [float(xs.mean()), float(ys.mean())]


def mask_bbox(mask: np.ndarray) -> list[float]:
    """xywh bbox derived from the mask (may differ slightly from the detector's box)."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return [float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1)]


def grid_position(cx: float, cy: float, w: int, h: int) -> str:
    col = min(2, int(cx / (w / 3)))
    row = min(2, int(cy / (h / 3)))
    return GRID[row * 3 + col]


def size_bucket(area_ratio: float, size_thresholds: dict) -> str:
    """``size_thresholds``: ``config["properties"]["size_thresholds_rel_area"]``."""
    thr = size_thresholds
    if area_ratio < thr["small"]:
        return "small"
    if area_ratio > thr["large"]:
        return "large"
    return "medium"


def geometry_properties(mask: np.ndarray, size_thresholds: dict) -> dict:
    """[PIPELINE] Derived ONLY from the predicted mask, never from GT."""
    h, w = mask.shape
    area = mask_area(mask)
    area_ratio = area / (h * w)
    cx, cy = mask_centroid(mask)
    return {
        "area": area, "area_ratio": area_ratio, "centroid": [cx, cy],
        "bbox": mask_bbox(mask), "position": grid_position(cx, cy, w, h),
        "size": size_bucket(area_ratio, size_thresholds),
    }

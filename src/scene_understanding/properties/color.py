"""Dominant colour of a masked region: k-means on the RGB pixels, named by nearest palette colour
in CIELAB (perceptually more uniform than RGB)."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import KMeans

from scene_understanding.config import SEED

PALETTE_RGB = {
    "black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128),
    "red": (200, 30, 30), "orange": (230, 120, 20), "yellow": (220, 200, 40),
    "green": (40, 140, 60), "cyan": (40, 160, 160), "blue": (30, 70, 180),
    "purple": (120, 50, 150), "pink": (220, 120, 170), "brown": (110, 70, 40),
}
_PALETTE_LAB = {
    name: cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
    for name, rgb in PALETTE_RGB.items()
}


def _nearest_palette_color(rgb) -> str:
    lab = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
    return min(_PALETTE_LAB, key=lambda name: np.sum((lab - _PALETTE_LAB[name]) ** 2))


def dominant_color(image_rgb: np.ndarray, mask: np.ndarray, k: int = 3) -> dict:
    """[PIPELINE] k-means over the RGB pixels inside the mask; dominant colour = largest cluster,
    mapped to the fixed palette by distance in Lab."""
    pixels = image_rgb[mask]
    if len(pixels) == 0:
        return {"dominant_rgb": None, "dominant_color_name": None}
    if len(pixels) > 500:
        step = len(pixels) // 500
        pixels = pixels[::step][:500]
    k_eff = min(k, len(np.unique(pixels.reshape(-1, 3), axis=0)))
    km = KMeans(n_clusters=max(1, k_eff), n_init=2, random_state=SEED).fit(pixels.astype(float))
    counts = np.bincount(km.labels_)
    dom_rgb = km.cluster_centers_[counts.argmax()]
    return {
        "dominant_rgb": [round(float(v), 1) for v in dom_rgb],
        "dominant_color_name": _nearest_palette_color(tuple(int(v) for v in dom_rgb)),
    }

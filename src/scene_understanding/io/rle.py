"""Uncompressed, column-major (COCO-style) run-length encoding of binary masks.

This is the mask format required by the competition's SceneJSON schema.
"""

from __future__ import annotations

import numpy as np


def rle_encode(mask: np.ndarray) -> dict:
    """Encode a boolean (H, W) mask as ``{"size": [H, W], "counts": [...]}``.

    Same convention as COCO uncompressed RLE: the mask is flattened in Fortran order (column by
    column) and ``counts`` alternates run lengths ALWAYS starting with zeros (if the first pixel
    is 1, ``counts[0] == 0``).
    """
    m = np.asarray(mask).astype(bool)
    if m.ndim != 2:
        raise ValueError(f"Mask must be 2D, got shape={m.shape}")
    h, w = m.shape
    flat = m.flatten(order="F").astype(np.uint8)
    if flat.size == 0:
        return {"size": [int(h), int(w)], "counts": []}
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    runs = np.diff(bounds).tolist()
    if flat[0] == 1:
        runs = [0] + runs
    return {"size": [int(h), int(w)], "counts": [int(r) for r in runs]}


def rle_decode(rle: dict) -> np.ndarray:
    """Decode ``{"size": [H, W], "counts": [...]}`` into a boolean (H, W) mask."""
    h, w = (int(v) for v in rle["size"])
    counts = [int(c) for c in rle["counts"]]
    if sum(counts) != h * w:
        raise ValueError(f"sum(counts)={sum(counts)} != H*W={h * w}")
    values = np.zeros(len(counts), dtype=np.uint8)
    values[1::2] = 1
    flat = np.repeat(values, counts)
    return flat.reshape((h, w), order="F").astype(bool)


def rle_area(rle: dict) -> int:
    """Number of foreground pixels, without decoding."""
    return int(sum(rle["counts"][1::2]))

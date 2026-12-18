"""Mask clean-up and duplicate resolution. Pure functions (no model)."""

from __future__ import annotations

import cv2
import numpy as np

from scene_understanding.detection.boxes import box_iou


def _postprocess_mask(mask: np.ndarray, box_xywh, postprocess: dict) -> np.ndarray:
    """Clip to the prompt box, drop tiny connected components and close small holes.

    ``postprocess``: ``config["segment"]["postprocess"]``.
    """
    pp = postprocess
    m = mask.astype(bool)
    if pp.get("clip_to_box"):
        x, y, w, h = [int(round(v)) for v in box_xywh]
        clip = np.zeros_like(m)
        clip[max(0, y):y + h, max(0, x):x + w] = True
        m = m & clip
    if pp.get("min_component_px", 0) > 0:
        n, labels = cv2.connectedComponents(m.astype(np.uint8))
        for lbl in range(1, n):
            comp = labels == lbl
            if comp.sum() < pp["min_component_px"]:
                m[comp] = False
    if pp.get("fill_holes"):
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    return m


def _resolve_duplicate_masks(detections: list[dict], out_masks: list[np.ndarray]) -> list[np.ndarray]:
    """Prevent two detections of the same category from claiming the same mask.

    Detections are visited by descending score. If a mask almost fully overlaps an already kept one
    (mask IoU >= 0.88) and the boxes overlap, it either keeps only its exclusive part (when that part
    is >= 40% of its area) or is zeroed as a duplicate (so ``build_scene`` and the mask evaluator
    drop it via ``m.sum() == 0``). Moderate overlaps (IoU >= 0.75) are trimmed the same way.
    Modifies and returns ``out_masks``.
    """
    order = sorted(range(len(detections)), key=lambda idx: -detections[idx]["score"])
    kept_by_cat = {}
    for idx in order:
        cid = detections[idx]["category_id"]
        m = out_masks[idx]
        m_area = m.sum()
        if m_area == 0:
            continue
        is_dup = False
        for prev_m, prev_box in kept_by_cat.get(cid, []):
            inter = np.logical_and(m, prev_m).sum()
            union = np.logical_or(m, prev_m).sum()
            m_iou = (inter / union) if union > 0 else 0.0
            if m_iou >= 0.88 and box_iou(detections[idx]["bbox"], prev_box) >= 0.45:
                diff_m = np.logical_and(m, ~prev_m)
                if diff_m.sum() >= 0.40 * m_area:
                    m = diff_m
                else:
                    is_dup = True
                    break
            elif m_iou >= 0.75:
                diff_m = np.logical_and(m, ~prev_m)
                if diff_m.sum() >= 0.40 * m_area:
                    m = diff_m
        if is_dup:
            out_masks[idx] = np.zeros_like(m, dtype=bool)
        else:
            out_masks[idx] = m
            if m.sum() > 0:
                kept_by_cat.setdefault(cid, []).append((m, detections[idx]["bbox"]))
    return out_masks

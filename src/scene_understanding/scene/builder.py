"""Build a SceneJSON from detections and masks."""

from __future__ import annotations

import numpy as np

from scene_understanding.detection.boxes import box_iou
from scene_understanding.io.rle import rle_encode
from scene_understanding.properties.color import dominant_color
from scene_understanding.properties.geometry import geometry_properties
from scene_understanding.scene.relations import pairwise_relations

# Field-level provenance (observed vs. derived), stored under the extra key ``_provenance`` (the
# schema allows additional properties). Kept VERBATIM in Spanish, as in the graded submission, so
# the refactored pipeline reproduces submission.csv byte for byte.
_PROVENANCE = {
    "image": "observado (metadata del archivo de imagen)",
    "category_id": "observado (detector: consenso OWLv2 + YOLO-Worldv2, con equivalencias LVIS)",
    "confidence": "derivado (score de OWLv2 y/o YOLO-Worldv2 combinado en el consenso)",
    "bbox": "derivado (caja del detector ajustada con la mascara: 70% detector + 30% mascara, recortada a la imagen)",
    "mask": "observado (SAM2 con la caja del detector como prompt; recorte a la caja, cierre 3x3 y sin fragmentos chicos)",
    "centroid": "derivado (de la mascara)",
    "area_ratio": "derivado (de la mascara)",
    "position": "derivado (centroide de la mascara, grilla 3x3)",
    "size": "derivado (area_ratio, umbrales de CONFIG)",
    "dominant_color": "derivado (k-means sobre los pixeles RGB de la mascara, color mas cercano de la paleta en Lab; null si no se puede calcular)",
    "relations": "derivado (geometria de bboxes de los objetos ya derivados)",
}


def _clip_bbox_to_image(bbox_xywh, width: int, height: int) -> list[float]:
    x, y, w, h = bbox_xywh
    x0 = max(0.0, float(x))
    y0 = max(0.0, float(y))
    x1 = min(float(width), float(x) + float(w))
    y1 = min(float(height), float(y) + float(h))
    return [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]


def _refine_bbox_with_mask(det_bbox_xywh, mask: np.ndarray, width: int, height: int) -> list[float]:
    """Blend the detector box with the tight box of the SAM2 mask (70% detector + 30% SAM2) when
    their IoU >= 0.5: fixes loose detector edges without losing occluded parts."""
    clipped = _clip_bbox_to_image(det_bbox_xywh, width, height)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return clipped
    mx0, my0 = float(xs.min()), float(ys.min())
    mx1, my1 = float(xs.max() + 1), float(ys.max() + 1)
    mask_box = [mx0, my0, mx1 - mx0, my1 - my0]
    if box_iou(clipped, mask_box) >= 0.50:
        dx0, dy0, dw, dh = clipped
        dx1, dy1 = dx0 + dw, dy0 + dh
        nx0 = 0.7 * dx0 + 0.3 * mx0
        ny0 = 0.7 * dy0 + 0.3 * my0
        nx1 = 0.7 * dx1 + 0.3 * mx1
        ny1 = 0.7 * dy1 + 0.3 * my1
        return _clip_bbox_to_image([nx0, ny0, nx1 - nx0, ny1 - ny0], width, height)
    return clipped


def build_scene(image_id: str, width: int, height: int, image_rgb: np.ndarray,
                detections: list[dict], masks: list[np.ndarray], config: dict) -> dict:
    """[PIPELINE] ``image_id`` / ``width`` / ``height``: from the input image (NO GT).
    ``detections`` / ``masks``: output of the detector and segmenter. Returns a SceneJSON dict.

    Objects whose mask is empty after SAM2 post-processing are dropped (an ``area_ratio`` of 0 would
    fail schema validation and does not correspond to a real detected object).
    """
    size_thresholds = config["properties"]["size_thresholds_rel_area"]
    objects = []
    obj_idx = 0
    for det, mask in zip(detections, masks):
        if mask.sum() == 0:
            continue
        geom = geometry_properties(mask, size_thresholds)
        color = dominant_color(image_rgb, mask)
        refined_bbox = _refine_bbox_with_mask(det["bbox"], mask, width, height)
        objects.append({
            "id": f"obj_{obj_idx}",
            "category_id": det["category_id"],
            "confidence": round(float(det["score"]), 4),
            "bbox": [round(v, 2) for v in refined_bbox],
            "mask": rle_encode(mask),
            "centroid": [round(float(v), 2) for v in geom["centroid"]],
            "area_ratio": geom["area_ratio"],
            "position": geom["position"],
            "size": geom["size"],
            "dominant_color": color["dominant_color_name"],
        })
        obj_idx += 1

    relations = pairwise_relations(objects, width, height, config["properties"])

    return {
        "image": {"id": image_id, "width": int(width), "height": int(height)},
        "objects": objects,
        "relations": relations,
        "_provenance": dict(_PROVENANCE),
    }

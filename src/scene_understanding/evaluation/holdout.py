"""[EVAL] Detection and mask evaluation on a split of the development set (default: hold-out).

Ground truth is read here and passed explicitly to the evaluator; the detector and segmenter
being evaluated never see it. The only exception is the *oracle* run, where GT boxes are given
to SAM2 as prompts from the outside to separate detector errors from segmentation errors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene_understanding.evaluation.lvis import aggregate, evaluate_image
from scene_understanding.evaluation.masks import mask_iou, polygon_to_mask
from scene_understanding.io.data import load_image_rgb
from scene_understanding.io.rle import rle_decode, rle_encode


def gt_for_image(annotations: dict, image_id: int):
    """``(gts, neg_category_ids, not_exhaustive_category_ids)`` of one development image."""
    im = next(i for i in annotations["images"] if i["id"] == image_id)
    gts = [{"category_id": a["category_id"], "bbox": a["bbox"], "area": a["area"]}
           for a in annotations["annotations"] if a["image_id"] == image_id]
    return gts, im.get("neg_category_ids", []), im.get("not_exhaustive_category_ids", [])


def _image_path(data_dir: Path, annotations: dict, image_id: int) -> Path:
    im = next(i for i in annotations["images"] if i["id"] == image_id)
    return Path(data_dir) / "development" / "images" / im["file_name"]


def evaluate_detection(detector, data_dir: Path, annotations: dict, image_ids, score_threshold=None) -> dict:
    """Box-level LVIS evaluation (IoU >= 0.5). Returns ``aggregate(...)`` of the split."""
    results = []
    for iid in image_ids:
        img = load_image_rgb(_image_path(data_dir, annotations, iid))
        preds = detector(img, score_threshold=score_threshold)
        gts, neg_ids, noexh_ids = gt_for_image(annotations, iid)
        results.append(evaluate_image(preds, gts, neg_ids, noexh_ids))
    return aggregate(results)


def evaluate_segmentation(detector, segmenter, data_dir: Path, annotations: dict, image_ids,
                          use_gt_boxes: bool = False, score_threshold=None) -> dict:
    """Mask-level LVIS evaluation (mask IoU >= 0.5). With ``use_gt_boxes=True`` SAM2 is prompted
    with the GT boxes (oracle). Returns ``aggregate(...)`` plus ``mean_iou_tp``."""
    results, ious = [], []
    for iid in image_ids:
        im = next(i for i in annotations["images"] if i["id"] == iid)
        img = load_image_rgb(_image_path(data_dir, annotations, iid))
        gts, neg_ids, noexh_ids = gt_for_image(annotations, iid)
        if use_gt_boxes:
            dets = [{"category_id": g["category_id"], "score": 1.0, "bbox": g["bbox"]} for g in gts]
        else:
            dets = detector(img, score_threshold=score_threshold)
        masks = segmenter(img, dets)
        preds_rle = []
        for d, m in zip(dets, masks):
            if not use_gt_boxes and m.sum() == 0:
                continue
            encoded = rle_encode(m)
            assert np.array_equal(rle_decode(encoded), m), "RLE roundtrip failed on a real mask"
            preds_rle.append({"category_id": d["category_id"], "score": d["score"], "mask": encoded})
        img_anns = [a for a in annotations["annotations"] if a["image_id"] == iid]
        gts_rle = [{"category_id": g["category_id"],
                    "mask": rle_encode(polygon_to_mask(a["segmentation"], im["height"], im["width"]))}
                   for g, a in zip(gts, img_anns)]
        r = evaluate_image(preds_rle, gts_rle, neg_ids, noexh_ids, iou_fn=mask_iou, box_key="mask")
        results.append(r)
        ious.extend(t["iou"] for t in r["tp"])
    return {**aggregate(results), "mean_iou_tp": float(np.mean(ious)) if ious else None}

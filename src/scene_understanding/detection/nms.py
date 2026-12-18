"""Class-aware non-maximum suppression that preserves stacked instances."""

from __future__ import annotations

from scene_understanding.detection.boxes import _box_iom_and_scale_ratio, box_iou

# Categories that often appear stacked or side by side (books, plates, chairs, drawers...).
# They get a looser IoU threshold and a stricter containment rule so that real neighbouring
# instances are not suppressed as duplicates.
_CROWD_STACK_CIDS = {
    26,   # book
    57,   # plate
    59,   # curtain
    108,  # broccoli
    12,   # chair
    58,   # car
    54,   # bowl
    62,   # drawer
    3,    # pillow
}


def nms_per_class(detections, iou_threshold):
    """detections: ``list[{"category_id", "score", "bbox"}]``. Independent NMS per category_id.

    Suppresses duplicate boxes of the same object while preserving stacked instances
    (``_CROWD_STACK_CIDS``).
    """
    by_cat = {}
    for d in detections:
        by_cat.setdefault(d["category_id"], []).append(d)
    kept = []
    for cid, dets in by_cat.items():
        dets = sorted(dets, key=lambda d: -d["score"])
        chosen = []
        eff_iou_thr = max(iou_threshold, 0.56) if cid in _CROWD_STACK_CIDS else iou_threshold
        for d in dets:
            suppress = False
            for c in chosen:
                if box_iou(d["bbox"], c["bbox"]) >= eff_iou_thr:
                    suppress = True
                    break
                iom, scale_ratio = _box_iom_and_scale_ratio(d["bbox"], c["bbox"])
                if cid in _CROWD_STACK_CIDS:
                    if iom >= 0.80 and scale_ratio >= 0.50:
                        suppress = True
                        break
                else:
                    if iom >= 0.72 and scale_ratio >= 0.35:
                        suppress = True
                        break
            if not suppress:
                chosen.append(d)
        kept.extend(chosen)
    kept.sort(key=lambda d: -d["score"])
    return kept

"""[EVAL] LVIS-style evaluator (federated annotations).

Implements the four rules of the assignment for every (image, category) pair:

* **positive** category (annotated instances): unmatched predictions are FP, unmatched GT are FN;
* **verified absent** (``neg_category_ids``): every prediction is FP;
* **positive, not exhaustive** (``not_exhaustive_category_ids``): unmatched predictions are ignored,
  annotated instances are still evaluated;
* **not verified**: predictions are ignored (they count neither as TP nor FP).

Matching is greedy per class, predictions sorted by descending score, IoU >= threshold.
Ground truth is always received as an explicit argument; it is never read by the pipeline.
"""

from __future__ import annotations

from collections import defaultdict

from scene_understanding.detection.boxes import box_iou


def evaluate_image(predictions, gt_annotations, neg_category_ids, not_exhaustive_category_ids,
                   iou_fn=box_iou, iou_threshold=0.5, box_key="bbox"):
    """predictions / gt_annotations: ``list[{"category_id", box_key, ["score"]}]`` of ONE image.

    Returns ``{"tp", "fp", "fn", "ignored"}`` with the detail of every match.
    """
    neg = set(neg_category_ids)
    noexh = set(not_exhaustive_category_ids)

    gt_by_cat = defaultdict(list)
    for g in gt_annotations:
        gt_by_cat[g["category_id"]].append({"ann": g, "matched": False})
    preds_by_cat = defaultdict(list)
    for p in predictions:
        preds_by_cat[p["category_id"]].append(p)

    tp, fp, fn, ignored = [], [], [], []
    for cid in set(gt_by_cat) | set(preds_by_cat):
        gts = gt_by_cat.get(cid, [])
        preds = sorted(preds_by_cat.get(cid, []), key=lambda p: -p["score"])
        has_gt = len(gts) > 0
        is_negative = cid in neg
        is_not_exhaustive = cid in noexh

        for p in preds:
            best_iou, best_idx = 0.0, -1
            for idx, g in enumerate(gts):
                if g["matched"]:
                    continue
                v = iou_fn(p[box_key], g["ann"][box_key])
                if v >= iou_threshold and v > best_iou:
                    best_iou, best_idx = v, idx
            if best_idx >= 0:
                gts[best_idx]["matched"] = True
                tp.append({"category_id": cid, "pred": p, "gt": gts[best_idx]["ann"], "iou": best_iou})
            elif is_negative:
                fp.append({"category_id": cid, "pred": p, "reason": "negative_category"})
            elif is_not_exhaustive:
                ignored.append({"category_id": cid, "pred": p, "reason": "not_exhaustive_unmatched"})
            elif has_gt:
                fp.append({"category_id": cid, "pred": p, "reason": "positive_unmatched"})
            else:
                ignored.append({"category_id": cid, "pred": p, "reason": "not_verified"})

        for g in gts:
            if not g["matched"]:
                fn.append({"category_id": cid, "gt": g["ann"]})

    return {"tp": tp, "fp": fp, "fn": fn, "ignored": ignored}


def aggregate(results):
    """Micro-averaged precision / recall / F1 plus *coverage*: the share of predictions that fell
    on verified (evaluable) pairs."""
    tp = sum(len(r["tp"]) for r in results)
    fp = sum(len(r["fp"]) for r in results)
    fn = sum(len(r["fn"]) for r in results)
    ignored = sum(len(r["ignored"]) for r in results)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    total_preds = tp + fp + ignored
    coverage = (tp + fp) / total_preds if total_preds else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "ignored": ignored,
            "precision": precision, "recall": recall, "f1": f1, "coverage": coverage}

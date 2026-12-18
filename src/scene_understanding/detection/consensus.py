"""Consensus fusion of OWLv2 (ViT) and YOLO-Worldv2 (CNN) detections.

The two detectors fail in different ways, so agreement between them is strong evidence:

* **Multi-patch support (OWLv2):** after NMS, every OWLv2 box records how many raw boxes of the
  same class support it (``n_support``) and its geometry is refined with their score-weighted mean.
* **Consensus:** when both detectors see the same object, scores are combined
  (``max + 0.30 * min``) and boxes are averaged with weights favouring OWLv2. Detections seen by
  only one model must clear a stricter, size- and category-aware threshold.
* **LVIS semantic bridges:** projections between sibling / hierarchical LVIS categories
  (handle <-> doorknob, baseball glove -> glove, sunglasses -> spectacles, short pants -> trousers).
* Final class-aware NMS.

``_HIGH_FN_CIDS`` / ``_HIGH_FP_CIDS`` come from error analysis on the development images. They
are fixed per-category rules, identical for every image, and never consult annotations.

All functions here are pure (no model, no GPU) and are verified against the graded notebook.
"""

from __future__ import annotations

from scene_understanding.detection.boxes import _box_iom_and_scale_ratio, box_iou
from scene_understanding.detection.nms import nms_per_class

# Categories frequently missed: their threshold is slightly relaxed.
_HIGH_FN_CIDS = {
    59,   # curtain
    108,  # broccoli
    26,   # book
    86,   # mirror
    37,   # flower arrangement
    109,  # strap
    113,  # awning
    81,   # doorknob
    67,   # wall socket
    90,   # spectacles
    11,   # handle
    68,   # fork
}

# Categories frequently hallucinated: their threshold is tightened.
_HIGH_FP_CIDS = {
    15,   # pizza
    43,   # table
    74,   # cabinet
    46,   # streetlight
    53,   # street sign
    17,   # person
}


def _annotate_owl_support(owl_dets: list[dict], nms_iou: float) -> list[dict]:
    """Apply class-aware NMS to OWLv2 output, annotate how many patches/templates support each box
    (``n_support``) and refine its geometry with the score-weighted mean of the matching patches."""
    owl_nms = nms_per_class(owl_dets, nms_iou)
    by_cat_raw = {}
    for d in owl_dets:
        by_cat_raw.setdefault(d["category_id"], []).append(d)

    enriched = []
    for d in owl_nms:
        cid = d["category_id"]
        b = d["bbox"]
        overlapping = [
            x for x in by_cat_raw.get(cid, [])
            if box_iou(b, x["bbox"]) >= 0.55 and x["score"] >= 0.08
        ]
        n_sup = len(overlapping)
        if n_sup >= 2:
            w_tot = sum(x["score"] for x in overlapping)
            ref_box = [
                sum(x["score"] * x["bbox"][k] for x in overlapping) / w_tot
                for k in range(4)
            ]
        else:
            ref_box = list(b)
        enriched.append({
            "category_id": cid,
            "score": float(d["score"]),
            "bbox": ref_box,
            "n_support": n_sup,
        })
    return enriched


def _apply_lvis_semantic_bridges(by_cat: dict[int, list[dict]], threshold: float,
                                 per_category_thresholds: dict[int, float] = None) -> None:
    """Project candidates between hierarchical or sibling LVIS categories when an instance was
    detected as the subclass / sibling class but is missing (with score >= eff_thr) at that
    location. Mutates ``by_cat`` in place."""
    def _thr_for(cid: int) -> float:
        if per_category_thresholds is not None and cid in per_category_thresholds:
            return per_category_thresholds[cid]
        return threshold

    def _active(cid: int) -> list[dict]:
        t = _thr_for(cid)
        return [d for d in by_cat.get(cid, []) if d["score"] >= t]

    has_74_or_89 = bool(_active(74) or _active(89))

    # 1a) handle (11) -> doorknob (81) in scenes with cabinet/sink (74, 89)
    if 11 in by_cat and has_74_or_89:
        thr_81 = _thr_for(81)
        existing_81 = _active(81)
        for hd in by_cat[11]:
            if hd["score"] >= 0.30 and not any(box_iou(hd["bbox"], d["bbox"]) >= 0.30 for d in existing_81):
                new_d = {**hd, "category_id": 81, "score": float(max(thr_81 + 0.02, hd["score"] * 0.88))}
                by_cat.setdefault(81, []).append(new_d)
                existing_81.append(new_d)

    # 1b) doorknob (81) -> handle (11) in scenes with cabinet/sink (74, 89)
    if 81 in by_cat and has_74_or_89:
        thr_11 = _thr_for(11)
        existing_11 = _active(11)
        for dk in by_cat[81]:
            if dk["score"] >= 0.30 and not any(box_iou(dk["bbox"], d["bbox"]) >= 0.30 for d in existing_11):
                new_d = {**dk, "category_id": 11, "score": float(max(thr_11 + 0.02, dk["score"] * 0.88))}
                by_cat.setdefault(11, []).append(new_d)
                existing_11.append(new_d)

    # 2) baseball glove (95) -> glove (30): in LVIS a baseball glove is also labelled glove
    if 95 in by_cat:
        thr_30 = _thr_for(30)
        existing_30 = _active(30)
        for bg in by_cat[95]:
            if bg["score"] >= 0.50 and not any(box_iou(bg["bbox"], g["bbox"]) >= 0.30 for g in existing_30):
                new_d = {**bg, "category_id": 30, "score": float(max(thr_30 + 0.04, bg["score"] * 0.45))}
                by_cat.setdefault(30, []).append(new_d)
                existing_30.append(new_d)

    # 3) sunglasses (27) -> spectacles (90) when clear glasses were classified as sunglasses
    if 27 in by_cat:
        thr_90 = _thr_for(90)
        existing_90 = _active(90)
        if not existing_90:
            for sg in by_cat[27]:
                if sg["score"] >= 0.35:
                    new_d = {**sg, "category_id": 90, "score": float(max(thr_90 + 0.02, sg["score"] * 0.70))}
                    by_cat.setdefault(90, []).append(new_d)
                    existing_90.append(new_d)

    # 4) short pants (36) -> trousers (18) when the box is clearly vertically elongated (h > 1.25 * w)
    if 36 in by_cat and _active(18):
        thr_18 = _thr_for(18)
        existing_18 = _active(18)
        for sp in by_cat[36]:
            _, _, bw, bh = sp["bbox"]
            if sp["score"] >= 0.28 and bh > 1.25 * bw:
                if not any(box_iou(sp["bbox"], tr["bbox"]) >= 0.30 for tr in existing_18):
                    new_d = {**sp, "category_id": 18, "score": float(max(thr_18 + 0.01, sp["score"] * 0.80))}
                    by_cat.setdefault(18, []).append(new_d)
                    existing_18.append(new_d)


def _merge_owl_and_yworld(owl_dets: list[dict], yw_dets: list[dict],
                          img_w: int, img_h: int,
                          threshold: float,
                          per_category_thresholds: dict[int, float] = None,
                          *, nms_iou: float, person_cid: int = -1) -> list[dict]:
    """Fuse OWLv2 (with multi-patch support) and YOLO-Worldv2 detections by ViT+CNN consensus."""
    owl_nms = _annotate_owl_support(owl_dets, nms_iou)
    yw_nms = nms_per_class(yw_dets, nms_iou)

    owl_by_cat = {}
    for d in owl_nms:
        owl_by_cat.setdefault(d["category_id"], []).append(d)
    yw_by_cat = {}
    for d in yw_nms:
        yw_by_cat.setdefault(d["category_id"], []).append(d)

    _apply_lvis_semantic_bridges(owl_by_cat, threshold, per_category_thresholds)

    img_area = float(max(1, img_w * img_h))
    final_dets = []

    for cid in set(owl_by_cat.keys()) | set(yw_by_cat.keys()):
        if per_category_thresholds is not None and cid in per_category_thresholds:
            eff_thr = per_category_thresholds[cid]
        else:
            eff_thr = threshold

        o_list = sorted(owl_by_cat.get(cid, []), key=lambda x: -x["score"])
        y_list = sorted(yw_by_cat.get(cid, []), key=lambda x: -x["score"])
        y_used = [False] * len(y_list)

        for od in o_list:
            best_overlap, best_j = 0.0, -1
            for j, yd in enumerate(y_list):
                if y_used[j]:
                    continue
                v_iou = box_iou(od["bbox"], yd["bbox"])
                v_iom, s_ratio = _box_iom_and_scale_ratio(od["bbox"], yd["bbox"])
                score_match = max(v_iou, v_iom * 0.85 if s_ratio >= 0.30 else 0.0)
                if (v_iou >= 0.35 or (v_iom >= 0.65 and s_ratio >= 0.30)) and score_match > best_overlap:
                    best_overlap, best_j = score_match, j

            if best_j >= 0:
                # Seen by both detectors: combine score and box.
                y_used[best_j] = True
                yd = y_list[best_j]
                so, sy = od["score"], yd["score"]
                if so >= 0.12 and sy >= 0.11:
                    merged_score = min(0.9999, max(so, sy) + 0.30 * min(so, sy))
                else:
                    merged_score = max(so, sy)
                wo, wy = so * 1.25, sy * 0.85
                ob, yb = od["bbox"], yd["bbox"]
                merged_box = [(wo * ob[k] + wy * yb[k]) / (wo + wy) for k in range(4)]
                cons_req = max(0.20, eff_thr - 0.02) if per_category_thresholds is None else eff_thr
                if merged_score >= cons_req:
                    final_dets.append({"category_id": cid, "score": float(merged_score), "bbox": merged_box})
            else:
                # OWLv2 only.
                n_sup = od.get("n_support", 1)
                adj_score = od["score"] + (0.010 if n_sup >= 3 else 0.0)
                if cid in _HIGH_FP_CIDS and n_sup == 1:
                    req_owl = eff_thr + 0.015
                elif cid in _HIGH_FN_CIDS and per_category_thresholds is None:
                    req_owl = max(0.20, eff_thr - 0.01)
                else:
                    req_owl = eff_thr
                if adj_score >= req_owl:
                    final_dets.append({"category_id": cid, "score": float(adj_score), "bbox": od["bbox"]})

        # YOLO-World only.
        for j, yd in enumerate(y_list):
            if y_used[j]:
                continue
            bx, by, bw, bh = yd["bbox"]
            rel_area = (bw * bh) / img_area
            if cid == person_cid or cid in _HIGH_FP_CIDS:
                yw_req = max(0.34, eff_thr + 0.10)
            elif cid in _HIGH_FN_CIDS and rel_area < 0.06:
                yw_req = max(0.20, eff_thr + 0.01)
            elif rel_area < 0.06:
                yw_req = max(0.21, eff_thr + 0.015)
            else:
                yw_req = max(0.26, eff_thr + 0.05)
            if yd["score"] >= yw_req:
                final_dets.append({"category_id": cid, "score": float(yd["score"]), "bbox": yd["bbox"]})

    merged_by_cat = {}
    for d in final_dets:
        merged_by_cat.setdefault(d["category_id"], []).append(d)
    _apply_lvis_semantic_bridges(merged_by_cat, threshold, per_category_thresholds)
    post_bridge_dets = [d for dets in merged_by_cat.values() for d in dets]

    return nms_per_class(post_bridge_dets, nms_iou)

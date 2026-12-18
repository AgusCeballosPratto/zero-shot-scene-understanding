"""Pairwise spatial relations, restricted to the five predicates allowed by the SceneJSON schema:
``left_of``, ``right_of``, ``above``, ``below``, ``overlaps``."""

from __future__ import annotations

from scene_understanding.detection.boxes import box_iou, xywh_to_xyxy


def pairwise_relations(objects: list[dict], img_w: int, img_h: int, properties: dict) -> list[dict]:
    """[PIPELINE] Spatial relations between pairs of ``objects`` (dicts with ``"id"``, ``"bbox"``
    xywh and ``"centroid"``). ``properties``: ``config["properties"]``.

    Rules (with a margin of ``relation_margin_frac`` x image dimension, so that a 1 px difference
    does not produce ``left_of`` / ``above``):

    * ``left_of(A, B)`` / ``right_of(B, A)``: A's right edge lies left of B's left edge (with margin).
      Both directions are emitted (the relation and its exact inverse) so they are directly
      queryable and verifiable by ``check_scene_consistency``.
    * ``above(A, B)`` / ``below(B, A)``: same on the vertical axis.
    * ``overlaps(A, B)``: box IoU > 0. Symmetric, emitted once per pair.

    Both axes are evaluated independently: a diagonal pair may produce relations on both.

    Pairs are capped at ``max_relation_pairs`` with a MINIMUM QUOTA reserved for non-overlapping
    pairs (the only ones that can produce left_of / right_of / above / below). Without it a dense
    scene (e.g. a room full of books or drawers) would spend the whole budget on ``overlaps`` pairs
    and never compute a single directional relation -- a real bug found during development. The quota
    is ``min(len(separated), budget // 2)``: at least half of the budget goes to the closest
    separated pairs, the rest to the closest overlapping pairs; unused overlap slots are refilled
    with more separated pairs.
    """
    n = len(objects)
    margin_x = properties["relation_margin_frac"] * img_w
    margin_y = properties["relation_margin_frac"] * img_h

    overlapping = []
    separated = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = objects[i], objects[j]
            (cx_a, cy_a), (cx_b, cy_b) = a["centroid"], b["centroid"]
            dist = ((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2) ** 0.5
            ov = box_iou(a["bbox"], b["bbox"])
            (overlapping if ov > 0 else separated).append((i, j, dist, ov))
    overlapping.sort(key=lambda c: c[2])
    separated.sort(key=lambda c: c[2])

    budget = properties["max_relation_pairs"]
    min_separated = min(len(separated), budget // 2)
    n_overlap_slots = budget - min_separated
    candidates = separated[:min_separated] + overlapping[:n_overlap_slots]
    remaining = budget - len(candidates)
    if remaining > 0:
        candidates += separated[min_separated: min_separated + remaining]

    relations = []
    for i, j, _dist, ov in candidates:
        a, b = objects[i], objects[j]
        ax1, ay1, ax2, ay2 = xywh_to_xyxy(a["bbox"])
        bx1, by1, bx2, by2 = xywh_to_xyxy(b["bbox"])
        if ax2 + margin_x < bx1:
            relations.append({"subject": a["id"], "predicate": "left_of", "object": b["id"]})
            relations.append({"subject": b["id"], "predicate": "right_of", "object": a["id"]})
        elif bx2 + margin_x < ax1:
            relations.append({"subject": b["id"], "predicate": "left_of", "object": a["id"]})
            relations.append({"subject": a["id"], "predicate": "right_of", "object": b["id"]})
        if ay2 + margin_y < by1:
            relations.append({"subject": a["id"], "predicate": "above", "object": b["id"]})
            relations.append({"subject": b["id"], "predicate": "below", "object": a["id"]})
        elif by2 + margin_y < ay1:
            relations.append({"subject": b["id"], "predicate": "above", "object": a["id"]})
            relations.append({"subject": a["id"], "predicate": "below", "object": b["id"]})
        if ov > 0:
            relations.append({"subject": a["id"], "predicate": "overlaps", "object": b["id"]})
    return relations

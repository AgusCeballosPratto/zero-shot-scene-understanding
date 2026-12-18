"""Self-consistency checks of an already built SceneJSON (never reads GT)."""

from __future__ import annotations

from scene_understanding.io.rle import rle_decode
from scene_understanding.properties.geometry import grid_position, mask_area_ratio, mask_centroid, size_bucket

VALID_PREDICATES = {"left_of", "right_of", "above", "below", "overlaps"}
INVERSE_PREDICATE = {"left_of": "right_of", "right_of": "left_of", "above": "below", "below": "above"}


def check_scene_consistency(scene: dict, size_thresholds: dict) -> dict:
    """[PIPELINE] Checks:

    * bbox inside the image bounds;
    * declared ``area_ratio`` == real mask area (re-computed by decoding the RLE);
    * declared ``position`` / ``size`` == re-computed from the mask (same functions as build_scene);
    * relations: subject / object reference existing, distinct objects, the predicate is one of the
      five allowed by the schema, and every left_of / right_of / above / below relation has its exact
      inverse in the list.

    Returns ``{"errors": [...], "n_checks": int, "n_ok": int, "score": float in [0, 1]}``.
    """
    errors = []
    n_checks = 0
    n_ok = 0
    w, h = scene["image"]["width"], scene["image"]["height"]
    obj_ids = {o["id"] for o in scene["objects"]}

    for obj in scene["objects"]:
        n_checks += 1
        x, y, bw, bh = obj["bbox"]
        if -1e-6 <= x and -1e-6 <= y and x + bw <= w + 1e-3 and y + bh <= h + 1e-3:
            n_ok += 1
        else:
            errors.append(f"{obj['id']}: bbox {obj['bbox']} outside the image ({w}x{h})")

        mask = rle_decode(obj["mask"])
        real_ratio = mask_area_ratio(mask)
        n_checks += 1
        if abs(real_ratio - obj["area_ratio"]) < 1e-3:
            n_ok += 1
        else:
            errors.append(f"{obj['id']}: declared area_ratio {obj['area_ratio']:.5f} "
                          f"!= real {real_ratio:.5f}")

        cx, cy = mask_centroid(mask)
        n_checks += 1
        real_position = grid_position(cx, cy, w, h)
        if real_position == obj["position"]:
            n_ok += 1
        else:
            errors.append(f"{obj['id']}: declared position {obj['position']} "
                          f"!= recomputed {real_position}")

        n_checks += 1
        real_size = size_bucket(real_ratio, size_thresholds)
        if real_size == obj["size"]:
            n_ok += 1
        else:
            errors.append(f"{obj['id']}: declared size {obj['size']} != recomputed {real_size}")

    seen = {(r["subject"], r["predicate"], r["object"]) for r in scene["relations"]}
    for rel in scene["relations"]:
        n_checks += 1
        if (rel["predicate"] in VALID_PREDICATES and rel["subject"] in obj_ids
                and rel["object"] in obj_ids and rel["subject"] != rel["object"]):
            n_ok += 1
        else:
            errors.append(f"invalid relation: {rel}")

        inv_pred = INVERSE_PREDICATE.get(rel["predicate"])
        if inv_pred is None:
            continue
        n_checks += 1
        if (rel["object"], inv_pred, rel["subject"]) in seen:
            n_ok += 1
        else:
            errors.append(f"missing symmetric inverse of {rel}")

    score = n_ok / n_checks if n_checks else 1.0
    return {"errors": errors, "n_checks": n_checks, "n_ok": n_ok, "score": score}

import copy
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from notebook_reference import load_reference
from sklearn.cluster import KMeans

from scene_understanding.config import SEED, load_config
from scene_understanding.io.rle import rle_decode, rle_encode
from scene_understanding.properties.geometry import geometry_properties
from scene_understanding.scene import build_scene, check_scene_consistency, pairwise_relations
from scene_understanding.scene.builder import _PROVENANCE, _refine_bbox_with_mask

CONFIG = load_config(overrides={"device": "cpu"})
SIZE_THR = CONFIG["properties"]["size_thresholds_rel_area"]
FIXTURE = Path(__file__).parent / "fixtures" / "graded_scenes.json.gz"

REF = load_reference(
    "GRID", "mask_area", "mask_area_ratio", "mask_centroid", "mask_bbox", "grid_position", "size_bucket",
    "geometry_properties", "PALETTE_RGB", "_PALETTE_LAB", "_nearest_palette_color", "dominant_color",
    "rle_encode", "rle_decode", "xywh_to_xyxy", "box_iou", "pairwise_relations", "_clip_bbox_to_image",
    "_refine_bbox_with_mask", "build_scene", "check_scene_consistency",
    namespace={"np": np, "cv2": cv2, "KMeans": KMeans, "SEED": SEED, "CONFIG": CONFIG},
)


def _load_graded_scenes() -> dict:
    """Six SceneJSONs taken verbatim from the graded submission.csv (incl. two 86-object scenes)."""
    with gzip.open(FIXTURE, "rt", encoding="utf-8") as f:
        return json.load(f)


def _to_internal_xywh(scene: dict) -> dict:
    """The submission stores boxes as xyxy (Kaggle's grader requires it); the pipeline works in xywh."""
    scene = copy.deepcopy(scene)
    for obj in scene["objects"]:
        x1, y1, x2, y2 = obj["bbox"]
        obj["bbox"] = [x1, y1, x2 - x1, y2 - y1]
    return scene


GRADED = {k: _to_internal_xywh(v) for k, v in _load_graded_scenes().items()}


# ---------------------------------------------------------------- against the graded submission
@pytest.mark.parametrize("image_id", sorted(GRADED))
def test_relations_recomputed_from_graded_objects_are_identical(image_id):
    scene = GRADED[image_id]
    w, h = scene["image"]["width"], scene["image"]["height"]
    assert pairwise_relations(scene["objects"], w, h, CONFIG["properties"]) == scene["relations"]


@pytest.mark.parametrize("image_id", sorted(GRADED))
def test_geometry_recomputed_from_graded_masks_is_identical(image_id):
    for obj in GRADED[image_id]["objects"]:
        g = geometry_properties(rle_decode(obj["mask"]), SIZE_THR)
        assert g["area_ratio"] == obj["area_ratio"]
        assert [round(v, 2) for v in g["centroid"]] == obj["centroid"]
        assert (g["position"], g["size"]) == (obj["position"], obj["size"])
        assert rle_encode(rle_decode(obj["mask"])) == obj["mask"]


@pytest.mark.parametrize("image_id", sorted(GRADED))
def test_graded_scenes_are_fully_consistent(image_id):
    ours = check_scene_consistency(GRADED[image_id], SIZE_THR)
    ref = REF["check_scene_consistency"](GRADED[image_id])
    assert ours["score"] == ref["score"] == 1.0
    assert (ours["n_checks"], ours["n_ok"]) == (ref["n_checks"], ref["n_ok"])


def test_provenance_is_verbatim_from_the_graded_submission():
    for scene in GRADED.values():
        assert scene["_provenance"] == _PROVENANCE


# ---------------------------------------------------------------- against the notebook
def _random_objects(rng, n, w=640, h=480):
    objs = []
    for i in range(n):
        bw, bh = rng.uniform(5, 200, 2)
        x, y = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
        objs.append({"id": f"obj_{i}", "bbox": [x, y, bw, bh], "centroid": [x + bw / 2, y + bh / 2]})
    return objs


@pytest.mark.parametrize("n", [0, 1, 2, 5, 13, 30, 60])  # 60 objects -> 1770 pairs > budget of 80
@pytest.mark.parametrize("seed", range(6))
def test_relations_match_notebook(n, seed):
    objs = _random_objects(np.random.default_rng(seed), n)
    assert pairwise_relations(objs, 640, 480, CONFIG["properties"]) == REF["pairwise_relations"](objs, 640, 480)


def test_dense_scene_still_gets_directional_relations():
    """Regression for the bug the separated-pairs quota fixed: overlaps must not eat the budget."""
    rng = np.random.default_rng(0)
    pile = [{"id": f"p{i}", "bbox": [100 + rng.uniform(0, 20), 100 + rng.uniform(0, 20), 60, 60],
             "centroid": [130, 130]} for i in range(30)]  # 435 overlapping pairs
    far = [{"id": "far", "bbox": [550, 400, 20, 20], "centroid": [560, 410]}]
    preds = {r["predicate"] for r in pairwise_relations(pile + far, 640, 480, CONFIG["properties"])}
    assert {"left_of", "right_of", "above", "below", "overlaps"} <= preds


@pytest.mark.parametrize("seed", range(30))
def test_refine_bbox_matches_notebook(seed):
    rng = np.random.default_rng(seed)
    m = np.zeros((80, 100), dtype=bool)
    y, x = rng.integers(0, 70), rng.integers(0, 90)
    m[y:y + rng.integers(1, 40), x:x + rng.integers(1, 50)] = rng.random() < 0.9
    box = [float(rng.uniform(-20, 90)), float(rng.uniform(-20, 70)), float(rng.uniform(1, 60)), float(rng.uniform(1, 50))]
    assert _refine_bbox_with_mask(box, m, 100, 80) == REF["_refine_bbox_with_mask"](box, m, 100, 80)


@pytest.mark.parametrize("seed", range(15))
def test_build_scene_matches_notebook(seed):
    rng = np.random.default_rng(seed)
    h, w = 80, 100
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    dets, masks = [], []
    for _ in range(rng.integers(0, 8)):
        bw, bh = rng.uniform(5, 40, 2)
        x, y = rng.uniform(-5, w - bw), rng.uniform(-5, h - bh)
        m = np.zeros((h, w), dtype=bool)
        if rng.random() < 0.85:  # some empty masks must be dropped
            m[max(0, int(y)):int(y + bh), max(0, int(x)):int(x + bw)] = True
        dets.append({"category_id": int(rng.integers(1, 121)), "score": float(rng.random()), "bbox": [x, y, bw, bh]})
        masks.append(m)
    ours = build_scene("img_x", w, h, img, copy.deepcopy(dets), masks, CONFIG)
    ref = REF["build_scene"]("img_x", w, h, img, copy.deepcopy(dets), masks)
    assert ours == ref
    assert check_scene_consistency(ours, SIZE_THR)["score"] == 1.0


def test_consistency_detects_broken_scenes():
    scene = copy.deepcopy(GRADED["test_0049"])
    scene["objects"][0]["position"] = "top_left" if scene["objects"][0]["position"] != "top_left" else "center"
    scene["relations"].append({"subject": "obj_0", "predicate": "left_of", "object": "obj_999"})
    ours = check_scene_consistency(scene, SIZE_THR)
    ref = REF["check_scene_consistency"](scene)
    assert ours["score"] < 1.0
    assert (ours["n_checks"], ours["n_ok"], len(ours["errors"])) == (ref["n_checks"], ref["n_ok"], len(ref["errors"]))


@pytest.mark.parametrize("delta", [0.0, 2e-4, 9e-4, 1.1e-3, 5e-3])
def test_consistency_area_tolerance_matches_notebook(delta):
    scene = copy.deepcopy(GRADED["test_0053"])
    for obj in scene["objects"]:
        obj["area_ratio"] += delta
    ours = check_scene_consistency(scene, SIZE_THR)
    ref = REF["check_scene_consistency"](scene)
    assert (ours["n_checks"], ours["n_ok"]) == (ref["n_checks"], ref["n_ok"])
    assert (ours["score"] == 1.0) == (delta < 1e-3)

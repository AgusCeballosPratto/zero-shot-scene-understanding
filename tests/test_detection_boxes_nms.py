import numpy as np
import pytest
from notebook_reference import load_reference

from scene_understanding.config import load_config
from scene_understanding.detection.boxes import _box_iom_and_scale_ratio, box_iou, xywh_to_xyxy
from scene_understanding.detection.nms import _CROWD_STACK_CIDS, nms_per_class

REF = load_reference("_CROWD_STACK_CIDS", "xywh_to_xyxy", "box_iou", "_box_iom_and_scale_ratio",
                     "nms_per_class")
NMS_IOU = load_config()["detect"]["nms_iou"]


def _random_boxes(rng, n):
    xy = rng.uniform(0, 200, size=(n, 2))
    wh = rng.uniform(1, 80, size=(n, 2))
    return np.concatenate([xy, wh], axis=1).round(2).tolist()


def test_crowd_stack_categories_match_notebook():
    assert _CROWD_STACK_CIDS == REF["_CROWD_STACK_CIDS"]


def test_box_helpers_match_notebook():
    rng = np.random.default_rng(0)
    boxes = _random_boxes(rng, 60) + [[0, 0, 0, 0], [5, 5, 0, 10]]
    for b1 in boxes:
        assert xywh_to_xyxy(b1) == REF["xywh_to_xyxy"](b1)
        for b2 in boxes:
            assert box_iou(b1, b2) == REF["box_iou"](b1, b2)
            assert _box_iom_and_scale_ratio(b1, b2) == REF["_box_iom_and_scale_ratio"](b1, b2)


@pytest.mark.parametrize("seed", range(50))
def test_nms_matches_notebook_on_random_clusters(seed):
    rng = np.random.default_rng(seed)
    cids = [1, 2, 26, 57, 12]  # includes crowd/stack categories
    dets = []
    for _ in range(rng.integers(1, 40)):
        base = _random_boxes(rng, 1)[0]
        for _ in range(rng.integers(1, 4)):  # jittered duplicates around each object
            jitter = (np.array(base) + rng.normal(0, 4, size=4)).round(2)
            jitter[2:] = np.maximum(jitter[2:], 1)
            dets.append({"category_id": int(rng.choice(cids)), "score": float(rng.uniform(0.05, 1)),
                         "bbox": jitter.tolist()})
    assert nms_per_class(dets, NMS_IOU) == REF["nms_per_class"](dets, NMS_IOU)


def test_nms_basic_behaviour():
    dets = [{"category_id": 1, "score": 0.9, "bbox": [0, 0, 10, 10]},
            {"category_id": 1, "score": 0.8, "bbox": [1, 1, 10, 10]},
            {"category_id": 1, "score": 0.7, "bbox": [100, 100, 10, 10]}]
    kept = nms_per_class(dets, NMS_IOU)
    assert sorted(d["score"] for d in kept) == [0.7, 0.9]
    same_box_other_class = [{"category_id": 1, "score": 0.9, "bbox": [0, 0, 10, 10]},
                            {"category_id": 2, "score": 0.8, "bbox": [0, 0, 10, 10]}]
    assert len(nms_per_class(same_box_other_class, NMS_IOU)) == 2

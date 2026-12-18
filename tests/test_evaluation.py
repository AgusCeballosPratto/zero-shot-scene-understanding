from collections import defaultdict

import cv2
import numpy as np
import pytest
from notebook_reference import load_reference

from scene_understanding.detection.boxes import box_iou
from scene_understanding.evaluation import aggregate, evaluate_image, make_splits, mask_iou, polygon_to_mask
from scene_understanding.io.rle import rle_decode, rle_encode

REF = load_reference("xywh_to_xyxy", "box_iou", "evaluate_image", "aggregate", "rle_decode", "mask_iou",
                     "_polygon_to_mask", namespace={"np": np, "cv2": cv2, "defaultdict": defaultdict})


# --- Assignment example (page 4): horse positive (1 instance), car verified absent, chair not verified.
HORSE, CAR, CHAIR = 1, 2, 3
GT = [{"category_id": HORSE, "bbox": [10, 10, 20, 20]}]


def test_assignment_example_missing_horse_is_fn():
    r = evaluate_image([], GT, [CAR], [])
    assert len(r["fn"]) == 1 and r["fn"][0]["category_id"] == HORSE


def test_assignment_example_predicting_car_is_fp():
    r = evaluate_image([{"category_id": CAR, "score": 0.9, "bbox": [50, 50, 10, 10]}], GT, [CAR], [])
    assert len(r["fp"]) == 1 and r["fp"][0]["reason"] == "negative_category"


def test_assignment_example_predicting_chair_is_ignored():
    r = evaluate_image([{"category_id": CHAIR, "score": 0.9, "bbox": [50, 50, 10, 10]}], GT, [CAR], [])
    assert not r["fp"] and len(r["ignored"]) == 1 and r["ignored"][0]["reason"] == "not_verified"


def test_assignment_example_correct_horse_is_tp():
    r = evaluate_image([{"category_id": HORSE, "score": 0.9, "bbox": [10, 10, 20, 20]}], GT, [CAR], [])
    assert len(r["tp"]) == 1 and not r["fn"] and not r["fp"]


def test_not_exhaustive_ignores_extra_predictions_but_keeps_fn():
    gt = [{"category_id": 1, "bbox": [0, 0, 10, 10]}]
    preds = [{"category_id": 1, "score": 0.9, "bbox": [0, 0, 10, 10]},
             {"category_id": 1, "score": 0.5, "bbox": [100, 100, 10, 10]}]
    exhaustive = evaluate_image(preds, gt, [], [])
    assert len(exhaustive["tp"]) == 1 and len(exhaustive["fp"]) == 1
    r = evaluate_image(preds, gt, [], [1])
    assert len(r["tp"]) == 1 and not r["fp"] and len(r["ignored"]) == 1
    assert len(evaluate_image([], gt, [], [1])["fn"]) == 1


def test_greedy_matching_prefers_highest_score():
    gt = [{"category_id": 1, "bbox": [0, 0, 10, 10]}]
    preds = [{"category_id": 1, "score": 0.4, "bbox": [0, 0, 10, 10]},
             {"category_id": 1, "score": 0.9, "bbox": [1, 1, 10, 10]}]
    r = evaluate_image(preds, gt, [], [])
    assert r["tp"][0]["pred"]["score"] == 0.9 and r["fp"][0]["pred"]["score"] == 0.4


def test_aggregate_and_coverage():
    gt = [{"category_id": 1, "bbox": [0, 0, 10, 10]}]
    results = [evaluate_image([{"category_id": 1, "score": 0.9, "bbox": [0, 0, 10, 10]}], gt, [], []),
               evaluate_image([{"category_id": 2, "score": 0.9, "bbox": [0, 0, 10, 10]}], [], [], [])]
    agg = aggregate(results)
    assert (agg["tp"], agg["fp"], agg["ignored"]) == (1, 0, 1)
    assert agg["f1"] == 1.0 and agg["coverage"] == pytest.approx(0.5)


def _random_image_case(rng):
    cats = list(range(1, 8))
    gts = [{"category_id": int(rng.choice(cats)),
            "bbox": [*rng.uniform(0, 150, 2).round(1).tolist(), *rng.uniform(5, 60, 2).round(1).tolist()]}
           for _ in range(rng.integers(0, 12))]
    preds = []
    for g in gts:  # noisy hits
        if rng.random() < 0.7:
            b = (np.array(g["bbox"]) + rng.normal(0, 5, 4)).round(1)
            b[2:] = np.maximum(b[2:], 1)
            preds.append({"category_id": g["category_id"], "score": float(rng.random()), "bbox": b.tolist()})
    for _ in range(rng.integers(0, 8)):  # spurious detections
        preds.append({"category_id": int(rng.choice(cats)), "score": float(rng.random()),
                      "bbox": [*rng.uniform(0, 150, 2).tolist(), *rng.uniform(5, 60, 2).tolist()]})
    neg = [int(c) for c in rng.choice(cats, size=2, replace=False)]
    noexh = [int(c) for c in rng.choice(cats, size=2, replace=False)]
    return preds, gts, neg, noexh


@pytest.mark.parametrize("seed", range(100))
def test_lvis_evaluator_matches_notebook(seed):
    rng = np.random.default_rng(seed)
    cases = [_random_image_case(rng) for _ in range(5)]
    ours = [evaluate_image(*c) for c in cases]
    ref = [REF["evaluate_image"](*c) for c in cases]
    for a, b in zip(ours, ref):
        # Category iteration order comes from a set; compare per-bucket contents order-independently.
        for key in ("tp", "fp", "fn", "ignored"):
            assert sorted(map(repr, a[key])) == sorted(map(repr, b[key]))
    assert aggregate(ours) == REF["aggregate"](ref)


def test_box_iou_is_the_notebook_default_iou_fn():
    assert evaluate_image.__defaults__[0] is box_iou


def test_mask_helpers_match_notebook():
    rng = np.random.default_rng(1)
    for _ in range(30):
        h, w = rng.integers(5, 40, 2)
        m1, m2 = rng.random((h, w)) > 0.5, rng.random((h, w)) > 0.7
        r1, r2 = rle_encode(m1), rle_encode(m2)
        assert mask_iou(r1, r2) == REF["mask_iou"](r1, r2)
    poly = [[2, 2, 30, 2, 30, 20, 2, 20], [35, 35, 45, 35, 40, 45]]
    assert np.array_equal(polygon_to_mask(poly, 50, 50), REF["_polygon_to_mask"](poly, 50, 50))
    assert mask_iou(rle_encode(rle_decode(rle_encode(m1))), rle_encode(m1)) == 1.0


def test_splits_match_notebook_procedure():
    ids = list(range(1, 121))
    s = make_splits(ids)
    rng = np.random.default_rng(42)  # literal copy of the notebook's split cell
    shuffled = rng.permutation(sorted(ids))
    assert s["tuning"] == sorted(int(i) for i in shuffled[:80])
    assert s["holdout"] == sorted(int(i) for i in shuffled[80:])
    assert len(s["tuning"]) == 80 and len(s["holdout"]) == 40

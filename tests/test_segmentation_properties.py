import copy

import cv2
import numpy as np
import pytest
from notebook_reference import load_reference
from sklearn.cluster import KMeans

from scene_understanding.config import SEED, load_config
from scene_understanding.properties import color, geometry
from scene_understanding.segmentation import Sam2Segmenter, _postprocess_mask

CONFIG = load_config(overrides={"device": "cpu"})
SIZE_THR = CONFIG["properties"]["size_thresholds_rel_area"]


class _FakeTorch:
    """Stand-in so the notebook's ``@torch.no_grad()`` decorator can be executed without torch."""

    @staticmethod
    def no_grad():
        return lambda fn: fn


REF = load_reference(
    "GRID", "mask_area", "mask_area_ratio", "mask_centroid", "mask_bbox", "grid_position", "size_bucket",
    "geometry_properties", "PALETTE_RGB", "_PALETTE_LAB", "_nearest_palette_color", "dominant_color",
    "xywh_to_xyxy", "box_iou", "_postprocess_mask", "segment",
    namespace={"np": np, "cv2": cv2, "KMeans": KMeans, "SEED": SEED, "CONFIG": CONFIG,
               "torch": _FakeTorch, "_SEG_CACHE": {}},
)


def _random_mask(rng, h=60, w=80):
    m = np.zeros((h, w), dtype=bool)
    for _ in range(rng.integers(0, 4)):
        y, x = rng.integers(0, h), rng.integers(0, w)
        m[y:y + rng.integers(1, 30), x:x + rng.integers(1, 40)] = True
    if rng.random() < 0.5:
        m ^= rng.random((h, w)) > 0.97  # speckle noise -> tiny components
    return m


def test_tables_match_notebook():
    assert geometry.GRID == REF["GRID"]
    assert color.PALETTE_RGB == REF["PALETTE_RGB"]
    for k, v in color._PALETTE_LAB.items():
        assert np.array_equal(v, REF["_PALETTE_LAB"][k])


@pytest.mark.parametrize("seed", range(60))
def test_geometry_matches_notebook(seed):
    m = _random_mask(np.random.default_rng(seed))
    ours, ref = geometry.geometry_properties(m, SIZE_THR) if m.any() else None, None
    if m.any():
        ref = REF["geometry_properties"](m)
        assert ours == ref
    assert geometry.mask_bbox(m) == REF["mask_bbox"](m)
    assert geometry.size_bucket(m.mean(), SIZE_THR) == REF["size_bucket"](m.mean())


def test_grid_position_edges():
    for cx, cy in [(0, 0), (99.9, 99.9), (33.33, 66.67), (50, 50), (100, 100)]:
        assert geometry.grid_position(cx, cy, 100, 100) == REF["grid_position"](cx, cy, 100, 100)


@pytest.mark.parametrize("seed", range(25))
def test_dominant_color_matches_notebook(seed):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
    img[10:40, 10:50] = rng.integers(0, 256, 3)  # a dominant patch
    m = _random_mask(rng)
    assert color.dominant_color(img, m) == REF["dominant_color"](img, m)


def test_dominant_color_on_solid_red():
    img = np.full((20, 20, 3), [200, 30, 30], dtype=np.uint8)
    assert color.dominant_color(img, np.ones((20, 20), dtype=bool))["dominant_color_name"] == "red"


@pytest.mark.parametrize("seed", range(40))
def test_postprocess_matches_notebook(seed):
    rng = np.random.default_rng(seed)
    m = _random_mask(rng)
    box = [float(rng.uniform(-5, 60)), float(rng.uniform(-5, 40)), float(rng.uniform(5, 50)), float(rng.uniform(5, 40))]
    pp = CONFIG["segment"]["postprocess"]
    assert np.array_equal(_postprocess_mask(m.copy(), box, pp), REF["_postprocess_mask"](m.copy(), box))


class _StubPredictor:
    """Deterministic SAM2 stand-in: a noisy blob inside each prompt box, with deliberate duplicates."""

    def __init__(self, seed, multimask=False):
        self.rng = np.random.default_rng(seed)
        self.multimask = multimask

    def set_image(self, image):
        self.h, self.w = image.shape[:2]

    def predict(self, box, multimask_output):
        n = len(box)
        k = 3 if multimask_output else 1
        masks = np.zeros((n, k, self.h, self.w), dtype=bool)
        for i, (x1, y1, x2, y2) in enumerate(box):
            for j in range(k):
                pad = self.rng.integers(-3, 6)
                masks[i, j, max(0, int(y1) - pad):int(y2) + pad, max(0, int(x1) - pad):int(x2) + pad] = True
                masks[i, j] ^= self.rng.random((self.h, self.w)) > 0.995
        if n > 1 and self.rng.random() < 0.7:  # duplicate claim: two detections get the same mask
            masks[1] = masks[0]
        scores = self.rng.random((n, k))
        return (masks if multimask_output else masks[:, 0]), (scores if multimask_output else scores[:, 0]), None


def _random_detections(rng, n, cats=(1, 1, 2, 26)):
    dets = []
    for _ in range(n):
        w, h = rng.uniform(8, 50, 2)
        x, y = rng.uniform(0, 110 - w), rng.uniform(0, 90 - h)
        dets.append({"category_id": int(rng.choice(cats)), "score": float(rng.random()), "bbox": [x, y, w, h]})
    if n > 1 and rng.random() < 0.6:
        dets[1] = {**dets[1], "category_id": dets[0]["category_id"], "bbox": list(dets[0]["bbox"])}
    return dets


def _run_both(seed, multimask):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (90, 110, 3), dtype=np.uint8)
    dets = _random_detections(rng, int(rng.integers(0, 8)))
    cfg = copy.deepcopy(CONFIG)
    cfg["segment"]["multimask_output"] = multimask

    seg = Sam2Segmenter(cfg)
    seg._load_sam2 = lambda: _StubPredictor(seed)
    ours = seg(img, copy.deepcopy(dets))

    # REF is the globals dict of the notebook functions: rebind what `segment` reads.
    REF.update(CONFIG=cfg, _SEG_CACHE={}, _load_sam2=lambda: _StubPredictor(seed))
    try:
        ref = REF["segment"](img, copy.deepcopy(dets))
    finally:
        REF["CONFIG"] = CONFIG
    return dets, ours, ref


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("multimask", [False, True])
def test_sam2_segmenter_wiring_matches_notebook(seed, multimask):
    dets, ours, ref = _run_both(seed, multimask)
    assert len(ours) == len(ref) == len(dets)
    for a, b in zip(ours, ref):
        assert np.array_equal(a, b)


def test_duplicate_resolution_is_exercised():
    zeroed = sum(int(m.sum() == 0) for seed in range(40) for m in _run_both(seed, False)[1])
    assert zeroed > 0


class _FixedPredictor:
    """Returns pre-built masks (one per prompt box)."""

    def __init__(self, masks):
        self.masks = np.stack(masks)

    def set_image(self, image):
        pass

    def predict(self, box, multimask_output):
        return self.masks.copy(), np.ones(len(self.masks)), None


@pytest.mark.parametrize("shift", range(0, 160, 2))
def test_duplicate_threshold_sweep_matches_notebook(shift):
    """Two same-class rectangular masks whose IoU sweeps 1.0 -> 0.73 in ~0.002 steps, crossing the
    0.88 (duplicate) and 0.75 (trim) mask-IoU thresholds."""
    h, w, width = 12, 1300, 1000
    a = np.zeros((h, w), dtype=bool)
    b = np.zeros((h, w), dtype=bool)
    a[2:10, 10:10 + width] = True
    b[2:10, 10 + shift:10 + width + shift] = True
    dets = [{"category_id": 1, "score": 0.9, "bbox": [10.0, 2.0, float(width), 8.0]},
            {"category_id": 1, "score": 0.8, "bbox": [10.0 + shift, 2.0, float(width), 8.0]}]
    img = np.zeros((h, w, 3), dtype=np.uint8)

    seg = Sam2Segmenter(CONFIG)
    seg._load_sam2 = lambda: _FixedPredictor([a, b])
    ours = seg(img, copy.deepcopy(dets))
    REF.update(_SEG_CACHE={}, _load_sam2=lambda: _FixedPredictor([a, b]))
    ref = REF["segment"](img, copy.deepcopy(dets))
    for x, y in zip(ours, ref):
        assert np.array_equal(x, y)

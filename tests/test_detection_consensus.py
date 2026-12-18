import copy

import numpy as np
import pytest
from notebook_reference import load_reference

from scene_understanding.config import load_config
from scene_understanding.detection import consensus, prompts
from scene_understanding.detection.consensus import (
    _annotate_owl_support,
    _apply_lvis_semantic_bridges,
    _merge_owl_and_yworld,
)
from scene_understanding.detection.ensemble import EnsembleDetector

CONFIG = load_config(overrides={"device": "cpu"})
NMS_IOU = CONFIG["detect"]["nms_iou"]

# Vocabulary stand-in: 120 ids, real names where the logic depends on them.
VOCAB = {i: f"category {i}" for i in range(1, 121)}
VOCAB.update({17: "person", 59: "curtain", 90: "spectacles", 18: "trousers", 36: "short pants",
              81: "doorknob", 93: "television set", 100: "sofa"})
NAME_TO_CID = {n: c for c, n in VOCAB.items()}
CANDIDATES = [VOCAB[c] for c in sorted(VOCAB)]

REF = load_reference(
    "_CROWD_STACK_CIDS", "xywh_to_xyxy", "box_iou", "_box_iom_and_scale_ratio", "nms_per_class",
    "_LVIS_VISUAL_SYNONYMS", "_HIGH_FN_CIDS", "_HIGH_FP_CIDS", "_build_ensemble_prompts",
    "_annotate_owl_support", "_apply_lvis_semantic_bridges", "_merge_owl_and_yworld",
    "build_prompt",
    namespace={"CONFIG": CONFIG, "NAME_TO_CATEGORY_ID": NAME_TO_CID},
)

# Categories that exercise every special branch: bridges (11/81/74/89/95/30/27/90/36/18),
# high-FP (15/17/43), high-FN (59/26/68) and plain ones.
SPECIAL = [11, 81, 74, 89, 95, 30, 27, 90, 36, 18, 15, 17, 43, 59, 26, 68, 1, 2]


def test_rule_tables_match_notebook():
    assert prompts._LVIS_VISUAL_SYNONYMS == REF["_LVIS_VISUAL_SYNONYMS"]
    assert consensus._HIGH_FN_CIDS == REF["_HIGH_FN_CIDS"]
    assert consensus._HIGH_FP_CIDS == REF["_HIGH_FP_CIDS"]


def test_prompt_builders_match_notebook():
    templates = CONFIG["detect"]["prompt_ensemble_templates"]
    assert prompts._build_ensemble_prompts(templates, CANDIDATES) == \
        REF["_build_ensemble_prompts"](templates, CANDIDATES)
    # Inline synonym logic of detect_prompt_ensemble / _load_yworld, reproduced from the notebook.
    flat_p, flat_n = REF["_build_ensemble_prompts"](templates, CANDIDATES)
    yw_l, yw_c = list(CANDIDATES), [NAME_TO_CID[n] for n in CANDIDATES]
    for canon, syn in REF["_LVIS_VISUAL_SYNONYMS"].items():
        if canon in NAME_TO_CID:
            flat_p.append(f"a photo of a {syn}")
            flat_n.append(canon)
            yw_l.append(syn)
            yw_c.append(NAME_TO_CID[canon])
    assert prompts.build_owl_prompts(templates, CANDIDATES, NAME_TO_CID) == (flat_p, flat_n)
    assert prompts.build_yworld_classes(CANDIDATES, NAME_TO_CID) == (yw_l, yw_c)
    # Single-template degenerate case equals the plain prompt of every category.
    single = [CONFIG["detect"]["prompt_template"]]
    assert prompts._build_ensemble_prompts(single, CANDIDATES)[0] == [REF["build_prompt"](n) for n in CANDIDATES]


def _cluster_dets(rng, n_objects, img=640, cats=SPECIAL, jitter=6, dup=(1, 5)):
    """Random objects, each seen as several jittered raw boxes (like multi-template OWLv2)."""
    objects, dets = [], []
    for _ in range(n_objects):
        cid = int(rng.choice(cats))
        w, h = rng.uniform(8, 220, 2)
        if rng.random() < 0.3:
            h = w * rng.uniform(1.3, 2.5)  # vertically elongated (short pants -> trousers bridge)
        box = [float(rng.uniform(0, img - w)), float(rng.uniform(0, img - h)), float(w), float(h)]
        objects.append((cid, box))
        for _ in range(rng.integers(*dup)):
            b = (np.array(box) + rng.normal(0, jitter, 4)).tolist()
            b[2], b[3] = max(b[2], 2.0), max(b[3], 2.0)
            dets.append({"category_id": cid, "score": float(rng.uniform(0.05, 0.95)), "bbox": b})
    return objects, dets


def _yworld_from(rng, objects, img=640):
    """YOLO-World sees some of the same objects (consensus) plus its own spurious boxes."""
    dets = []
    for cid, box in objects:
        if rng.random() < 0.6:
            b = (np.array(box) + rng.normal(0, 8, 4)).tolist()
            b[2], b[3] = max(b[2], 2.0), max(b[3], 2.0)
            dets.append({"category_id": cid, "score": float(rng.uniform(0.05, 0.95)), "bbox": b})
    _, extra = _cluster_dets(rng, int(rng.integers(0, 8)), img=img, dup=(1, 2))
    return dets + extra


@pytest.mark.parametrize("seed", range(40))
def test_annotate_owl_support_matches_notebook(seed):
    rng = np.random.default_rng(seed)
    _, owl = _cluster_dets(rng, int(rng.integers(1, 25)))
    assert _annotate_owl_support(copy.deepcopy(owl), NMS_IOU) == REF["_annotate_owl_support"](copy.deepcopy(owl))


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("per_cat", [False, True])
def test_semantic_bridges_match_notebook(seed, per_cat):
    rng = np.random.default_rng(seed)
    _, dets = _cluster_dets(rng, int(rng.integers(1, 30)), dup=(1, 3))
    by_cat = {}
    for d in dets:
        by_cat.setdefault(d["category_id"], []).append(d)
    pct = {c: float(rng.uniform(0.15, 0.4)) for c in rng.choice(SPECIAL, 6)} if per_cat else None
    ours, ref = copy.deepcopy(by_cat), copy.deepcopy(by_cat)
    _apply_lvis_semantic_bridges(ours, 0.22, pct)
    REF["_apply_lvis_semantic_bridges"](ref, 0.22, pct)
    assert ours == ref


@pytest.mark.parametrize("seed", range(150))
@pytest.mark.parametrize("threshold", [0.15, 0.22, 0.30])
def test_owl_yworld_consensus_matches_notebook(seed, threshold):
    rng = np.random.default_rng(seed)
    objects, owl = _cluster_dets(rng, int(rng.integers(0, 30)))
    yw = _yworld_from(rng, objects)
    pct = None
    if seed % 3 == 0:  # also cover the per-category-threshold code paths (Experiment 6)
        pct = {int(c): float(rng.uniform(0.15, 0.4)) for c in rng.choice(SPECIAL, 8)}
    ours = _merge_owl_and_yworld(copy.deepcopy(owl), copy.deepcopy(yw), 640, 480, threshold, pct,
                                 nms_iou=NMS_IOU, person_cid=NAME_TO_CID["person"])
    ref = REF["_merge_owl_and_yworld"](copy.deepcopy(owl), copy.deepcopy(yw), 640, 480,
                                       threshold=threshold, per_category_thresholds=pct)
    assert ours == ref


def test_consensus_branches_are_actually_exercised():
    """Guard against vacuous equivalence: the random scenarios must produce detections from both
    models, consensus merges and bridged categories."""
    seen_bridge, seen_merge, total = False, False, 0
    for seed in range(150):
        rng = np.random.default_rng(seed)
        objects, owl = _cluster_dets(rng, int(rng.integers(0, 30)))
        yw = _yworld_from(rng, objects)
        out = _merge_owl_and_yworld(owl, yw, 640, 480, 0.22, nms_iou=NMS_IOU, person_cid=17)
        total += len(out)
        owl_cats = {d["category_id"] for d in owl} | {d["category_id"] for d in yw}
        seen_bridge |= any(d["category_id"] not in owl_cats for d in out)
        seen_merge |= any(not any(d["bbox"] == x["bbox"] for x in owl + yw) for d in out)
    assert total > 500 and seen_bridge and seen_merge


class _StubDetector(EnsembleDetector):
    """EnsembleDetector with the two models replaced by fixed raw outputs (no torch needed)."""

    def __init__(self, owl, yw):
        super().__init__(CONFIG, VOCAB)
        self._owl, self._yw = owl, yw

    def owl_raw(self, image_rgb, templates):
        self.seen_templates = templates
        return copy.deepcopy(self._owl)

    def yworld_raw(self, image_rgb):
        return copy.deepcopy(self._yw)


def test_ensemble_detector_wiring_matches_notebook():
    rng = np.random.default_rng(7)
    objects, owl = _cluster_dets(rng, 20)
    yw = _yworld_from(rng, objects)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    det = _StubDetector(owl, yw)
    expected = REF["_merge_owl_and_yworld"](copy.deepcopy(owl), copy.deepcopy(yw), 640, 480, threshold=0.22)
    assert det(img) == expected  # defaults: config threshold 0.22 and the 4 templates
    assert det.seen_templates == CONFIG["detect"]["prompt_ensemble_templates"]
    assert det(img, score_threshold=0.3) == REF["_merge_owl_and_yworld"](
        copy.deepcopy(owl), copy.deepcopy(yw), 640, 480, threshold=0.3)


def test_yworld_failure_falls_back_to_owl_only_with_warning():
    det = EnsembleDetector(CONFIG, VOCAB)

    def broken_loader():
        raise RuntimeError("weights not found")

    det._load_yworld = broken_loader
    with pytest.warns(RuntimeWarning, match="YOLO-World unavailable"):
        assert det.yworld_raw(np.zeros((4, 4, 3), dtype=np.uint8)) == []


# Dense score grid around every single-model acceptance threshold: catches constant changes that
# random scenarios are unlikely to land on (e.g. +0.015 -> +0.016).
_SCORE_GRID = [round(float(s), 4) for s in np.arange(0.10, 0.50, 0.0005)]
_SMALL, _LARGE = [10.0, 10.0, 40.0, 40.0], [10.0, 10.0, 400.0, 300.0]  # rel. area 0.005 / 0.39


@pytest.mark.parametrize("cid", [17, 15, 59, 1])  # person, high-FP, high-FN, plain
@pytest.mark.parametrize("box", [_SMALL, _LARGE], ids=["small", "large"])
@pytest.mark.parametrize("threshold", [0.18, 0.22, 0.30])
def test_single_model_thresholds_on_dense_grid(cid, box, threshold):
    for s in _SCORE_GRID:
        yw_only = [{"category_id": cid, "score": s, "bbox": box}]
        owl_only = [{"category_id": cid, "score": s, "bbox": box}]
        for owl, yw in [([], yw_only), (owl_only, [])]:
            ours = _merge_owl_and_yworld(copy.deepcopy(owl), copy.deepcopy(yw), 640, 480, threshold,
                                         nms_iou=NMS_IOU, person_cid=17)
            ref = REF["_merge_owl_and_yworld"](copy.deepcopy(owl), copy.deepcopy(yw), 640, 480,
                                               threshold=threshold)
            assert ours == ref, (cid, box, threshold, s, bool(owl))


@pytest.mark.parametrize("threshold", [0.18, 0.22, 0.30])
def test_consensus_score_and_box_on_dense_grid(threshold):
    for so in _SCORE_GRID[::8]:
        for sy in _SCORE_GRID[::8]:
            owl = [{"category_id": 1, "score": so, "bbox": [10.0, 10.0, 100.0, 80.0]}]
            yw = [{"category_id": 1, "score": sy, "bbox": [14.0, 12.0, 96.0, 84.0]}]
            ours = _merge_owl_and_yworld(copy.deepcopy(owl), copy.deepcopy(yw), 640, 480, threshold,
                                         nms_iou=NMS_IOU, person_cid=17)
            ref = REF["_merge_owl_and_yworld"](copy.deepcopy(owl), copy.deepcopy(yw), 640, 480,
                                               threshold=threshold)
            assert ours == ref, (so, sy, threshold)

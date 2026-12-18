import copy
import functools
import hashlib
import json
import platform
import time
import traceback
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from notebook_reference import load_reference
from PIL import Image
from sklearn.cluster import KMeans

from scene_understanding.config import SEED, load_config
from scene_understanding.io.data import list_dev_images, list_test_images, load_image_rgb
from scene_understanding.pipeline import ScenePipeline
from scene_understanding.tracing import Tracer, _dataset_hash

CONFIG = load_config(overrides={"device": "cpu"})
VOCAB = {1: "horse", 2: "television set", 3: "chair"}
TIME_KEYS = {"t_start", "t_end", "duration", "traceback", "artifact"}


@pytest.fixture
def data_dir(tmp_path):
    root = tmp_path / "data"
    (root / "development" / "images").mkdir(parents=True)
    (root / "tpi_ia_2026_competition_public" / "test_images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, names in [("development/images", ["tpi_0001.jpg", "tpi_0002.jpg"]),
                         ("tpi_ia_2026_competition_public/test_images", ["test_0001.jpg"])]:
        for name in names:
            Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(root / split / name)
    (root / "scene_schema.json").write_text('{"type": "object"}', encoding="utf-8")
    return root


def _ref_tracing(data_dir, out_dir):
    """The notebook's tracing cells, bound to a temporary output dir."""
    traces, artifacts = out_dir / "traces", out_dir / "artifacts"
    traces.mkdir(parents=True)
    artifacts.mkdir(parents=True)
    ns = {"json": json, "np": np, "functools": functools, "hashlib": hashlib, "platform": platform,
          "time": time, "traceback": traceback, "contextmanager": contextmanager, "datetime": datetime,
          "timezone": timezone, "Counter": Counter, "defaultdict": defaultdict,
          "TRACES_DIR": traces, "ARTIFACTS_DIR": artifacts, "DATA_DIR": data_dir, "VOCAB": VOCAB,
          "CONFIG": CONFIG, "_TRACE_STATE": {"run_id": None, "image_id": None},
          "list_dev_images": lambda: list_dev_images(data_dir),
          "list_test_images": lambda: list_test_images(data_dir)}
    return load_reference("_dataset_hash", "_library_versions", "_gpu_info", "start_run", "current_image",
                          "_count", "_append_trace_record", "_save_artifact", "traced", "reconstruct_run",
                          "trace_analysis", "attribute_degradation", "attribute_degradation_all",
                          namespace=ns)


def _toy_run(start_run, current_image, traced):
    """Literal copy of the notebook's synthetic tracing test (cell 'Prueba sintetica')."""
    a = traced("toy_a", default_factory=lambda n: [])(lambda n: list(range(n)))
    b_ok = traced("toy_b", default_factory=lambda xs: [])(lambda xs: [x * 2 for x in xs])

    def _fail(xs):
        raise ValueError("synthetic failure")

    b_fail = traced("toy_b", default_factory=lambda xs: [])(_fail)
    run_id = start_run("smoke")
    with current_image("toy_img_ok"):
        b_ok(a(5))
    with current_image("toy_img_fail"):
        b_fail(a(3))
    return run_id


def _strip(recon):
    return {img: [{k: v for k, v in r.items() if k not in TIME_KEYS} for r in recs]
            for img, recs in recon["images"].items()}


def test_tracing_matches_notebook(data_dir, tmp_path):
    ref = _ref_tracing(data_dir, tmp_path / "ref")
    tracer = Tracer(tmp_path / "ours")
    ref_run = _toy_run(ref["start_run"], ref["current_image"], ref["traced"])
    our_run = _toy_run(lambda rid: tracer.start_run(CONFIG, data_dir, VOCAB, rid), tracer.current_image,
                       tracer.traced)

    ours, theirs = tracer.reconstruct_run(our_run), ref["reconstruct_run"](ref_run)
    assert _strip(ours) == _strip(theirs)
    for key in ("run_id", "seed", "config", "dataset_hash", "dataset_counts"):
        assert ours["meta"][key] == theirs["meta"][key]

    a, b = tracer.trace_analysis(our_run), ref["trace_analysis"](ref_run)
    assert (a["n_images"], a["errors_by_stage"]) == (b["n_images"], b["errors_by_stage"]) == (2, {"toy_b": 1})
    assert {s: t["n"] for s, t in a["timing_by_stage"].items()} == {s: t["n"] for s, t in b["timing_by_stage"].items()}
    assert tracer.attribute_degradation(our_run, "toy_img_fail") == "toy_b"
    assert tracer.attribute_degradation(our_run, "toy_img_ok") is None
    assert tracer.attribute_degradation_all(our_run) == ref["attribute_degradation_all"](ref_run) == Counter({"toy_b": 1})


def test_dataset_hash_matches_notebook(data_dir, tmp_path):
    ref = _ref_tracing(data_dir, tmp_path / "ref")
    assert _dataset_hash(data_dir, VOCAB) == ref["_dataset_hash"]()


def test_rerun_with_same_run_id_does_not_duplicate_records(data_dir, tmp_path):
    tracer = Tracer(tmp_path)
    for _ in range(2):
        run_id = _toy_run(lambda rid: tracer.start_run(CONFIG, data_dir, VOCAB, rid), tracer.current_image,
                          tracer.traced)
    assert sum(len(r) for r in tracer.reconstruct_run(run_id)["images"].values()) == 4


def test_traced_without_default_reraises_and_records(data_dir, tmp_path):
    tracer = Tracer(tmp_path)
    run_id = tracer.start_run(CONFIG, data_dir, VOCAB, "r")

    @tracer.traced("boom")
    def boom(x):
        raise KeyError("x")

    with tracer.current_image("img"), pytest.raises(KeyError):
        boom([1])
    (rec,) = tracer.reconstruct_run(run_id)["images"]["img"]
    assert rec["status"] == "error" and rec["n_out"] == 0


def test_traced_requires_start_run(tmp_path):
    with pytest.raises(RuntimeError):
        Tracer(tmp_path).traced("x")(lambda v: v)([1])


# ---------------------------------------------------------------- end-to-end pipeline wiring
def _stub_detector(image_rgb):
    h, w = image_rgb.shape[:2]
    return [{"category_id": 1, "score": 0.9, "bbox": [2.0, 3.0, w / 3, h / 2]},
            {"category_id": 3, "score": 0.6, "bbox": [w / 2, h / 2, w / 3, h / 3]},
            {"category_id": 2, "score": 0.4, "bbox": [0.0, 0.0, 4.0, 4.0]}]


def _stub_segmenter(image_rgb, detections):
    h, w = image_rgb.shape[:2]
    masks = []
    for i, d in enumerate(detections):
        m = np.zeros((h, w), dtype=bool)
        if i < 2:  # third mask empty -> object dropped by build_scene
            x, y, bw, bh = (int(v) for v in d["bbox"])
            m[y:y + bh, x:x + bw] = True
        masks.append(m)
    return masks


def _ref_pipeline():
    return load_reference(
        "GRID", "mask_area", "mask_area_ratio", "mask_centroid", "mask_bbox", "grid_position", "size_bucket",
        "geometry_properties", "PALETTE_RGB", "_PALETTE_LAB", "_nearest_palette_color", "dominant_color",
        "rle_encode", "rle_decode", "xywh_to_xyxy", "box_iou", "pairwise_relations", "_clip_bbox_to_image",
        "_refine_bbox_with_mask", "build_scene", "check_scene_consistency", "run_pipeline",
        namespace={"np": np, "cv2": cv2, "KMeans": KMeans, "SEED": SEED, "CONFIG": CONFIG, "Path": Path,
                   "load_image_rgb": load_image_rgb, "detect_prompt_ensemble": _stub_detector,
                   "segment": _stub_segmenter},
    )


def test_pipeline_run_matches_notebook(data_dir):
    ref = _ref_pipeline()
    pipe = ScenePipeline(CONFIG, VOCAB, detector=_stub_detector, segmenter=_stub_segmenter)
    for img in list_dev_images(data_dir) + list_test_images(data_dir):
        assert pipe.run(img) == ref["run_pipeline"](img)
        assert pipe.run(img, image_id="custom")["image"]["id"] == "custom"


def test_pipeline_run_traced(data_dir, tmp_path):
    pipe = ScenePipeline(CONFIG, VOCAB, detector=_stub_detector, segmenter=_stub_segmenter)
    tracer = Tracer(tmp_path)
    run_id = tracer.start_run(CONFIG, data_dir, VOCAB)
    images = list_dev_images(data_dir) + list_test_images(data_dir)
    stages = pipe.traced_stages(tracer)
    scenes = [pipe.run_traced(p, tracer, stages=stages) for p in images]
    assert scenes == [pipe.run(p) for p in images]
    recon = tracer.reconstruct_run(run_id)
    assert set(recon["images"]) == {p.stem for p in images}
    for recs in recon["images"].values():
        assert [r["stage"] for r in recs] == ["detect", "segment", "scene_build", "consistency"]
        assert all(r["status"] == "ok" for r in recs)
        assert recs[0]["n_out"] == 3 and recs[2]["n_out"] == 2  # empty mask dropped
        assert recs[0]["params"]["score_threshold"] == 0.22
    assert tracer.attribute_degradation_all(run_id) == Counter()


def test_pipeline_degrades_gracefully_when_a_stage_fails(data_dir, tmp_path):
    def broken_segmenter(image_rgb, detections):
        raise RuntimeError("CUDA out of memory")

    pipe = ScenePipeline(CONFIG, VOCAB, detector=_stub_detector, segmenter=broken_segmenter)
    tracer = Tracer(tmp_path)
    run_id = tracer.start_run(CONFIG, data_dir, VOCAB)
    img = list_test_images(data_dir)[0]
    scene = pipe.run_traced(img, tracer)
    assert scene["objects"] == []  # segment degraded to [] -> no objects, run continues
    assert tracer.attribute_degradation(run_id, img.stem) == "segment"


def test_default_models_are_lazy():
    """Building the pipeline must not load any model weights."""
    pipe = ScenePipeline(copy.deepcopy(CONFIG), VOCAB)
    assert type(pipe.detector).__name__ == "EnsembleDetector"
    assert type(pipe.segmenter).__name__ == "Sam2Segmenter"
    assert pipe.detector._owlv2 == {} and pipe.segmenter._sam2 == {}

"""End-to-end pipeline: image -> detections -> masks -> SceneJSON. Never reads ground truth."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scene_understanding.io.data import load_image_rgb
from scene_understanding.io.rle import rle_encode
from scene_understanding.scene.builder import build_scene
from scene_understanding.scene.consistency import check_scene_consistency
from scene_understanding.tracing import Tracer


class ScenePipeline:
    """``pipeline.run(image_path) -> SceneJSON``.

    ``detector`` / ``segmenter`` default to the adopted models (``EnsembleDetector`` and
    ``Sam2Segmenter``); any callables with the same signature can be injected (e.g. for tests).
    """

    def __init__(self, config: dict, vocab: dict[int, str], detector=None, segmenter=None):
        self.config = config
        self.vocab = vocab
        if detector is None:
            from scene_understanding.detection.ensemble import EnsembleDetector

            detector = EnsembleDetector(config, vocab)
        if segmenter is None:
            from scene_understanding.segmentation.sam2 import Sam2Segmenter

            segmenter = Sam2Segmenter(config)
        self.detector = detector
        self.segmenter = segmenter

    # ------------------------------------------------------------------ stages
    def build_scene(self, image_id, width, height, image_rgb, detections, masks) -> dict:
        return build_scene(image_id, width, height, image_rgb, detections, masks, self.config)

    def check_consistency(self, scene: dict) -> dict:
        return check_scene_consistency(scene, self.config["properties"]["size_thresholds_rel_area"])

    # ------------------------------------------------------------------ plain run
    def run(self, image_path, image_id: str = None) -> dict:
        """Full pipeline (detect -> segment -> build_scene) on ONE image, without reading or using
        annotations at any step. ``image_id`` defaults to the file name without extension (matches
        the ``image_id`` of ``sample_submission.csv``: ``tpi_0001``, ``test_0001``, ...)."""
        image_path = Path(image_path)
        image_rgb = load_image_rgb(image_path)
        return self.run_on_array(image_rgb, image_id if image_id is not None else image_path.stem)

    def run_on_array(self, image_rgb: np.ndarray, image_id: str) -> dict:
        h, w = image_rgb.shape[:2]
        detections = self.detector(image_rgb)
        masks = self.segmenter(image_rgb, detections)
        return self.build_scene(image_id, w, h, image_rgb, detections, masks)

    # ------------------------------------------------------------------ traced run
    def traced_stages(self, tracer: Tracer) -> dict:
        """Traced versions of every stage, with the same parameters, counters, graceful-degradation
        defaults and artifacts as the graded notebook."""
        cfg = self.config
        return {
            "detect": tracer.traced(
                "detect", model=cfg["detect"]["checkpoint"],
                params_fn=lambda: {"score_threshold": cfg["detect"]["score_threshold"],
                                   "nms_iou": cfg["detect"]["nms_iou"],
                                   "input_size": cfg["detect"]["input_size"],
                                   "prompt_ensemble_templates": cfg["detect"]["prompt_ensemble_templates"]},
                count_in=lambda image_rgb: 1, count_out=len,
                default_factory=lambda *a, **k: [],
                serialize=lambda dets: dets,
            )(self.detector),
            "segment": tracer.traced(
                "segment", model=cfg["segment"]["model"],
                params_fn=lambda: {"multimask_output": cfg["segment"]["multimask_output"],
                                   "postprocess": cfg["segment"]["postprocess"]},
                count_in=lambda image_rgb, detections: len(detections), count_out=len,
                default_factory=lambda *a, **k: [],
                serialize=lambda masks: [rle_encode(m) for m in masks],
            )(self.segmenter),
            "scene_build": tracer.traced(
                "scene_build",
                params_fn=lambda: {"size_thresholds_rel_area": cfg["properties"]["size_thresholds_rel_area"],
                                   "relation_margin_frac": cfg["properties"]["relation_margin_frac"],
                                   "max_relation_pairs": cfg["properties"]["max_relation_pairs"]},
                count_in=lambda image_id, width, height, image_rgb, detections, masks: len(detections),
                count_out=lambda scene: len(scene["objects"]),
                default_factory=lambda image_id, width, height, *a, **k: {
                    "image": {"id": image_id, "width": int(width), "height": int(height)},
                    "objects": [], "relations": [],
                    "_provenance": {"note": "scene_build fallo, ver traceback en la traza"},
                },
                serialize=lambda scene: scene,
            )(self.build_scene),
            "consistency": tracer.traced(
                "consistency",
                count_in=lambda scene: len(scene["objects"]),
                count_out=lambda res: res["n_ok"],
                default_factory=lambda scene, *a, **k: {
                    "errors": ["check_scene_consistency failed, see traceback in the trace"],
                    "n_checks": 0, "n_ok": 0, "score": 0.0,
                },
                serialize=lambda res: res,
            )(self.check_consistency),
        }

    def run_traced(self, image_path, tracer: Tracer, image_id: str = None, stages: dict = None) -> dict:
        """Same as ``run`` plus the consistency check, every stage traced (``tracer.start_run``
        must have been called). Pass ``stages`` (from ``traced_stages``) to reuse the wrappers."""
        stages = stages or self.traced_stages(tracer)
        image_path = Path(image_path)
        image_rgb = load_image_rgb(image_path)
        h, w = image_rgb.shape[:2]
        if image_id is None:
            image_id = image_path.stem
        with tracer.current_image(image_id):
            detections = stages["detect"](image_rgb)
            masks = stages["segment"](image_rgb, detections)
            scene = stages["scene_build"](image_id, w, h, image_rgb, detections, masks)
            stages["consistency"](scene)
        return scene

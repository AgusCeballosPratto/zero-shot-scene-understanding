"""The adopted detector: OWLv2 (4 prompt templates + visual synonyms) + YOLO-Worldv2, fused by
consensus. Requires the ``[models]`` extra; heavy imports are deferred so the rest of the package
works without torch.

Replaces the notebook's global model handles and caches (``_OWLV2``, ``_YWORLD``,
``_DET_OWL_RAW_CACHE``, ``_DET_YW_RAW_CACHE``) with instance attributes. Raw detections are cached
per image so threshold sweeps re-run only the (cheap) fusion step.
"""

from __future__ import annotations

import warnings

import numpy as np

from scene_understanding.detection.consensus import _merge_owl_and_yworld
from scene_understanding.detection.prompts import (
    build_owl_prompts,
    build_yworld_classes,
    candidate_labels,
    name_to_category_id,
)

YOLO_WORLD_WEIGHTS = "yolov8x-worldv2.pt"
YOLO_WORLD_IMGSZ = 1024
RAW_SCORE_FLOOR = 0.05  # raw detections kept before fusion (both models)


class EnsembleDetector:
    """``detector(image_rgb) -> list[{"category_id", "score", "bbox"}]`` with bbox in xywh pixels.

    Never receives annotations. Equivalent to ``detect_prompt_ensemble`` in the graded notebook.
    """

    def __init__(self, config: dict, vocab: dict[int, str]):
        self.config = config
        self.candidate_labels = candidate_labels(vocab)
        self.name_to_category_id = name_to_category_id(vocab)
        self._owlv2: dict = {}
        self._yworld: dict = {}
        self._owl_raw_cache: dict = {}
        self._yw_raw_cache: dict = {}

    # ------------------------------------------------------------------ model loading
    def _load_owlv2(self):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        ckpt = self.config["detect"]["checkpoint"]
        if self._owlv2.get("ckpt") != ckpt:
            self._owlv2.clear()
            self._owlv2["processor"] = Owlv2Processor.from_pretrained(ckpt)
            self._owlv2["model"] = (
                Owlv2ForObjectDetection.from_pretrained(ckpt).to(self.config["device"]).eval()
            )
            self._owlv2["ckpt"] = ckpt
        return self._owlv2["processor"], self._owlv2["model"]

    def _load_yworld(self):
        if "model" not in self._yworld:
            from ultralytics import YOLOWorld

            m = YOLOWorld(YOLO_WORLD_WEIGHTS)
            yw_labels, yw_cids = build_yworld_classes(self.candidate_labels, self.name_to_category_id)
            m.set_classes(yw_labels)
            self._yworld["model"] = m
            self._yworld["cids"] = yw_cids
        return self._yworld["model"], self._yworld["cids"]

    # ------------------------------------------------------------------ raw detections
    def owl_raw(self, image_rgb: np.ndarray, templates: list[str]) -> list[dict]:
        import torch
        from PIL import Image

        processor, model = self._load_owlv2()
        size_cfg = tuple(sorted(processor.image_processor.size.items()))
        key = (self.config["detect"]["checkpoint"], tuple(templates), "syn_v2", size_cfg,
               image_rgb.shape, hash(image_rgb.tobytes()))
        if key not in self._owl_raw_cache:
            pil_img = Image.fromarray(image_rgb)
            flat_prompts, flat_names = build_owl_prompts(
                templates, self.candidate_labels, self.name_to_category_id)
            with torch.no_grad():
                inputs = processor(text=[flat_prompts], images=pil_img,
                                   return_tensors="pt").to(self.config["device"])
                outputs = model(**inputs)
                target_sizes = torch.tensor([pil_img.size[::-1]])  # (H, W)
                results = processor.post_process_object_detection(
                    outputs=outputs, target_sizes=target_sizes, threshold=RAW_SCORE_FLOOR,
                )[0]
            owl_raw = []
            for box_xyxy, score, label_idx in zip(results["boxes"], results["scores"], results["labels"]):
                name = flat_names[int(label_idx)]
                x1, y1, x2, y2 = [float(v) for v in box_xyxy]
                owl_raw.append({
                    "category_id": self.name_to_category_id[name],
                    "score": float(score),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                })
            self._owl_raw_cache[key] = owl_raw
        return self._owl_raw_cache[key]

    def yworld_raw(self, image_rgb: np.ndarray) -> list[dict]:
        key = ("yolov8x-worldv2_1024_syn_v2", image_rgb.shape, hash(image_rgb.tobytes()))
        if key not in self._yw_raw_cache:
            yw_raw = []
            try:
                yw, yw_cids = self._load_yworld()
                yw_res = yw.predict(
                    image_rgb[:, :, ::-1], imgsz=YOLO_WORLD_IMGSZ, conf=RAW_SCORE_FLOOR, iou=0.50,
                    augment=True, verbose=False,
                )[0]
                for box_xyxy, score, cls_idx in zip(yw_res.boxes.xyxy.cpu().numpy(),
                                                    yw_res.boxes.conf.cpu().numpy(),
                                                    yw_res.boxes.cls.cpu().numpy()):
                    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
                    yw_raw.append({
                        "category_id": yw_cids[int(cls_idx)],
                        "score": float(score),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                    })
            except Exception as exc:  # same fallback as the notebook: continue with OWLv2 only
                warnings.warn(f"YOLO-World unavailable, falling back to OWLv2 only: {exc!r}",
                              RuntimeWarning, stacklevel=2)
            self._yw_raw_cache[key] = yw_raw
        return self._yw_raw_cache[key]

    # ------------------------------------------------------------------ public API
    def __call__(self, image_rgb: np.ndarray, score_threshold: float = None,
                 templates: list[str] = None,
                 per_category_thresholds: dict[int, float] = None) -> list[dict]:
        templates = self.config["detect"]["prompt_ensemble_templates"] if templates is None else templates
        threshold = self.config["detect"]["score_threshold"] if score_threshold is None else score_threshold
        img_h, img_w = image_rgb.shape[:2]
        return _merge_owl_and_yworld(
            self.owl_raw(image_rgb, templates),
            self.yworld_raw(image_rgb),
            img_w, img_h,
            threshold=threshold,
            per_category_thresholds=per_category_thresholds,
            nms_iou=self.config["detect"]["nms_iou"],
            person_cid=self.name_to_category_id.get("person", -1),
        )

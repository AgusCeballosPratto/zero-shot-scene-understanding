"""SAM2 segmenter. Requires the ``[models]`` extra; heavy imports are deferred.

Replaces the notebook's ``segment`` function and its globals (``_SAM2``, ``_SEG_CACHE``).
"""

from __future__ import annotations

import numpy as np

from scene_understanding.segmentation.postprocess import _postprocess_mask, _resolve_duplicate_masks

_SAM2_HF_ID = {
    "sam2.1_hiera_tiny": "facebook/sam2.1-hiera-tiny",
    "sam2.1_hiera_small": "facebook/sam2.1-hiera-small",
    "sam2.1_hiera_base_plus": "facebook/sam2.1-hiera-base-plus",
    "sam2.1_hiera_large": "facebook/sam2.1-hiera-large",
}


class Sam2Segmenter:
    """``segmenter(image_rgb, detections) -> list[bool mask (H, W)]``, one per detection, same order.

    Each detection's box is used as the SAM2 prompt (one mask per box, ``multimask_output=False``).
    """

    def __init__(self, config: dict):
        self.config = config
        self._sam2: dict = {}
        self._cache: dict = {}

    def _load_sam2(self):
        if "predictor" not in self._sam2:
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            hf_id = _SAM2_HF_ID[self.config["segment"]["model"]]
            self._sam2["predictor"] = SAM2ImagePredictor.from_pretrained(hf_id, device=self.config["device"])
        return self._sam2["predictor"]

    def _predict(self, predictor, boxes_xyxy):
        try:
            import torch
        except ImportError:  # only reachable with an injected predictor (tests)
            return predictor.predict(box=boxes_xyxy, multimask_output=self.config["segment"]["multimask_output"])
        with torch.no_grad():
            return predictor.predict(box=boxes_xyxy, multimask_output=self.config["segment"]["multimask_output"])

    def __call__(self, image_rgb: np.ndarray, detections: list[dict]) -> list[np.ndarray]:
        if not detections:
            return []
        seg = self.config["segment"]
        pp = seg["postprocess"]
        boxes_key = tuple((d["category_id"], tuple(round(float(v), 2) for v in d["bbox"])) for d in detections)
        cache_key = (
            seg["model"], seg["multimask_output"], "dedup_v3",
            pp.get("clip_to_box"), pp.get("min_component_px", 0), pp.get("fill_holes"),
            image_rgb.shape, hash(image_rgb.tobytes()), boxes_key,
        )
        if cache_key not in self._cache:
            predictor = self._load_sam2()
            predictor.set_image(image_rgb)
            boxes_xyxy = np.array([[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2],
                                    d["bbox"][1] + d["bbox"][3]] for d in detections])
            masks, scores, _ = self._predict(predictor, boxes_xyxy)
            if masks.ndim == 4:
                best = scores.argmax(axis=1)
                masks = masks[np.arange(len(masks)), best]
            out_masks = [_postprocess_mask(masks[i], detections[i]["bbox"], pp) for i in range(len(detections))]
            self._cache[cache_key] = _resolve_duplicate_masks(detections, out_masks)
        return self._cache[cache_key]

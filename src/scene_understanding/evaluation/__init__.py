"""[EVAL] Evaluation code. The ONLY package allowed to read ground-truth annotations.

Nothing under ``scene_understanding`` outside this package may import it
(enforced by ``tests/test_no_gt_leakage.py``).
"""

from scene_understanding.evaluation.annotations import load_dev_annotations
from scene_understanding.evaluation.holdout import evaluate_detection, evaluate_segmentation, gt_for_image
from scene_understanding.evaluation.lvis import aggregate, evaluate_image
from scene_understanding.evaluation.masks import mask_iou, polygon_to_mask
from scene_understanding.evaluation.splits import make_splits

__all__ = [
    "aggregate",
    "evaluate_detection",
    "evaluate_image",
    "evaluate_segmentation",
    "gt_for_image",
    "load_dev_annotations",
    "make_splits",
    "mask_iou",
    "polygon_to_mask",
]

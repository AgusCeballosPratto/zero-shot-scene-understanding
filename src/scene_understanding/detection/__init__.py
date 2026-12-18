"""Open-vocabulary detection: box geometry, class-aware NMS and (GPU) detectors."""

from scene_understanding.detection.boxes import box_iou, xywh_to_xyxy
from scene_understanding.detection.nms import nms_per_class

__all__ = ["box_iou", "nms_per_class", "xywh_to_xyxy"]

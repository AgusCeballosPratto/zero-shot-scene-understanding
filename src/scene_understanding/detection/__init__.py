"""Open-vocabulary detection: OWLv2 + YOLO-Worldv2 consensus ensemble, box geometry and NMS."""

from scene_understanding.detection.boxes import box_iou, xywh_to_xyxy
from scene_understanding.detection.ensemble import EnsembleDetector
from scene_understanding.detection.nms import nms_per_class

__all__ = ["EnsembleDetector", "box_iou", "nms_per_class", "xywh_to_xyxy"]

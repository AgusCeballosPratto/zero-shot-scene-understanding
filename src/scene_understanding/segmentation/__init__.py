"""Instance segmentation with SAM2, prompted by the detector's boxes (never GT boxes)."""

from scene_understanding.segmentation.postprocess import _postprocess_mask, _resolve_duplicate_masks
from scene_understanding.segmentation.sam2 import Sam2Segmenter

__all__ = ["Sam2Segmenter", "_postprocess_mask", "_resolve_duplicate_masks"]

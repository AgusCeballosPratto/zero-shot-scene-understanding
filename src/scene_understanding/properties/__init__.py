"""Object properties derived ONLY from the predicted mask (never from ground truth)."""

from scene_understanding.properties.color import PALETTE_RGB, dominant_color
from scene_understanding.properties.geometry import (
    GRID,
    geometry_properties,
    grid_position,
    mask_area,
    mask_area_ratio,
    mask_bbox,
    mask_centroid,
    size_bucket,
)

__all__ = [
    "GRID",
    "PALETTE_RGB",
    "dominant_color",
    "geometry_properties",
    "grid_position",
    "mask_area",
    "mask_area_ratio",
    "mask_bbox",
    "mask_centroid",
    "size_bucket",
]

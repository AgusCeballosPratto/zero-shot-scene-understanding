"""[EVAL] Ground-truth annotation loading (LVIS / COCO format)."""

from __future__ import annotations

import json
from pathlib import Path


def load_dev_annotations(data_dir: Path) -> dict:
    """COCO/LVIS: ``images[]``, ``categories[]``, ``annotations[]`` (bbox xywh, segmentation as COCO
    polygons, ``neg_category_ids`` / ``not_exhaustive_category_ids`` per image). EDA/EVAL ONLY."""
    with open(Path(data_dir) / "development" / "annotations.json", encoding="utf-8") as f:
        return json.load(f)

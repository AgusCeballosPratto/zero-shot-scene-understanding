"""Kaggle submission: 80 rows (``image_id``, ``SceneJSON``) in the order of sample_submission.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from scene_understanding.io.schema import validate_scene


def _scene_bbox_to_xyxy(scene: dict) -> dict:
    """Return a COPY of ``scene`` with every object's bbox converted from xywh (the pipeline's
    internal convention, same as the GT) to xyxy ``[xmin, ymin, xmax, ymax]``.

    Empirically confirmed: Kaggle's grader rejected an xywh submission with "bbox must satisfy
    0 <= xmin < xmax and 0 <= ymin < ymax" -- it reads the four numbers as xyxy. The schema does
    not say so, but the competition grader requires it. Geometry, relations and consistency keep
    using xywh; this conversion is ONLY for the submission output."""
    scene = json.loads(json.dumps(scene))
    for obj in scene["objects"]:
        x, y, w, h = obj["bbox"]
        xmax, ymax = x + max(w, 1e-3), y + max(h, 1e-3)
        obj["bbox"] = [x, y, xmax, ymax]
    return scene


def build_submission(sample_rows: list[dict], get_scene, benchmark_scenes: dict) -> list[dict]:
    """[PIPELINE] Rows in the SAME order as sample_submission.csv. Benchmark images
    (``benchmark_scenes``) carry their ``questions`` (and ``questions_llm``); the rest come from
    ``get_scene(image_id)``. Boxes converted to xyxy for Kaggle's grader."""
    out_rows = []
    for row in sample_rows:
        image_id = row["image_id"]
        scene = benchmark_scenes[image_id] if image_id in benchmark_scenes else get_scene(image_id)
        scene = _scene_bbox_to_xyxy(scene)
        out_rows.append({"image_id": image_id, "SceneJSON": json.dumps(scene, ensure_ascii=False)})
    return out_rows


def validate_submission_rows(rows: list[dict], schema: dict) -> dict[str, list[str]]:
    """Schema errors plus Kaggle's xyxy rule, per image_id (empty dict = valid submission)."""
    invalid = {}
    for r in rows:
        scene = json.loads(r["SceneJSON"])
        errs = validate_scene(scene, schema)
        for obj in scene["objects"]:
            xmin, ymin, xmax, ymax = obj["bbox"]
            if not (0 <= xmin < xmax and 0 <= ymin < ymax):
                errs.append(f"{obj['id']}: invalid xyxy bbox for Kaggle {obj['bbox']}")
        if errs:
            invalid[r["image_id"]] = errs
    return invalid


def write_submission(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "SceneJSON"])
        writer.writeheader()
        writer.writerows(rows)
    return path

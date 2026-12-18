"""Loaders for the competition data that the pipeline is allowed to see.

None of these functions read ground-truth annotations. Annotation loading lives in
``scene_understanding.evaluation`` and is never imported by the inference pipeline.

Expected layout of ``data_dir`` (as mounted by Kaggle)::

    data_dir/
    ├── scene_schema.json
    ├── sample_submission.csv
    ├── development/images/*.jpg            (+ annotations.json, EVAL only)
    ├── tpi_ia_2026_competition_public/
    │   ├── categories.csv
    │   └── test_images/*.jpg
    └── tpi_2026_qa_public/questions_dev.jsonl
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

KAGGLE_INPUT = Path("/kaggle/input")


def _looks_like_data_dir(p: Path) -> bool:
    return (p / "scene_schema.json").exists()


def find_data_dir(root: str | Path = KAGGLE_INPUT, max_depth: int = 6) -> Path | None:
    """Breadth-first search (bounded depth) for the folder that contains ``scene_schema.json``.

    The path is searched instead of hard-coded because Kaggle may mount the competition under
    ``/kaggle/input/<name>`` or ``/kaggle/input/competitions/<name>`` depending on how the input
    was added.
    """
    root = Path(root)
    if not root.exists():
        return None
    queue = [(root, 0)]
    while queue:
        current, depth = queue.pop(0)
        if _looks_like_data_dir(current):
            return current.resolve()
        if depth >= max_depth:
            continue
        try:
            children = sorted(c for c in current.iterdir() if c.is_dir())
        except (PermissionError, OSError):
            continue
        queue.extend((c, depth + 1) for c in children)
    return None


def list_dev_images(data_dir: Path) -> list[Path]:
    return sorted((Path(data_dir) / "development" / "images").glob("*.jpg"))


def list_test_images(data_dir: Path) -> list[Path]:
    return sorted((Path(data_dir) / "tpi_ia_2026_competition_public" / "test_images").glob("*.jpg"))


def load_image_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    return np.array(Image.open(path).convert("RGB"))


def load_vocab(data_dir: Path) -> dict[int, str]:
    """category_id (1..120) -> name. The evaluable vocabulary, NOT annotations of any image."""
    vocab = {}
    path = Path(data_dir) / "tpi_ia_2026_competition_public" / "categories.csv"
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vocab[int(row["category_id"])] = row["category_name"]
    return vocab


def load_sample_submission(data_dir: Path) -> list[dict]:
    with open(Path(data_dir) / "sample_submission.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_questions_dev(data_dir: Path) -> list[dict]:
    """Benchmark questions (input), NOT the answers / derived ground truth."""
    with open(Path(data_dir) / "tpi_2026_qa_public" / "questions_dev.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

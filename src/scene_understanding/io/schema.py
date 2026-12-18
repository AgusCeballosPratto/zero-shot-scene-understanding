"""SceneJSON validation against the competition's JSON Schema (Draft 2020-12)."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema


def load_scene_schema(data_dir: Path) -> dict:
    with open(Path(data_dir) / "scene_schema.json", encoding="utf-8") as f:
        return json.load(f)


def validate_scene(scene: dict, schema: dict) -> list[str]:
    """Return a list of error messages (empty list = valid)."""
    validator = jsonschema.Draft202012Validator(schema)
    return [f"{'.'.join(str(p) for p in e.path)}: {e.message}" for e in validator.iter_errors(scene)]

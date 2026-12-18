import csv
import json
from collections import defaultdict

import numpy as np
import pytest
from notebook_reference import load_reference

from scene_understanding.io import (
    find_data_dir,
    list_dev_images,
    list_test_images,
    load_questions_dev,
    load_sample_submission,
    load_scene_schema,
    load_vocab,
    rle_area,
    rle_decode,
    rle_encode,
    validate_scene,
)

REF = load_reference("rle_encode", "rle_decode", "rle_area", namespace={"np": np})


def _random_masks(n=200, seed=42):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        h, w = rng.integers(1, 60, size=2)
        yield rng.random((h, w)) > rng.uniform(0.05, 0.95)
    yield np.zeros((10, 10), dtype=bool)
    yield np.ones((7, 3), dtype=bool)
    yield np.zeros((0, 5), dtype=bool)


@pytest.mark.parametrize("mask", list(_random_masks()))
def test_rle_matches_notebook_and_roundtrips(mask):
    rle = rle_encode(mask)
    assert rle == REF["rle_encode"](mask)
    assert rle_area(rle) == REF["rle_area"](rle) == int(mask.sum())
    if mask.size:
        assert np.array_equal(rle_decode(rle), mask)
        assert np.array_equal(rle_decode(rle), REF["rle_decode"](rle))


def test_rle_starts_with_zero_run_when_first_pixel_is_set():
    m = np.array([[1, 0], [1, 1]], dtype=bool)
    assert rle_encode(m)["counts"][0] == 0


def test_rle_decode_rejects_inconsistent_counts():
    with pytest.raises(ValueError):
        rle_decode({"size": [2, 2], "counts": [1, 1]})


def test_rle_encode_rejects_non_2d():
    with pytest.raises(ValueError):
        rle_encode(np.zeros((2, 2, 2)))


@pytest.fixture
def fake_data_dir(tmp_path):
    """Minimal replica of the Kaggle layout, nested to exercise the BFS discovery."""
    root = tmp_path / "kaggle_input" / "competitions" / "tpi"
    (root / "development" / "images").mkdir(parents=True)
    (root / "tpi_ia_2026_competition_public" / "test_images").mkdir(parents=True)
    (root / "tpi_2026_qa_public").mkdir(parents=True)
    for name in ["b.jpg", "a.jpg"]:
        (root / "development" / "images" / name).touch()
        (root / "tpi_ia_2026_competition_public" / "test_images" / name).touch()
    with open(root / "tpi_ia_2026_competition_public" / "categories.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category_id", "category_name"])
        w.writerows([[1, "horse"], [2, "television set"]])
    with open(root / "sample_submission.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "SceneJSON"])
        w.writerow(["test_0001", "{}"])
    (root / "tpi_2026_qa_public" / "questions_dev.jsonl").write_text(
        '{"id": 1, "type": "count"}\n{"id": 2, "type": "exists"}\n', encoding="utf-8")
    schema = {"type": "object", "required": ["image", "objects"],
              "properties": {"objects": {"type": "array"}}}
    (root / "scene_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    return root


def test_find_data_dir_bfs(fake_data_dir, tmp_path):
    assert find_data_dir(tmp_path / "kaggle_input") == fake_data_dir.resolve()
    assert find_data_dir(tmp_path / "missing") is None
    assert find_data_dir(tmp_path / "kaggle_input", max_depth=1) is None


def test_loaders(fake_data_dir):
    assert [p.name for p in list_dev_images(fake_data_dir)] == ["a.jpg", "b.jpg"]
    assert [p.name for p in list_test_images(fake_data_dir)] == ["a.jpg", "b.jpg"]
    assert load_vocab(fake_data_dir) == {1: "horse", 2: "television set"}
    assert load_sample_submission(fake_data_dir) == [{"image_id": "test_0001", "SceneJSON": "{}"}]
    assert [q["type"] for q in load_questions_dev(fake_data_dir)] == ["count", "exists"]


def test_validate_scene_matches_notebook(fake_data_dir):
    import jsonschema

    schema = load_scene_schema(fake_data_dir)
    ref = load_reference("validate_scene", namespace={"jsonschema": jsonschema, "SCENE_SCHEMA": schema,
                                                      "defaultdict": defaultdict})
    for scene in [{"image": {}, "objects": []}, {"image": {}}, {"objects": "x"}]:
        assert validate_scene(scene, schema) == ref["validate_scene"](scene)
    assert validate_scene({"image": {}, "objects": []}, schema) == []
    assert validate_scene({"objects": "x"}, schema)

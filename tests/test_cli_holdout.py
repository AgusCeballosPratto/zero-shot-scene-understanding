import csv
import json
from collections import defaultdict

import cv2
import numpy as np
import pytest
from notebook_reference import load_reference
from PIL import Image

from scene_understanding import cli
from scene_understanding.config import load_config
from scene_understanding.detection import EnsembleDetector
from scene_understanding.detection.boxes import box_iou
from scene_understanding.evaluation import evaluate_detection, evaluate_segmentation, gt_for_image
from scene_understanding.evaluation.lvis import aggregate, evaluate_image
from scene_understanding.evaluation.masks import mask_iou, polygon_to_mask
from scene_understanding.io.data import load_image_rgb
from scene_understanding.io.rle import rle_decode, rle_encode
from scene_understanding.segmentation import Sam2Segmenter

CONFIG = load_config(overrides={"device": "cpu"})
VOCAB = {1: "person", 2: "chair", 3: "book", 4: "cup"}


def stub_detector(image_rgb, score_threshold=None):
    h, w = image_rgb.shape[:2]
    thr = 0.22 if score_threshold is None else score_threshold
    dets = [{"category_id": 1, "score": 0.9, "bbox": [4.0, 4.0, w / 3, h / 2]},
            {"category_id": 3, "score": 0.5, "bbox": [w / 2, h / 2, w / 4, h / 4]},
            {"category_id": 2, "score": 0.3, "bbox": [w - 12.0, 2.0, 10.0, 10.0]},
            {"category_id": 4, "score": 0.2, "bbox": [1.0, h - 9.0, 8.0, 8.0]}]
    return [d for d in dets if d["score"] >= thr]


def stub_segmenter(image_rgb, detections):
    h, w = image_rgb.shape[:2]
    out = []
    for d in detections:
        m = np.zeros((h, w), dtype=bool)
        x, y, bw, bh = (int(v) for v in d["bbox"])
        m[y:y + bh, x:x + bw] = True
        out.append(m)
    return out


@pytest.fixture
def data_dir(tmp_path):
    root = tmp_path / "kaggle" / "competition"
    dev, test = root / "development" / "images", root / "tpi_ia_2026_competition_public" / "test_images"
    dev.mkdir(parents=True)
    test.mkdir(parents=True)
    (root / "tpi_2026_qa_public").mkdir()
    rng = np.random.default_rng(0)
    images, anns = [], []
    for i in range(1, 7):
        Image.fromarray(rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)).save(dev / f"tpi_{i:04d}.jpg")
        images.append({"id": i, "file_name": f"tpi_{i:04d}.jpg", "width": 80, "height": 60,
                       "neg_category_ids": [2] if i % 2 else [], "not_exhaustive_category_ids": [4]})
        for k, (cid, box) in enumerate([(1, [5, 5, 25, 30]), (3, [40, 30, 20, 15]), (1, [60, 40, 10, 10])]):
            x, y, w, h = box
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cid, "bbox": box, "area": w * h,
                         "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]})
    for i in range(1, 3):
        Image.fromarray(rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)).save(test / f"test_{i:04d}.jpg")
    (root / "development" / "annotations.json").write_text(
        json.dumps({"images": images, "annotations": anns,
                    "categories": [{"id": c, "name": n} for c, n in VOCAB.items()]}), encoding="utf-8")
    with open(root / "tpi_ia_2026_competition_public" / "categories.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category_id", "category_name"])
        w.writerows(VOCAB.items())
    with open(root / "sample_submission.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "SceneJSON"])
        w.writerows([["test_0001", "{}"], ["tpi_0001", "{}"], ["test_0002", "{}"], ["tpi_0002", "{}"]])
    questions = [
        {"question_id": "q1", "image_file": "images/tpi_0001.jpg", "type": "count", "class_en": ["person"],
         "question": '¿Cuántas instancias de la categoría "persona" aparecen en la imagen?'},
        {"question_id": "q2", "image_file": "images/tpi_0001.jpg", "type": "relation", "class_en": ["person", "book"],
         "question": '¿La instancia de "persona" está a la izquierda de la instancia de "libro"?'},
        {"question_id": "q3", "image_file": "images/tpi_0002.jpg", "type": "description", "class_en": [],
         "question": "Describí brevemente la escena."},
    ]
    (root / "tpi_2026_qa_public" / "questions_dev.jsonl").write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in questions), encoding="utf-8")
    schema = {"type": "object", "required": ["image", "objects", "relations"]}
    (root / "scene_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    return root


@pytest.fixture
def stub_models(monkeypatch):
    monkeypatch.setattr(EnsembleDetector, "__call__", lambda self, img, **kw: stub_detector(img, **kw))
    monkeypatch.setattr(Sam2Segmenter, "__call__", lambda self, img, dets: stub_segmenter(img, dets))


# ---------------------------------------------------------------- hold-out evaluation vs notebook
def _ref(data_dir, annotations):
    ns = {"np": np, "cv2": cv2, "defaultdict": defaultdict, "DATA_DIR": data_dir,
          "IMAGES_BY_ID": {im["id"]: im for im in annotations["images"]}, "DEV_ANNS": annotations["annotations"],
          "_file_name_by_id": {im["id"]: im["file_name"] for im in annotations["images"]},
          "load_image_rgb": load_image_rgb, "detect_prompt_ensemble": stub_detector, "segment": stub_segmenter,
          "rle_encode": rle_encode, "rle_decode": rle_decode, "box_iou": box_iou, "BEST_THRESHOLD": 0.22}
    return load_reference("evaluate_image", "aggregate", "mask_iou", "_polygon_to_mask", "_gt_for_image",
                          "_detections_for_split", "_run_segment_eval",
                          namespace={**ns, "_rle_roundtrip_checked": 0})


def test_holdout_evaluation_matches_notebook(data_dir):
    annotations = json.loads((data_dir / "development" / "annotations.json").read_text(encoding="utf-8"))
    ref = _ref(data_dir, annotations)
    ids = [1, 2, 3, 4, 5, 6]
    for iid in ids:
        assert gt_for_image(annotations, iid) == ref["_gt_for_image"](iid)
    for thr in (0.15, 0.22, 0.4):
        assert evaluate_detection(stub_detector, data_dir, annotations, ids, thr) == \
            ref["aggregate"](ref["_detections_for_split"](ids, thr))
    for oracle in (False, True):
        ours = evaluate_segmentation(stub_detector, stub_segmenter, data_dir, annotations, ids,
                                     use_gt_boxes=oracle, score_threshold=0.22)
        r, ious = ref["_run_segment_eval"](ids, use_gt_boxes=oracle)
        assert ours == {**ref["aggregate"](r), "mean_iou_tp": float(np.mean(ious)) if ious else None}
    assert polygon_to_mask([[0, 0, 4, 0, 4, 4]], 6, 6).any() and mask_iou(rle_encode(np.ones((2, 2))),
                                                                          rle_encode(np.ones((2, 2)))) == 1.0
    assert aggregate([evaluate_image([], [], [], [])])["f1"] == 0.0


# ---------------------------------------------------------------- CLI end to end (stub models)
def test_cli_predict_and_validate(data_dir, tmp_path, stub_models, capsys):
    out = tmp_path / "scenes"
    img = data_dir / "development" / "images" / "tpi_0001.jpg"
    assert cli.main(["predict", str(img), "--data-dir", str(data_dir), "--out", str(out), "--pretty"]) == 0
    scene = json.loads((out / "tpi_0001.json").read_text(encoding="utf-8"))
    assert scene["image"] == {"id": "tpi_0001", "width": 80, "height": 60} and len(scene["objects"]) == 3
    assert cli.main(["validate", str(out / "tpi_0001.json"), "--schema", str(data_dir / "scene_schema.json")]) == 0


def test_cli_submit_reproduces_notebook_layout(data_dir, tmp_path, stub_models):
    out = tmp_path / "submission.csv"
    assert cli.main(["submit", "--data-dir", str(data_dir), "--out", str(out), "--no-llm"]) == 0
    with open(out, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["image_id"] for r in rows] == ["test_0001", "tpi_0001", "test_0002", "tpi_0002"]
    scenes = {r["image_id"]: json.loads(r["SceneJSON"]) for r in rows}
    assert "questions" not in scenes["test_0001"]
    q = {x["question_id"]: x for x in scenes["tpi_0001"]["questions"]}
    assert q["q1"]["normalized_answer"] == 1 and q["q2"]["normalized_answer"] in ("yes", "no")
    for scene in scenes.values():
        for o in scene["objects"]:
            x1, y1, x2, y2 = o["bbox"]
            assert 0 <= x1 < x2 and 0 <= y1 < y2  # xyxy for Kaggle


def test_make_submission_with_llm(data_dir, stub_models):
    def fake_llm(prompt, max_new_tokens=None):
        if "Pregunta:" in prompt:
            return '{"operation": "count", "categories": ["person"]}'
        return "La escena muestra una persona."

    rows = cli.make_submission(CONFIG, data_dir, use_llm=True, llm_generate=fake_llm, progress=False)
    scene = json.loads(next(r["SceneJSON"] for r in rows if r["image_id"] == "tpi_0001"))
    assert list(scene)[-2:] == ["questions", "questions_llm"]  # same key order as the graded file
    llm = {x["question_id"]: x for x in scene["questions_llm"]}
    # The relation question is validated against its text: the operation is corrected to "relation"
    # and the predicate inferred ("a la izquierda"). Only "persona" resolves via the alias table.
    assert llm["q2"]["interpreted_query"]["operation"] == "relation"
    assert llm["q2"]["interpreted_query"]["predicate"] == "left_of"
    assert llm["q2"]["interpreted_query"]["categories"] == ["person"]
    assert llm["q1"]["normalized_answer"] == 1


def test_cli_requires_data(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["submit", "--data-dir", str(tmp_path / "nothing")])

"""Command-line interface: ``scene-understanding {predict, ask, submit, evaluate}``.

Examples::

    scene-understanding predict photo.jpg --categories data/.../categories.csv --out scenes/
    scene-understanding ask scenes/photo.json "¿Cuántas personas hay?" --categories .../categories.csv
    scene-understanding submit --data-dir /kaggle/input/<competition> --out submission.csv
    scene-understanding evaluate --data-dir /kaggle/input/<competition> --oracle
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from scene_understanding.config import load_config, set_seed
from scene_understanding.io.data import (
    find_data_dir,
    load_questions_dev,
    load_sample_submission,
    load_vocab,
)
from scene_understanding.io.schema import load_scene_schema, validate_scene


# ---------------------------------------------------------------------------- helpers
def _load_vocab_csv(path: Path) -> dict[int, str]:
    with open(path, encoding="utf-8") as f:
        return {int(r["category_id"]): r["category_name"] for r in csv.DictReader(f)}


def _resolve_data_dir(arg: str | None) -> Path:
    data_dir = Path(arg) if arg else None
    if data_dir is None or not (data_dir / "scene_schema.json").exists():
        data_dir = find_data_dir(data_dir or "/kaggle/input")
    if data_dir is None:
        sys.exit("Competition data not found: pass --data-dir (folder that contains scene_schema.json).")
    return data_dir


def _resolve_vocab(args) -> dict[int, str]:
    if getattr(args, "categories", None):
        return _load_vocab_csv(Path(args.categories))
    return load_vocab(_resolve_data_dir(getattr(args, "data_dir", None)))


def _image_path(data_dir: Path, image_id: str) -> Path:
    if image_id.startswith("test_"):
        return data_dir / "tpi_ia_2026_competition_public" / "test_images" / f"{image_id}.jpg"
    return data_dir / "development" / "images" / f"{image_id}.jpg"


# ---------------------------------------------------------------------------- submission
def make_submission(config: dict, data_dir: Path, use_llm: bool = True, pipeline=None, llm_generate=None,
                    progress: bool = True) -> list[dict]:
    """Reproduce the graded submission: scenes for every row of sample_submission.csv, and the 20
    benchmark images with ``questions`` (deterministic) and ``questions_llm`` (LLM)."""
    from scene_understanding.pipeline import ScenePipeline
    from scene_understanding.qa import (
        LLMQuestionAnswerer,
        QAEngine,
        resolve_benchmark_questions,
        resolve_benchmark_questions_llm,
    )
    from scene_understanding.submission import build_submission

    vocab = load_vocab(data_dir)
    pipeline = pipeline or ScenePipeline(config, vocab)
    cache: dict[str, dict] = {}

    def get_scene(image_id: str) -> dict:
        if image_id not in cache:
            cache[image_id] = pipeline.run(_image_path(data_dir, image_id), image_id=image_id)
            if progress:
                print(f"  scene {image_id}: {len(cache[image_id]['objects'])} objects", file=sys.stderr)
        return cache[image_id]

    rows = load_questions_dev(data_dir)
    engine = QAEngine(config, vocab)
    benchmark = resolve_benchmark_questions(rows, get_scene, engine)
    if use_llm:
        llm_qa = LLMQuestionAnswerer(config, vocab, engine, generate=llm_generate)
        benchmark, _ = resolve_benchmark_questions_llm(rows, benchmark.__getitem__, llm_qa)
    return build_submission(load_sample_submission(data_dir), get_scene, benchmark)


# ---------------------------------------------------------------------------- commands
def cmd_predict(args, config) -> int:
    from scene_understanding.pipeline import ScenePipeline

    pipeline = ScenePipeline(config, _resolve_vocab(args))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for image in args.images:
        scene = pipeline.run(image)
        path = out_dir / f"{Path(image).stem}.json"
        path.write_text(json.dumps(scene, ensure_ascii=False, indent=2 if args.pretty else None), encoding="utf-8")
        print(f"{image} -> {path} ({len(scene['objects'])} objects, {len(scene['relations'])} relations)")
    return 0


def cmd_ask(args, config) -> int:
    from scene_understanding.qa import LLMQuestionAnswerer

    scene = json.loads(Path(args.scene).read_text(encoding="utf-8"))
    llm_qa = LLMQuestionAnswerer(config, _resolve_vocab(args))
    ans, query, _, _ = llm_qa.answer(args.question, scene)
    print(json.dumps({"question": args.question, "interpreted_query": query.model_dump(mode="json") if query else None,
                      **ans.model_dump(mode="json")}, ensure_ascii=False, indent=2))
    return 0


def cmd_submit(args, config) -> int:
    from scene_understanding.submission import validate_submission_rows, write_submission

    data_dir = _resolve_data_dir(args.data_dir)
    rows = make_submission(config, data_dir, use_llm=not args.no_llm)
    invalid = validate_submission_rows(rows, load_scene_schema(data_dir))
    path = write_submission(rows, args.out)
    print(f"{path}: {len(rows)} rows, {len(rows) - len(invalid)} valid")
    for image_id, errs in invalid.items():
        print(f"  [INVALID] {image_id}: {errs[:3]}")
    return 1 if invalid else 0


def cmd_evaluate(args, config) -> int:
    from scene_understanding.detection import EnsembleDetector
    from scene_understanding.evaluation import (
        evaluate_detection,
        evaluate_segmentation,
        load_dev_annotations,
        make_splits,
    )
    from scene_understanding.segmentation import Sam2Segmenter

    data_dir = _resolve_data_dir(args.data_dir)
    annotations = load_dev_annotations(data_dir)
    split = make_splits([im["id"] for im in annotations["images"]], seed=config["seed"])[args.split]
    detector = EnsembleDetector(config, load_vocab(data_dir))
    segmenter = Sam2Segmenter(config)
    report = {"split": args.split, "n_images": len(split),
              "detection": evaluate_detection(detector, data_dir, annotations, split),
              "segmentation": evaluate_segmentation(detector, segmenter, data_dir, annotations, split)}
    if args.oracle:
        report["segmentation_oracle_gt_boxes"] = evaluate_segmentation(
            detector, segmenter, data_dir, annotations, split, use_gt_boxes=True)
    print(json.dumps(report, indent=2))
    return 0


def cmd_validate(args, config) -> int:
    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    n_bad = 0
    for path in args.scenes:
        errs = validate_scene(json.loads(Path(path).read_text(encoding="utf-8")), schema)
        n_bad += bool(errs)
        print(f"{path}: {'OK' if not errs else errs[:3]}")
    return 1 if n_bad else 0


# ---------------------------------------------------------------------------- entry point
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scene-understanding",
                                description="Zero-shot scene understanding: image -> SceneJSON -> grounded QA.")
    p.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("predict", help="image(s) -> SceneJSON file(s)")
    pr.add_argument("images", nargs="+")
    pr.add_argument("--out", default="outputs/scenes")
    pr.add_argument("--pretty", action="store_true")
    pr.add_argument("--categories", help="categories.csv (category_id,category_name)")
    pr.add_argument("--data-dir", help="competition folder (alternative to --categories)")

    a = sub.add_parser("ask", help="answer a question in Spanish over a SceneJSON (LLM mode)")
    a.add_argument("scene")
    a.add_argument("question")
    a.add_argument("--categories")
    a.add_argument("--data-dir")

    s = sub.add_parser("submit", help="reproduce the full Kaggle submission.csv")
    s.add_argument("--data-dir")
    s.add_argument("--out", default="outputs/submission.csv")
    s.add_argument("--no-llm", action="store_true", help="skip questions_llm")

    e = sub.add_parser("evaluate", help="box / mask F1 on the tuning or hold-out split (needs annotations)")
    e.add_argument("--data-dir")
    e.add_argument("--split", choices=["tuning", "holdout"], default="holdout")
    e.add_argument("--oracle", action="store_true", help="also run SAM2 with GT boxes")

    v = sub.add_parser("validate", help="validate SceneJSON files against the schema")
    v.add_argument("scenes", nargs="+")
    v.add_argument("--schema", required=True)
    return p


COMMANDS = {"predict": cmd_predict, "ask": cmd_ask, "submit": cmd_submit, "evaluate": cmd_evaluate,
            "validate": cmd_validate}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    set_seed(config["seed"])
    return COMMANDS[args.command](args, config)


if __name__ == "__main__":
    sys.exit(main())

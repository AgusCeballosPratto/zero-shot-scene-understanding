"""Answer the benchmark questions (``questions_dev.jsonl``) over pipeline scenes, in both modes.

``get_scene(image_id) -> SceneJSON`` supplies the scene of each image (e.g. a cache or
``ScenePipeline.run``). Only ``question_id`` / ``type`` / ``question`` (+ ``class_en`` in the
deterministic mode) are read from each row.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from scene_understanding.qa.deterministic import query_from_structured
from scene_understanding.qa.engine import QAEngine
from scene_understanding.qa.llm import LLMQuestionAnswerer


def _rows_by_image(question_rows: list[dict]) -> dict[str, list[dict]]:
    rows_by_image = defaultdict(list)
    for r in question_rows:
        rows_by_image[Path(r["image_file"]).stem].append(r)
    return rows_by_image


def resolve_benchmark_questions(question_rows: list[dict], get_scene, engine: QAEngine) -> dict:
    """[PIPELINE] Deterministic mode. Returns ``{image_id: scene_with_questions}``."""
    scenes = {}
    for image_id, rows in _rows_by_image(question_rows).items():
        scene = dict(get_scene(image_id))
        questions = []
        for row in rows:
            query = query_from_structured(row)
            ans = engine.execute(query, scene)
            questions.append({
                "question_id": row["question_id"], "type": row["type"], "question": row["question"],
                "answer": ans.answer, "normalized_answer": ans.normalized_answer,
                "evidence": ans.evidence, "confidence": ans.confidence,
            })
        scene["questions"] = questions
        scenes[image_id] = scene
    return scenes


def resolve_benchmark_questions_llm(question_rows: list[dict], get_scene, llm_qa: LLMQuestionAnswerer):
    """[PIPELINE] LLM mode: question TEXT -> validated JSON -> deterministic engine -> phrasing.
    Returns ``(scenes_with_questions_llm, diagnostics)``."""
    scenes = {}
    diagnostics = []
    for image_id, rows in _rows_by_image(question_rows).items():
        scene = dict(get_scene(image_id))
        questions_llm = []
        for row in rows:
            ans, query, interp, hallucinated = llm_qa.answer(row["question"], scene)  # TEXT ONLY
            interpreted_query = query.model_dump() if query is not None else {}
            questions_llm.append({
                "question_id": row["question_id"], "type": row["type"], "question": row["question"],
                "answer": ans.answer, "normalized_answer": ans.normalized_answer,
                "evidence": ans.evidence, "confidence": ans.confidence,
                "interpreted_query": interpreted_query,
            })
            diagnostics.append({"question_id": row["question_id"], "row": row,
                                "query": query,
                                "answer": ans, "hallucinated": hallucinated,
                                "llm_json": interp["llm_json"],
                                "campos_corregidos": interp["campos_corregidos"],
                                "intentos": interp["intentos"]})
        scene["questions_llm"] = questions_llm
        scenes[image_id] = scene
    return scenes, diagnostics

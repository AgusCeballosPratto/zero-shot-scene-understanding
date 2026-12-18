"""Deterministic mode: structured benchmark row -> ``Query``.

``questions_dev.jsonl`` has no structured field for the predicate of ``relation`` questions (only
the two categories in ``class_en``), so the predicate is inferred from keywords in the question
text. This is exclusive to the deterministic mode: the LLM never sees ``class_en`` or any other
already-resolved structured field.
"""

from __future__ import annotations

from scene_understanding.qa.schema import Query, QueryOperation

_PREDICATE_KEYWORDS = [
    ("por encima", "above"), ("encima", "above"),
    ("por debajo", "below"), ("debajo", "below"),
    ("a la derecha", "right_of"), ("derecha", "right_of"),
    ("a la izquierda", "left_of"), ("izquierda", "left_of"),
    ("superpon", "overlaps"),
]


def _infer_relation_predicate(question_text: str) -> str:
    """Keyword search in the question text to decide the predicate of a ``relation`` question.
    Returns ``None`` if nothing matches (the query then has no predicate and ``execute`` answers
    ``unsupported``: it never guesses the relation)."""
    text = question_text.lower()
    for keyword, predicate in _PREDICATE_KEYWORDS:
        if keyword in text:
            return predicate
    return None


def query_from_structured(question_row: dict) -> Query:
    """[PIPELINE] Row of questions_dev.jsonl (``type``, ``class_en``, ``question``) -> Query. For
    ``relation`` the question text is used ONLY for the predicate; everything else comes from the
    structured fields."""
    t = question_row["type"]
    categories = list(question_row.get("class_en", []))
    if t == "count":
        return Query(operation=QueryOperation.count, categories=categories)
    if t == "existence":
        return Query(operation=QueryOperation.exists, categories=categories)
    if t == "position":
        return Query(operation=QueryOperation.position, categories=categories)
    if t == "size":
        return Query(operation=QueryOperation.size, categories=categories)
    if t == "relation":
        predicate = _infer_relation_predicate(question_row["question"])
        return Query(operation=QueryOperation.relation, categories=categories, predicate=predicate)
    if t == "description":
        return Query(operation=QueryOperation.describe, categories=[])
    raise ValueError(f"unknown question type: {t}")

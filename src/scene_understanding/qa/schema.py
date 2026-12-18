"""``Query`` / ``Answer``: the intermediate format shared by the deterministic engine and the LLM.

A ``Query`` is the bridge between a question and its execution. The deterministic mode builds it
from the structured fields of the benchmark; the LLM mode builds it from the question TEXT ONLY.
Both are then executed by the same rule engine over the SceneJSON, so the LLM never computes an
answer. ``categories`` are names as text; they are normalised to ``category_id`` only inside
``execute``, so a misspelled name never breaks the Query, it just yields ``unsupported``.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class QueryOperation(str, Enum):
    count = "count"
    exists = "exists"
    position = "position"
    size = "size"
    relation = "relation"
    attribute = "attribute"
    compare = "compare"
    describe = "describe"


RELATION_PREDICATES = ("left_of", "right_of", "above", "below", "overlaps")


class Query(BaseModel):
    """[PIPELINE] Common intermediate format of the deterministic engine and the LLM."""
    operation: QueryOperation
    categories: list[str] = Field(default_factory=list)
    predicate: Optional[str] = None
    attribute_name: Optional[str] = None
    compare_metric: Optional[str] = None


class Answer(BaseModel):
    """[PIPELINE] Output of ``execute``: maps directly to the ``answer`` / ``normalized_answer`` /
    ``evidence`` / ``confidence`` fields of a ``questions`` item in the SceneJSON."""
    answer: str
    normalized_answer: int | str
    evidence: list[str] = Field(default_factory=list)
    confidence: float

"""Question answering over SceneJSON: deterministic rule engine + LLM interpretation layer."""

from scene_understanding.qa.benchmark import resolve_benchmark_questions, resolve_benchmark_questions_llm
from scene_understanding.qa.categories import CategoryNormalizer
from scene_understanding.qa.deterministic import query_from_structured
from scene_understanding.qa.engine import QAEngine
from scene_understanding.qa.llm import HFChatLLM, LLMQuestionAnswerer
from scene_understanding.qa.schema import Answer, Query, QueryOperation

__all__ = [
    "Answer",
    "CategoryNormalizer",
    "HFChatLLM",
    "LLMQuestionAnswerer",
    "QAEngine",
    "Query",
    "QueryOperation",
    "query_from_structured",
    "resolve_benchmark_questions",
    "resolve_benchmark_questions_llm",
]

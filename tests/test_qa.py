import copy
import gzip
import inspect
import json
import re
from collections import Counter, defaultdict
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from notebook_reference import load_reference
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process

from scene_understanding.config import load_config
from scene_understanding.qa import (
    Answer,
    LLMQuestionAnswerer,
    QAEngine,
    Query,
    QueryOperation,
    query_from_structured,
    resolve_benchmark_questions,
    resolve_benchmark_questions_llm,
)
from scene_understanding.qa import categories as cat_mod
from scene_understanding.qa import deterministic as det_mod
from scene_understanding.qa import llm as llm_mod
from scene_understanding.submission import _scene_bbox_to_xyxy, build_submission, validate_submission_rows

FIX = Path(__file__).parent / "fixtures"
CONFIG = load_config(overrides={"device": "cpu"})
# The real 120-category vocabulary (rebuilt from the notebook's VOCAB_ES, which lists the
# categories in category_id order; cross-checked against the graded scene descriptions).
VOCAB = {int(k): v for k, v in json.loads((FIX / "vocab.json").read_text(encoding="utf-8")).items()}
ENGINE = QAEngine(CONFIG, VOCAB)


def _to_xywh(scene):
    scene = copy.deepcopy(scene)
    for o in scene["objects"]:
        x1, y1, x2, y2 = o["bbox"]
        o["bbox"] = [x1, y1, x2 - x1, y2 - y1]
    return scene


with gzip.open(FIX / "graded_benchmark_scenes.json.gz", "rt", encoding="utf-8") as _f:
    GRADED_XYXY = json.load(_f)  # the 20 benchmark rows of the graded submission (masks stripped)
GRADED = {k: _to_xywh(v) for k, v in GRADED_XYXY.items()}


def _base_scene(scene):
    return {k: v for k, v in scene.items() if k not in ("questions", "questions_llm")}


# ---------------------------------------------------------------- notebook reference
class _FakeTorch:
    @staticmethod
    def no_grad():
        return lambda fn: fn


def _ref(**extra):
    ns = {"np": np, "json": json, "re": re, "Counter": Counter, "defaultdict": defaultdict, "Enum": Enum,
          "Optional": Optional, "BaseModel": BaseModel, "Field": Field, "fuzz": fuzz, "process": process,
          "Path": Path, "CONFIG": CONFIG, "VOCAB": VOCAB, "torch": _FakeTorch}
    ns.update(extra)
    return load_reference(
        "QueryOperation", "RELATION_PREDICATES", "Query", "Answer", "_VOCAB_NAME_TO_ID_LOWER",
        "_CATEGORY_ALIASES", "normalize_category", "_PREDICATE_KEYWORDS", "_infer_relation_predicate",
        "query_from_structured", "describe_scene", "xywh_to_xyxy", "box_iou", "_objects_for_category",
        "_relation_holds", "_unsupported", "execute", "_VOCAB_NAMES_SORTED", "_LLM_FEWSHOT", "_OP_FIX",
        "_build_interpret_prompt", "_extract_json", "_text_hints", "_validate_llm_query",
        "interpret_question_detailed", "interpret_question", "_VERBALIZABLE_OPS", "_answer_mentions_value",
        "verbalize", "_DESCRIBE_FEWSHOT_SUMMARY", "_DESCRIBE_FEWSHOT_TEXT", "_scene_text_summary",
        "VOCAB_ES", "_spanish_names_for", "_text_hallucinates_category", "describe_scene_llm",
        namespace=ns)


def _rebuild(ns):
    """Pydantic models executed outside a module must be told where their annotations live."""
    for model in ("Query", "Answer"):
        ns[model].model_rebuild(_types_namespace=ns)
    return ns


_ref_raw = _ref


def _ref(**extra):  # noqa: F811
    return _rebuild(_ref_raw(**extra))


REF = _ref()


def _to_ref_query(q: Query):
    return REF["Query"](**q.model_dump(mode="json"))


def _dump(ans):
    return None if ans is None else ans.model_dump(mode="json")


# ---------------------------------------------------------------- tables
def test_static_tables_match_notebook():
    assert cat_mod._CATEGORY_ALIASES == REF["_CATEGORY_ALIASES"]
    assert det_mod._PREDICATE_KEYWORDS == REF["_PREDICATE_KEYWORDS"]
    assert llm_mod._LLM_FEWSHOT == REF["_LLM_FEWSHOT"]
    assert llm_mod._OP_FIX == REF["_OP_FIX"]
    assert llm_mod.VOCAB_ES == REF["VOCAB_ES"]
    assert (llm_mod._DESCRIBE_FEWSHOT_SUMMARY, llm_mod._DESCRIBE_FEWSHOT_TEXT) == \
        (REF["_DESCRIBE_FEWSHOT_SUMMARY"], REF["_DESCRIBE_FEWSHOT_TEXT"])
    assert {o.value for o in llm_mod._VERBALIZABLE_OPS} == {o.value for o in REF["_VERBALIZABLE_OPS"]}


# ---------------------------------------------------------------- against the graded submission
@pytest.mark.parametrize("image_id", sorted(GRADED))
def test_deterministic_answers_reproduce_graded_submission(image_id):
    """Every graded deterministic answer (text, value, evidence, confidence) is reproduced. The
    question's categories are taken from the graded LLM interpretation of the same question."""
    scene = GRADED[image_id]
    llm_by_qid = {q["question_id"]: q for q in scene["questions_llm"]}
    for q in scene["questions"]:
        iq = llm_by_qid[q["question_id"]]["interpreted_query"]
        ans = ENGINE.execute(Query(**iq), _base_scene(scene))
        assert (ans.answer, ans.normalized_answer, ans.evidence, ans.confidence) == \
            (q["answer"], q["normalized_answer"], q["evidence"], q["confidence"])


@pytest.mark.parametrize("image_id", sorted(GRADED))
def test_llm_mode_values_reproduce_graded_submission(image_id):
    """In LLM mode the value / evidence / confidence come from the engine: replaying the graded
    interpreted query must give exactly the graded values (only the phrasing came from the LLM)."""
    scene = GRADED[image_id]
    for q in scene["questions_llm"]:
        if q["type"] == "description":
            # Either the LLM text was accepted (no hallucination) or the template was used.
            assert (q["answer"] == ENGINE.describe_scene(_base_scene(scene))
                    or not LLMQuestionAnswerer(CONFIG, VOCAB, ENGINE, generate=lambda *a, **k: "")
                    ._text_hallucinates_category(q["answer"], scene))
            continue
        ans = ENGINE.execute(Query(**q["interpreted_query"]), _base_scene(scene))
        assert (ans.normalized_answer, ans.evidence, ans.confidence) == \
            (q["normalized_answer"], q["evidence"], q["confidence"])


@pytest.mark.parametrize("image_id", sorted(GRADED))
def test_submission_bbox_conversion_reproduces_graded_boxes(image_id):
    converted = _scene_bbox_to_xyxy(_base_scene(GRADED[image_id]))
    for ours, graded in zip(converted["objects"], GRADED_XYXY[image_id]["objects"]):
        assert ours["bbox"] == pytest.approx(graded["bbox"], abs=1e-9)


# ---------------------------------------------------------------- category normalisation
def _name_variants():
    rng = np.random.default_rng(0)
    names = list(VOCAB.values())
    out = names + [n.upper() for n in names] + [n + "s" for n in names] + [n + "es" for n in names]
    out += [n.replace(" ", "_") for n in names] + list(REF["_CATEGORY_ALIASES"]) + list(llm_mod.VOCAB_ES)
    for n in names:  # one-character typos exercise the fuzzy matcher on both sides of the threshold
        i = int(rng.integers(0, len(n)))
        out.append(n[:i] + n[i + 1:])
        out.append(n[:i] + "x" + n[i:])
    out += ["", "zzz_no_existe_zzz", "perro", "jarrón", "gafas de sol", "tv", "PANTALONES", "foo bar"]
    return out


def test_normalize_category_matches_notebook():
    for name in _name_variants():
        assert ENGINE.normalize_category(name) == REF["normalize_category"](name), name


# ---------------------------------------------------------------- deterministic engine
PREDICATES = ["left_of", "right_of", "above", "below", "overlaps", None, "inside"]


def _random_scene(rng, n_objects=12, cats=(1, 3, 12, 17, 26, 57)):
    objs = []
    for i in range(n_objects):
        w, h = rng.uniform(5, 60, 2)
        x, y = rng.uniform(0, 200 - w), rng.uniform(0, 150 - h)
        objs.append({"id": f"obj_{i}", "category_id": int(rng.choice(cats)),
                     "confidence": round(float(rng.uniform(0.1, 1.0)), 4), "bbox": [x, y, w, h],
                     "position": str(rng.choice(["top_left", "center", "bottom_right"])),
                     "size": str(rng.choice(["small", "medium", "large"])),
                     "area_ratio": float(w * h / 30000), "dominant_color": str(rng.choice(["red", "blue"]))})
    rels = []
    for _ in range(rng.integers(0, 10) if len(objs) >= 2 else 0):
        a, b = rng.choice(len(objs), 2, replace=False)
        rels.append({"subject": f"obj_{a}", "predicate": str(rng.choice(PREDICATES[:5])), "object": f"obj_{b}"})
    return {"image": {"id": "x", "width": 200, "height": 150}, "objects": objs, "relations": rels}


def _pick(rng, seq):
    """rng.choice converts Enum members / None to numpy scalars; pick by index instead."""
    return seq[int(rng.integers(0, len(seq)))]


def _random_query(rng):
    names = [VOCAB[c] for c in (1, 3, 12, 17, 26, 57, 90)] + ["pantalones", "libros", "zzz"]
    op = _pick(rng, list(QueryOperation))
    cats = [_pick(rng, names) for _ in range(int(rng.integers(0, 3)))]
    return Query(operation=op, categories=cats, predicate=_pick(rng, PREDICATES),
                 attribute_name=_pick(rng, [None, "color", "material"]),
                 compare_metric=_pick(rng, [None, "size", "area_ratio", "height"]))


@pytest.mark.parametrize("seed", range(80))
def test_execute_matches_notebook(seed):
    rng = np.random.default_rng(seed)
    scene = _random_scene(rng, int(rng.integers(0, 20)))
    for _ in range(25):
        q = _random_query(rng)
        assert _dump(ENGINE.execute(q, scene)) == _dump(REF["execute"](_to_ref_query(q), scene)), q


@pytest.mark.parametrize("seed", range(20))
def test_count_tail_filter_on_dense_confidences(seed):
    """Dense confidence grid around the count thresholds (0.215 / 0.28 / 0.30 x top / 0.60)."""
    rng = np.random.default_rng(seed)
    top = [0.55, 0.59, 0.60, 0.61, 0.95][seed % 5]
    confs = [top] + [round(float(c), 3) for c in np.arange(0.20, 0.32, 0.005)]
    scene = {"image": {"id": "x", "width": 10, "height": 10}, "relations": [],
             "objects": [{"id": f"o{i}", "category_id": 26, "confidence": c, "bbox": [0, 0, 1, 1]}
                         for i, c in enumerate(rng.permutation(confs))]}
    q = Query(operation=QueryOperation.count, categories=["book"])
    assert _dump(ENGINE.execute(q, scene)) == _dump(REF["execute"](_to_ref_query(q), scene))


def test_notebook_synthetic_qa_suite():
    """The notebook's own engine tests (cell 'Pruebas sinteticas del motor de QA')."""
    a, b, empty = VOCAB[1], VOCAB[2], VOCAB[3]
    scene = {
        "image": {"id": "synthetic_qa", "width": 100, "height": 100},
        "objects": [
            {"id": "o0", "category_id": 1, "confidence": 0.9, "bbox": [12, 12, 10, 10], "position": "top_left",
             "size": "small", "area_ratio": 0.05, "dominant_color_name": "red"},
            {"id": "o1", "category_id": 1, "confidence": 0.95, "bbox": [10, 10, 10, 10], "position": "top_right",
             "size": "small", "area_ratio": 0.03, "dominant_color_name": "blue"},
            {"id": "o2", "category_id": 1, "confidence": 0.1, "bbox": [60, 60, 10, 10], "position": "bottom_right",
             "size": "small", "area_ratio": 0.02, "dominant_color_name": "green"},
            {"id": "o3", "category_id": 2, "confidence": 0.8, "bbox": [60, 60, 10, 10], "position": "top_right",
             "size": "medium", "area_ratio": 0.20, "dominant_color_name": "black"},
        ],
        "relations": [{"subject": "o1", "predicate": "left_of", "object": "o3"},
                      {"subject": "o3", "predicate": "right_of", "object": "o1"}],
    }
    ex = ENGINE.execute
    assert ENGINE.normalize_category(a.upper()) == 1 and ENGINE.normalize_category("zzz_no_existe") is None
    ans = ex(Query(operation="count", categories=[a]), scene)
    assert ans.normalized_answer == 2 and set(ans.evidence) == {"o0", "o1"}
    assert ex(Query(operation="exists", categories=[a]), scene).normalized_answer == "yes"
    assert ex(Query(operation="exists", categories=["zzz_no_existe_zzz"]), scene).normalized_answer == "unsupported"
    ans = ex(Query(operation="exists", categories=[empty]), scene)
    assert ans.normalized_answer == "no" and ans.confidence == CONFIG["qa"]["absence_confidence"]
    ans = ex(Query(operation="position", categories=[a]), scene)
    assert ans.evidence == ["o1"] and ans.normalized_answer == "top_right"
    assert ex(Query(operation="size", categories=[empty]), scene).normalized_answer == "unsupported"
    assert ex(Query(operation="attribute", categories=[b], attribute_name="color"), scene).normalized_answer == "black"
    ans = ex(Query(operation="relation", categories=[a, b], predicate="left_of"), scene)
    assert ans.normalized_answer == "yes" and set(ans.evidence) == {"o1", "o3"}
    assert ex(Query(operation="relation", categories=[a, b], predicate="above"), scene).normalized_answer == "yes"
    assert ex(Query(operation="relation", categories=[a, b]), scene).normalized_answer == "unsupported"
    assert ex(Query(operation="compare", categories=[b, a], compare_metric="size"), scene).normalized_answer == "yes"
    ans = ex(Query(operation="describe"), scene)
    assert ans.normalized_answer == ENGINE.describe_scene(scene)
    q = Query(operation="count", categories=[a])
    assert ex(q, scene).model_dump() == ex(q, scene).model_dump()  # deterministic


QUESTION_TEMPLATES = [
    '¿Cuántas instancias de la categoría "{a}" aparecen en la imagen?',
    '¿Hay al menos una instancia de la categoría "{a}" en la imagen?',
    '¿En qué zona de la imagen está la instancia de "{a}"?',
    '¿Qué tamaño relativo tiene la instancia de "{a}"?',
    '¿La instancia de "{a}" está a la izquierda de la instancia de "{b}"?',
    '¿La instancia de "{a}" está por debajo de la instancia de "{b}"?',
    '¿La instancia de "{a}" se superpone con la instancia de "{b}"?',
    "Describí brevemente la escena usando sólo información sustentada por el SceneJSON.",
    "¿Qué hay en la foto?",
]
ES_NAMES = ["libro", "persona", "silla", "taza", "botella", "collar", "gafas", "pantalones", "zzz"]


@pytest.mark.parametrize("seed", range(30))
def test_query_from_structured_matches_notebook(seed):
    rng = np.random.default_rng(seed)
    for t in ["count", "existence", "position", "size", "relation", "description"]:
        q_text = _pick(rng, QUESTION_TEMPLATES).format(a=_pick(rng, ES_NAMES), b=_pick(rng, ES_NAMES))
        row = {"type": t, "class_en": [VOCAB[_pick(rng, list(VOCAB))] for _ in range(2)], "question": q_text}
        assert query_from_structured(row).model_dump(mode="json") == \
            REF["query_from_structured"](row).model_dump(mode="json")
    with pytest.raises(ValueError):
        query_from_structured({"type": "trivia", "question": ""})


# ---------------------------------------------------------------- LLM layer (fake model)
def _random_llm_json(rng):
    ops = ["count", "exists", "existence", "position", "location", "size", "relation", "describe",
           "summary", "attribute", "compare", "bogus", None]
    cat_pool = ["book", "books", "person", "chair", "pantalones", "eyeglasses", "zzz", "cup", 7]
    obj = {"operation": _pick(rng, ops),
           "categories": [_pick(rng, cat_pool) for _ in range(int(rng.integers(0, 3)))],
           "predicate": _pick(rng, ["left_of", "above", "inside", None])}
    if rng.random() < 0.1:
        obj["categories"] = "book"  # not a list
    return obj


def _fake_generate_factory(rng):
    outputs = []

    def gen(prompt, max_new_tokens=None):
        r = rng.random()
        if "Pregunta:" in prompt:
            if r < 0.15:
                out = "esto no es json"
            elif r < 0.25:
                out = json.dumps({"query": _random_llm_json(rng)})
            else:
                out = "Respuesta: " + json.dumps(_random_llm_json(rng)) + " fin"
        elif "Plantilla de referencia" in prompt:
            out = _pick(rng, ["Hay 2 instancias.", "Sí, está.", "No.", "Hay 3.", "", "Definitivamente no."])
        else:
            out = _pick(rng, ["La escena muestra un libro.", "Hay una persona y un elefante.", "",
                              "Se ve una taza sobre la mesa."])
        outputs.append(out)
        return out

    gen.outputs = outputs
    return gen


def _run_both_llm(seed, fn_name, *args):
    """Run the same method with the same fake LLM outputs in ours and in the notebook."""
    ours_gen = _fake_generate_factory(np.random.default_rng(seed))
    ours = getattr(LLMQuestionAnswerer(CONFIG, VOCAB, ENGINE, generate=ours_gen), fn_name)(*args)
    ref_gen = _fake_generate_factory(np.random.default_rng(seed))
    REF["_llm_generate"] = ref_gen
    ref_args = [_to_ref_query(a) if isinstance(a, Query) else a for a in args]
    if fn_name == "verbalize":
        ref_args[0] = REF["QueryOperation"](args[0].value)
        ref_args[1] = REF["Answer"](**args[1].model_dump())
    ref = REF[fn_name](*ref_args)
    assert ours_gen.outputs == ref_gen.outputs
    return ours, ref


@pytest.mark.parametrize("seed", range(120))
def test_interpret_question_matches_notebook(seed):
    rng = np.random.default_rng(seed + 1000)
    q_text = _pick(rng, QUESTION_TEMPLATES).format(a=_pick(rng, ES_NAMES), b=_pick(rng, ES_NAMES))
    (q1, d1), (q2, d2) = _run_both_llm(seed, "interpret_question_detailed", q_text)
    assert _dump(q1) == _dump(q2) and d1 == d2


def test_prompt_builders_and_helpers_match_notebook():
    llm = LLMQuestionAnswerer(CONFIG, VOCAB, ENGINE, generate=lambda *a, **k: "")
    for tpl in QUESTION_TEMPLATES:
        for a in ES_NAMES:
            q = tpl.format(a=a, b="taza")
            assert llm._build_interpret_prompt(q) == REF["_build_interpret_prompt"](q)
            assert llm._text_hints(q) == REF["_text_hints"](q)
    for s in ['{"a": 1}', 'x {"query": {"operation": "count"}} y', "no json", '{"a": [1, 2', '[1, 2]', '{}{"b": 2}']:
        assert llm_mod._extract_json(s) == REF["_extract_json"](s)
    for text in ["Hay 2 instancias", "sí", "No hay", "si", "nada", "Es top_left"]:
        for val in [2, 3, "yes", "no", "top_left"]:
            assert llm_mod._answer_mentions_value(text, val) == REF["_answer_mentions_value"](text, val)


@pytest.mark.parametrize("seed", range(60))
def test_verbalize_matches_notebook(seed):
    rng = np.random.default_rng(seed)
    op = _pick(rng, list(QueryOperation))
    val = _pick(rng, [2, 3, "yes", "no", "unsupported", "top_left"])
    ans = Answer(answer="Plantilla.", normalized_answer=val, evidence=[], confidence=0.5)
    ours, ref = _run_both_llm(seed, "verbalize", op, ans)
    assert ours == ref


@pytest.mark.parametrize("seed", range(40))
def test_describe_scene_llm_matches_notebook(seed):
    rng = np.random.default_rng(seed)
    scene = _random_scene(rng, int(rng.integers(0, 15)), cats=(26, 17, 57, 3, 12, 90))
    ours, ref = _run_both_llm(seed, "describe_scene_llm", scene)
    assert ours == ref


def test_notebook_fake_llm_suite():
    """The notebook's LLM tests with its fake `_llm_generate` (cell 'Pruebas del pipeline LLM')."""
    name_a, name_c = VOCAB[1], VOCAB[3]
    flaky = {"n": 0}
    describe = {"text": ""}

    def fake(prompt, max_new_tokens=None):
        if "Pregunta:" in prompt:
            if '"pregunta ok"' in prompt:
                return json.dumps({"operation": "count", "categories": [name_a]})
            if '"pregunta flaky"' in prompt:
                if flaky["n"] == 0:
                    flaky["n"] += 1
                    return "esto no es json"
                return json.dumps({"operation": "exists", "categories": [name_a]})
            return "esto no es json"
        if "Plantilla de referencia: Hay 2 instancia(s)." in prompt:
            return "Hay 2 instancias en total."
        if "Plantilla de referencia: No hay ninguna instancia." in prompt:
            return "Definitivamente no hay ninguna."
        if "Plantilla de referencia: No." in prompt:
            return "Si, esta presente."
        if "Redacta una descripcion breve" in prompt:
            return describe["text"]
        return ""

    llm = LLMQuestionAnswerer(CONFIG, VOCAB, ENGINE, generate=fake)
    q = llm.interpret_question("pregunta ok")
    assert q.operation == QueryOperation.count and q.categories == [name_a]
    assert llm.interpret_question("pregunta invalida") is None
    assert llm.interpret_question("pregunta flaky").operation == QueryOperation.exists
    count = Answer(answer="Hay 2 instancia(s).", normalized_answer=2, evidence=["o0", "o1"], confidence=0.9)
    assert llm.verbalize(QueryOperation.count, count) == "Hay 2 instancias en total."
    no = Answer(answer="No hay ninguna instancia.", normalized_answer="no", evidence=[], confidence=0.3)
    assert llm.verbalize(QueryOperation.exists, no) == "Definitivamente no hay ninguna."
    contradicts = Answer(answer="No.", normalized_answer="no", evidence=["o0", "o1"], confidence=0.5)
    assert llm.verbalize(QueryOperation.relation, contradicts) == "No."
    pos = Answer(answer="Esta en la zona top_left.", normalized_answer="top_left", evidence=["o0"], confidence=0.9)
    assert llm.verbalize(QueryOperation.position, pos) == pos.answer
    scene = {"image": {"id": "d", "width": 50, "height": 50}, "relations": [],
             "objects": [{"id": "o0", "category_id": 1, "confidence": 0.9, "bbox": [1, 1, 5, 5]}]}
    describe["text"] = f"La escena muestra una instancia de {name_a}."
    assert llm.describe_scene_llm(scene) == (describe["text"], False)
    describe["text"] = f"La escena tambien tiene un(a) {llm_mod._spanish_names_for(name_c)[0]}."
    assert llm.describe_scene_llm(scene) == (ENGINE.describe_scene(scene), True)


# ---------------------------------------------------------------- rule #3: what the LLM may see
FORBIDDEN_LLM_INPUT_TOKENS = ["class_en", "class_es", "answer_format", "allowed_answers", "image_rgb",
                              "load_image_rgb", "Image.open", ".jpg", ".png", "image_file"]


def test_llm_receives_only_the_question_text():
    llm = LLMQuestionAnswerer(CONFIG, VOCAB, ENGINE, generate=lambda *a, **k: "")
    for fn in (llm.interpret_question, llm.interpret_question_detailed):
        assert list(inspect.signature(fn).parameters) == ["question_text"]
    for fn in (LLMQuestionAnswerer.interpret_question_detailed, LLMQuestionAnswerer._build_interpret_prompt,
               LLMQuestionAnswerer._validate_llm_query, LLMQuestionAnswerer._text_hints):
        src = inspect.getsource(fn)
        src = re.sub(r'"""[\s\S]*?"""', "", src)  # docstrings may explain the rule
        assert not [t for t in FORBIDDEN_LLM_INPUT_TOKENS if t in src], fn.__name__


def test_prompt_sent_to_the_model_is_exactly_the_text_only_prompt():
    captured = []
    llm = LLMQuestionAnswerer(CONFIG, VOCAB, ENGINE, generate=lambda p, *a, **k: captured.append(p) or "{}")
    question = '¿Cuántas instancias de la categoría "libro" aparecen en la imagen?'
    llm.interpret_question(question)
    assert captured[0] == llm._build_interpret_prompt(question)


# ---------------------------------------------------------------- benchmark + submission wiring
def _benchmark_rows():
    rows = []
    for iid, scene in sorted(GRADED.items()):
        llm_by_qid = {q["question_id"]: q for q in scene["questions_llm"]}
        for q in scene["questions"]:
            iq = llm_by_qid[q["question_id"]]["interpreted_query"]
            rows.append({"question_id": q["question_id"], "image_file": f"images/{iid}.jpg", "type": q["type"],
                         "question": q["question"], "class_en": iq.get("categories", [])})
    return rows


def test_resolve_benchmark_matches_notebook_and_graded():
    rows = _benchmark_rows()
    scenes = {iid: _base_scene(s) for iid, s in GRADED.items()}
    ours = resolve_benchmark_questions(rows, scenes.__getitem__, ENGINE)
    ref_ns = _ref(load_questions_dev=lambda: rows, DATA_DIR=Path("/data"),
                  _get_scene_for_qa=lambda image_id, path: scenes[image_id])
    ref = load_reference("resolve_benchmark_questions", namespace=ref_ns)["resolve_benchmark_questions"]()
    assert json.dumps(ours, sort_keys=True) == json.dumps(ref, sort_keys=True, default=str)
    for iid, scene in ours.items():
        assert scene["questions"] == GRADED[iid]["questions"]


def test_resolve_benchmark_llm_matches_notebook():
    rows = _benchmark_rows()
    scenes = {iid: _base_scene(s) for iid, s in GRADED.items()}
    ours_gen = _fake_generate_factory(np.random.default_rng(5))
    ours, ours_diag = resolve_benchmark_questions_llm(
        rows, scenes.__getitem__, LLMQuestionAnswerer(CONFIG, VOCAB, ENGINE, generate=ours_gen))
    ref_ns = _ref(load_questions_dev=lambda: rows, DATA_DIR=Path("/data"), DEV_BENCHMARK_SCENES=scenes,
                  _get_scene_for_qa=lambda image_id, path: scenes[image_id])
    ref_gen = _fake_generate_factory(np.random.default_rng(5))
    ref_ns["_llm_generate"] = ref_gen
    ref, ref_diag = load_reference("resolve_benchmark_questions_llm",
                                   namespace=ref_ns)["resolve_benchmark_questions_llm"]()
    assert ours_gen.outputs == ref_gen.outputs
    assert json.dumps(ours, sort_keys=True) == json.dumps(ref, sort_keys=True, default=str)
    assert [(d["question_id"], _dump(d["query"]), d["campos_corregidos"], d["intentos"]) for d in ours_diag] == \
        [(d["question_id"], _dump(d["query"]), d["campos_corregidos"], d["intentos"]) for d in ref_diag]


def test_build_submission_matches_notebook():
    scenes = {iid: _base_scene(s) for iid, s in GRADED.items()}
    bench = {iid: GRADED[iid] for iid in list(GRADED)[:5]}
    sample = [{"image_id": i, "SceneJSON": ""} for i in sorted(scenes)]
    ours = build_submission(sample, scenes.__getitem__, bench)
    ref_ns = {"json": json, "load_sample_submission": lambda: sample, "DEV_BENCHMARK_SCENES": bench,
              "DATA_DIR": Path("/data"), "_get_scene_for_qa": lambda image_id, path: scenes[image_id]}
    ref = load_reference("_scene_bbox_to_xyxy", "build_submission", namespace=ref_ns)["build_submission"]()
    assert ours == ref
    schema = {"type": "object", "required": ["image", "objects"]}
    assert validate_submission_rows(ours, schema) == {}
    broken = copy.deepcopy(ours[0])
    s = json.loads(broken["SceneJSON"])
    s["objects"][0]["bbox"] = [5, 5, 5, 9]
    broken["SceneJSON"] = json.dumps(s)
    assert list(validate_submission_rows([broken], schema)) == [broken["image_id"]]


@pytest.mark.parametrize("op", ["position", "size", "attribute", "exists", "count"])
def test_fallback_confidence_thresholds_on_dense_grid(op):
    """Single-instance scenes with confidence swept across the 0.19 fallback and 0.24 QA threshold."""
    for c in np.arange(0.15, 0.30, 0.0025):
        scene = {"image": {"id": "x", "width": 10, "height": 10}, "relations": [],
                 "objects": [{"id": "o0", "category_id": 26, "confidence": round(float(c), 4), "bbox": [0, 0, 2, 2],
                              "position": "center", "size": "small", "area_ratio": 0.04, "dominant_color": "red"},
                             {"id": "o1", "category_id": 17, "confidence": round(float(c), 4), "bbox": [5, 5, 2, 2],
                              "position": "center", "size": "small", "area_ratio": 0.05, "dominant_color": "red"}]}
        for q in [Query(operation=op, categories=["book"]),
                  Query(operation="relation", categories=["book", "person"], predicate="left_of"),
                  Query(operation="compare", categories=["person", "book"])]:
            assert _dump(ENGINE.execute(q, scene)) == _dump(REF["execute"](_to_ref_query(q), scene)), (q, c)


HINT_PHRASINGS = [
    "En la imagen, hay al menos una taza?", "hay alguna silla?", "¿hay perros?", "Cuantas tazas hay",
    "en que zona esta el libro", "En qué parte aparece la botella?", "qué tamaño tiene el collar",
    "Describe la escena", "¿Está arriba de la mesa?", "¿Se superpone con la silla?", "¿Qué es esto?",
    'Contá los "libros" y las "sillas"', 'objeto "zzz" y "gafas de sol"',
]


def test_text_hints_on_free_phrasings_match_notebook():
    llm = LLMQuestionAnswerer(CONFIG, VOCAB, ENGINE, generate=lambda *a, **k: "")
    for q in HINT_PHRASINGS:
        assert llm._text_hints(q) == REF["_text_hints"](q), q
        for parsed in [{"operation": "count", "categories": ["cup"]}, {"operation": "relation", "predicate": "x"},
                       {"operation": "describe", "categories": ["book"]}, {}]:
            assert llm._validate_llm_query(dict(parsed), q) == REF["_validate_llm_query"](dict(parsed), q)

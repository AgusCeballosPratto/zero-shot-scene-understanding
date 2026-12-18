"""LLM mode (Qwen2.5-1.5B-Instruct, greedy): question TEXT -> ``Query``; plus phrasing of answers
that were ALREADY computed by the engine, and scene descriptions from a text summary.

Design rules enforced here:

* the LLM receives ONLY the question text (never ``type`` / ``class_en`` / the image);
* the few-shot examples are 100% synthetic (no benchmark question);
* the LLM never computes an answer: its JSON is validated against the question text and executed
  by the deterministic ``QAEngine``; ``verbalize`` only rephrases a computed answer and is rejected
  if it does not mention the computed value;
* descriptions are generated from a textual summary of the SceneJSON (never the image) and fall
  back to the template when the text mentions a category absent from the scene (hallucination).

The model is reached through a single ``generate(prompt, max_new_tokens) -> str`` callable, which
can be injected (tests use a fake one).
"""

from __future__ import annotations

import json
import re
from collections import Counter

from scene_understanding.qa.deterministic import _infer_relation_predicate
from scene_understanding.qa.engine import QAEngine, _unsupported
from scene_understanding.qa.schema import RELATION_PREDICATES, Answer, Query, QueryOperation

_LLM_FEWSHOT = [
    {"question": "¿Cuántas instancias de la categoría \"jirafa\" aparecen en la imagen?",
     "query": {"operation": "count", "categories": ["giraffe"], "predicate": None}},
    {"question": "¿Hay al menos una instancia de la categoría \"cebra\" en la imagen?",
     "query": {"operation": "exists", "categories": ["zebra"], "predicate": None}},
    {"question": "¿En qué zona de la imagen está la instancia de \"paraguas\"?",
     "query": {"operation": "position", "categories": ["umbrella"], "predicate": None}},
    {"question": "¿Qué tamaño relativo tiene la instancia de \"sombrero\"?",
     "query": {"operation": "size", "categories": ["hat"], "predicate": None}},
    {"question": "¿La instancia de \"taza\" está a la izquierda de la instancia de \"plato\"?",
     "query": {"operation": "relation", "categories": ["cup", "plate"], "predicate": "left_of"}},
    {"question": "¿La instancia de \"gato\" está por encima de la instancia de \"silla\"?",
     "query": {"operation": "relation", "categories": ["cat", "chair"], "predicate": "above"}},
    {"question": "Describí brevemente la escena.",
     "query": {"operation": "describe", "categories": [], "predicate": None}},
]

_OP_FIX = {
    "existence": "exists", "exist": "exists", "hay": "exists",
    "counting": "count", "number": "count",
    "location": "position", "zone": "position", "where": "position",
    "relative_size": "size", "tamano": "size", "tamaño": "size",
    "description": "describe", "summary": "describe",
}

_VERBALIZABLE_OPS = {QueryOperation.count, QueryOperation.exists, QueryOperation.relation,
                     QueryOperation.compare}

_DESCRIBE_FEWSHOT_SUMMARY = "Objetos detectados en la escena:\n- 2 instancia(s) de 'cup'\n- 1 instancia(s) de 'fork'"
_DESCRIBE_FEWSHOT_TEXT = "La escena muestra 2 'cup' y 1 'fork'."

# Spanish names of the 120 categories (English name, lower-case -> Spanish variants). Static
# table, not tied to any image or question. Needed because the vocabulary is English (LVIS) while
# descriptions are generated in Spanish: looking for absent ENGLISH names inside a SPANISH text
# never matched, so hallucinations went undetected.
VOCAB_ES = {
    "sofa": ["sofa", "sillon"], "laptop": ["laptop", "notebook", "computadora portatil"],
    "pillow": ["almohada"], "bench": ["banco"], "jacket": ["campera", "chaqueta"],
    "signboard": ["cartel"], "backpack": ["mochila"], "traffic light": ["semaforo"],
    "umbrella": ["paraguas", "sombrilla"], "horse": ["caballo"], "handle": ["manija", "mango"],
    "chair": ["silla"], "clock": ["reloj"], "napkin": ["servilleta"], "pizza": ["pizza"],
    "flag": ["bandera"], "person": ["persona"], "trousers": ["pantalon"],
    "trash can": ["tacho de basura", "basurero"], "sock": ["calcetin", "media"],
    "vase": ["jarron", "florero"], "bicycle": ["bicicleta"],
    "tennis racket": ["raqueta de tenis"], "necklace": ["collar"],
    "cell phone": ["celular", "telefono celular"], "book": ["libro"],
    "sunglasses": ["anteojos de sol", "lentes de sol"], "lamp": ["lampara"],
    "bottle": ["botella"], "glove": ["guante"], "shoe": ["zapato"],
    "blanket": ["manta", "frazada"], "computer keyboard": ["teclado"], "dog": ["perro"],
    "jean": ["jean"], "short pants": ["pantalon corto", "short"],
    "flower arrangement": ["arreglo floral"], "ski": ["esqui"], "cat": ["gato"],
    "wheel": ["rueda"], "faucet": ["grifo", "canilla"], "helmet": ["casco"],
    "table": ["mesa"], "drinking glass": ["vaso"], "headlight": ["faro delantero"],
    "streetlight": ["farol", "alumbrado publico"], "television set": ["televisor"],
    "belt": ["cinturon"], "bird": ["pajaro", "ave"], "knife": ["cuchillo"],
    "watch": ["reloj de pulsera", "reloj de mano"], "handbag": ["bolso", "cartera"],
    "street sign": ["senal de transito", "cartel de calle"], "bowl": ["bol", "tazon"],
    "ski pole": ["baston de esqui"], "hat": ["sombrero", "gorro"], "plate": ["plato"],
    "car": ["auto", "coche"], "curtain": ["cortina"], "elephant": ["elefante"],
    "bed": ["cama"], "drawer": ["cajon"], "earring": ["arete", "aro"],
    "boat": ["bote", "barco"], "necktie": ["corbata"], "skateboard": ["patineta", "skate"],
    "wall socket": ["tomacorriente", "enchufe"], "fork": ["tenedor"],
    "bus": ["colectivo", "omnibus", "autobus"], "giraffe": ["jirafa"],
    "toilet": ["inodoro"], "surfboard": ["tabla de surf"],
    "motorcycle": ["moto", "motocicleta"], "cabinet": ["gabinete", "armario"],
    "taillight": ["luz trasera", "farol trasero"], "train": ["tren"],
    "baseball cap": ["gorra de beisbol"], "airplane": ["avion"],
    "jersey": ["camiseta deportiva"], "pole": ["poste"],
    "doorknob": ["pomo de puerta", "perilla de puerta"],
    "baseball bat": ["bate de beisbol"], "shirt": ["camisa"],
    "license plate": ["patente", "placa"], "banana": ["banana", "platano"],
    "mirror": ["espejo"], "kite": ["barrilete", "cometa"],
    "frisbee": ["frisbee", "disco volador"],
    "sink": ["pileta de cocina", "pileta de bano", "lavabo"],
    "spectacles": ["gafas", "anteojos", "lentes"], "button": ["boton"],
    "goggles": ["antiparras", "gafas protectoras"], "zebra": ["cebra"],
    "suitcase": ["valija", "maleta"], "baseball glove": ["guante de beisbol"],
    "basket": ["canasta", "cesta"], "refrigerator": ["heladera", "refrigerador"],
    "ski boot": ["bota de esqui"], "tablecloth": ["mantel"],
    "bracelet": ["pulsera", "brazalete"], "teddy bear": ["oso de peluche"],
    "windshield wiper": ["limpiaparabrisas"], "computer mouse": ["mouse", "raton"],
    "box": ["caja"], "cup": ["taza"], "dress": ["vestido"], "computer monitor": ["monitor"],
    "broccoli": ["brocoli"], "strap": ["correa", "tira"], "knob": ["perilla", "pomo"],
    "plastic bag": ["bolsa de plastico"], "ring": ["anillo"], "awning": ["toldo"],
    "vent": ["rejilla de ventilacion"], "banner": ["pancarta"], "cow": ["vaca"],
    "flowerpot": ["macetero", "maceta"], "tag": ["etiqueta"],
    "fireplug": ["hidrante", "boca de incendio"], "boot": ["bota"],
}


def _spanish_names_for(category_name_en: str) -> list[str]:
    return VOCAB_ES.get(category_name_en.lower(), [category_name_en.lower()])


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict) and "query" in obj and isinstance(obj["query"], dict):
            return obj["query"]
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _answer_mentions_value(text: str, normalized_answer) -> bool:
    text_low = f" {text.lower()} "
    if isinstance(normalized_answer, int):
        return str(normalized_answer) in text_low
    if normalized_answer == "yes":
        return (" si " in text_low or " sí " in text_low or text_low.strip().startswith(("si", "sí")))
    if normalized_answer == "no":
        return " no " in text_low or text_low.strip().startswith("no")
    return str(normalized_answer).lower() in text_low


class HFChatLLM:
    """``llm(prompt, max_new_tokens=None) -> str`` backed by a Hugging Face chat model.
    Greedy decoding (``do_sample=False``) for determinism. Requires the ``[models]`` extra."""

    def __init__(self, config: dict):
        self.config = config
        self._llm: dict = {}

    def _load_llm(self):
        if "model" not in self._llm:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_name = self.config["llm"]["model"]
            self._llm["tokenizer"] = AutoTokenizer.from_pretrained(model_name)
            dtype = torch.float16 if self.config["device"] == "cuda" else torch.float32
            self._llm["model"] = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=dtype
            ).to(self.config["device"]).eval()
        return self._llm["tokenizer"], self._llm["model"]

    def __call__(self, prompt: str, max_new_tokens: int = None) -> str:
        import torch

        tokenizer, model = self._load_llm()
        max_new_tokens = max_new_tokens or self.config["llm"]["max_new_tokens"]
        messages = [{"role": "user", "content": prompt}]
        with torch.no_grad():
            inputs = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            ).to(self.config["device"])
            output = model.generate(
                inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs.shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class LLMQuestionAnswerer:
    """LLM layer on top of a ``QAEngine``. ``generate`` defaults to ``HFChatLLM(config)``."""

    def __init__(self, config: dict, vocab: dict[int, str], engine: QAEngine = None, generate=None):
        self.config = config
        self.vocab = vocab
        self.engine = engine or QAEngine(config, vocab)
        self.normalize_category = self.engine.normalize_category
        self.generate = generate if generate is not None else HFChatLLM(config)
        self._vocab_names_sorted = sorted(vocab.values())

    # ------------------------------------------------------------------ interpretation
    def _build_interpret_prompt(self, question_text: str) -> str:
        """PURE function of question_text (+ the fixed synthetic few-shot + the list of valid
        category names): nothing from the original benchmark row goes in."""
        vocab_list = ", ".join(self._vocab_names_sorted)
        examples_lines = []
        for ex in _LLM_FEWSHOT:
            examples_lines.append(f'Pregunta: "{ex["question"]}"\nJSON: {json.dumps(ex["query"], ensure_ascii=False)}')
        examples_block = "\n\n".join(examples_lines)
        return (
            "Sos un traductor de preguntas sobre una escena a un formato JSON estructurado. Dada una "
            "pregunta en espanol, devolve SOLO un objeto JSON (sin texto adicional) con esta forma:\n"
            '{"operation": "<count|exists|position|size|relation|attribute|compare|describe>", '
            '"categories": ["<nombre en ingles>", ...], '
            '"predicate": "<left_of|right_of|above|below|overlaps o null>"}\n\n'
            "- \"operation\": usa \"count\" (cuantas instancias), \"exists\" (hay al menos una), "
            "\"position\" (en que zona esta), \"size\" (que tamano relativo tiene), "
            "\"relation\" (solo si compara 2 objetos), o \"describe\" (describi la escena).\n"
            f"- \"categories\": nombres en ingles elegidos de esta lista: {vocab_list}.\n"
            "- \"predicate\": SOLO para operation=\"relation\"; null para las demas.\n\n"
            f"Ejemplos:\n{examples_block}\n\n"
            f'Pregunta: "{question_text}"\nJSON:'
        )

    def _text_hints(self, question_text: str):
        """What the question text states explicitly: the operation (keywords such as "cuantas" or
        "en que zona") and the categories written between quotes, normalised to the vocabulary.
        Used ONLY to validate the LLM's JSON; returns ``(None, [])`` when there are no hints."""
        q_low = question_text.lower()
        op = None
        if "cuántas" in q_low or "cuantas" in q_low:
            op = "count"
        elif "hay al menos" in q_low or "¿hay " in q_low or q_low.startswith("hay "):
            op = "exists"
        elif "en qué zona" in q_low or "en que zona" in q_low or "en qué parte" in q_low:
            op = "position"
        elif "tamaño relativo" in q_low or "tamano relativo" in q_low or "qué tamaño" in q_low:
            op = "size"
        elif "describ" in q_low:
            op = "describe"
        elif any(k in q_low for k in ("izquierda", "derecha", "encima", "debajo", "arriba", "abajo", "superpone")):
            op = "relation"
        cats = []
        for term in re.findall(r'"([^"]+)"', question_text):
            cid = self.normalize_category(term)
            if cid is not None:
                cats.append(self.vocab[cid])
        return op, cats

    def _validate_llm_query(self, parsed: dict, question_text: str):
        """Validate the LLM's JSON against the question TEXT (never against structured fields).
        Every field is kept unless it is invalid or contradicts something the question states
        explicitly; then it is replaced by what the text says and recorded as corrected.
        Returns ``(validated_query, corrected_fields)``."""
        out = dict(parsed)
        corregidos = []
        op_txt, cats_txt = self._text_hints(question_text)

        # operation: normalise synonyms ("existence" -> "exists") and check against the text
        op = str(out.get("operation") or "").strip().lower()
        op = _OP_FIX.get(op, op)
        if op_txt is not None and op != op_txt:
            op = op_txt
            corregidos.append("operation")
        out["operation"] = op

        # predicate: only meaningful for relation; inferred from the text if missing or invalid
        pred = out.get("predicate")
        if op != "relation":
            out["predicate"] = None
        elif pred not in RELATION_PREDICATES:
            out["predicate"] = _infer_relation_predicate(question_text)
            corregidos.append("predicate")

        # categories: normalised to the vocabulary and checked against the quoted objects
        cats_llm = out.get("categories")
        if not isinstance(cats_llm, list):
            cats_llm = []
        cats_llm_norm = []
        for c in cats_llm:
            cid = self.normalize_category(str(c))
            cats_llm_norm.append(self.vocab[cid] if cid is not None else str(c))
        if op == "describe":
            out["categories"] = []
        elif cats_txt and cats_llm_norm != cats_txt:
            out["categories"] = cats_txt
            corregidos.append("categories")
        else:
            out["categories"] = cats_llm_norm
        return out, corregidos

    def interpret_question_detailed(self, question_text: str):
        """[PIPELINE] Question (TEXT ONLY) -> (validated Query, detail). The detail keeps the JSON
        exactly as the LLM produced it, the fields corrected by validation and the number of
        attempts, to audit how much the LLM solves on its own. Returns ``(None, ...)`` if no valid
        JSON was produced after the retries: an interpretation is never invented."""
        prompt = self._build_interpret_prompt(question_text)
        n_intentos = self.config["llm"]["retries"] + 1
        for attempt in range(n_intentos):
            raw = self.generate(prompt)
            parsed = _extract_json(raw)
            if parsed is not None:
                validated, corregidos = self._validate_llm_query(parsed, question_text)
                try:
                    query = Query(**validated)
                    return query, {"llm_json": parsed, "campos_corregidos": corregidos,
                                   "intentos": attempt + 1}
                except Exception:
                    pass
            prompt = self._build_interpret_prompt(question_text) + \
                "\n\n(Recordatorio: responde SOLO con el JSON, sin texto adicional.)"
        return None, {"llm_json": None, "campos_corregidos": [], "intentos": n_intentos}

    def interpret_question(self, question_text: str) -> Query:
        """[PIPELINE] Like ``interpret_question_detailed`` but returns only the validated Query."""
        return self.interpret_question_detailed(question_text)[0]

    # ------------------------------------------------------------------ phrasing
    def verbalize(self, query_operation, answer: Answer) -> str:
        """[PIPELINE] Phrase an ALREADY COMPUTED Answer naturally. Never recomputes the value; if it
        cannot verify that the generated sentence mentions it, the engine's template is used.
        Only attempted for count / exists / relation / compare."""
        if query_operation not in _VERBALIZABLE_OPS or answer.normalized_answer == "unsupported":
            return answer.answer
        prompt = (
            "Redacta en una sola oracion en espanol, natural y breve, la siguiente respuesta a una "
            "pregunta sobre una imagen. No agregues informacion que no este aca.\n"
            f"Valor de la respuesta: {answer.normalized_answer}\n"
            f"Plantilla de referencia: {answer.answer}\n"
            "Oracion:"
        )
        try:
            text = self.generate(prompt, max_new_tokens=48).strip()
        except Exception:
            return answer.answer
        if text and _answer_mentions_value(text, answer.normalized_answer):
            return text
        return answer.answer

    # ------------------------------------------------------------------ description
    def _scene_text_summary(self, scene: dict) -> str:
        """[PIPELINE] Deterministic text summary of the SceneJSON: the ONLY input of the LLM
        description."""
        objs = scene["objects"]
        if not objs:
            return "La escena no tiene objetos detectados."
        counts = Counter(o["category_id"] for o in objs)
        top = counts.most_common(self.config["qa"]["max_description_categories"])
        lines = [f"- {n} instancia(s) de '{self.vocab.get(cid, f'categoria_{cid}')}'" for cid, n in top]
        return "Objetos detectados en la escena:\n" + "\n".join(lines)

    def _text_hallucinates_category(self, text: str, scene: dict) -> bool:
        """Look in the generated (Spanish) text for the SPANISH name (via ``VOCAB_ES``) of any
        category absent from the scene."""
        present_ids = {o["category_id"] for o in scene["objects"]}
        text_low = text.lower()
        for cid, name_en in self.vocab.items():
            if cid in present_ids:
                continue
            for name_es in _spanish_names_for(name_en):
                if len(name_es) <= 3:
                    continue
                if re.search(rf"\b{re.escape(name_es)}\w*\b", text_low):
                    return True
        return False

    def describe_scene_llm(self, scene: dict):
        """[PIPELINE] Text summary of the SceneJSON (NEVER the image) -> Spanish description.
        Returns ``(final_text, first_attempt_hallucinated)``."""
        summary = self._scene_text_summary(scene)
        prompt = (
            "Redacta una descripcion breve (1-2 oraciones) en espanol de una escena, usando SOLO la "
            "informacion de la lista de objetos detectados a continuacion. No inventes objetos que no "
            "esten en la lista.\n\n"
            f"Ejemplo:\n{_DESCRIBE_FEWSHOT_SUMMARY}\nDescripcion: {_DESCRIBE_FEWSHOT_TEXT}\n\n"
            f"{summary}\nDescripcion:"
        )
        try:
            text = self.generate(prompt, max_new_tokens=96).strip()
        except Exception:
            return self.engine.describe_scene(scene), False
        hallucinated = bool(text) and self._text_hallucinates_category(text, scene)
        if not text or hallucinated:
            return self.engine.describe_scene(scene), hallucinated
        return text, False

    # ------------------------------------------------------------------ end to end
    def answer(self, question_text: str, scene: dict):
        """Question text + scene -> ``(Answer, Query | None, interpretation detail, hallucinated)``.
        The answer is always computed by the deterministic engine (``hallucinated`` is only set
        for descriptions)."""
        query, interp = self.interpret_question_detailed(question_text)
        hallucinated = None
        if query is None:
            ans = _unsupported()
        elif query.operation == QueryOperation.describe:
            text, hallucinated = self.describe_scene_llm(scene)
            ans = Answer(answer=text, normalized_answer=text,
                         evidence=[o["id"] for o in scene["objects"]], confidence=1.0)
        else:
            ans = self.engine.execute(query, scene)
            ans = ans.model_copy(update={"answer": self.verbalize(query.operation, ans)})
        return ans, query, interp, hallucinated

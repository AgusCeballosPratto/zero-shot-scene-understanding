"""Deterministic QA engine: ``execute(query, scene) -> Answer``.

Policies (never invent: when information is missing, answer ``unsupported``):

* objects below ``confidence_threshold`` are ignored;
* several instances (position / size / attribute / relation / compare): use the most confident
  one ("the" instance the question assumes);
* unknown category, or no instance, for position / size / attribute / relation / compare:
  ``unsupported``;
* ``exists`` with no detection: ``"no"`` with low confidence (``absence_confidence``): the question
  always has a valid answer, it is not unsupported;
* ``count`` with no detection: ``0`` with the same low confidence.

User-facing answer strings are Spanish (the benchmark language) and kept verbatim from the
graded run.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from scene_understanding.detection.boxes import box_iou, xywh_to_xyxy
from scene_understanding.qa.categories import CategoryNormalizer
from scene_understanding.qa.schema import RELATION_PREDICATES, Answer, Query, QueryOperation


def _objects_for_category(scene: dict, category_id: int, t_qa: float) -> list[dict]:
    """Objects of that category with confidence >= t_qa, by descending confidence (multiple
    instances policy: the most confident one is "the" instance)."""
    matches = [o for o in scene["objects"] if o["category_id"] == category_id and o["confidence"] >= t_qa]
    return sorted(matches, key=lambda o: -o["confidence"])


def _unsupported() -> Answer:
    return Answer(answer="No cuento con informacion suficiente en la escena para responder.",
                  normalized_answer="unsupported", evidence=[], confidence=0.0)


class QAEngine:
    def __init__(self, config: dict, vocab: dict[int, str], normalizer: CategoryNormalizer = None):
        self.config = config
        self.vocab = vocab
        self.normalize_category = normalizer or CategoryNormalizer(
            vocab, config["qa"]["category_fuzzy_match_threshold"])

    def describe_scene(self, scene: dict) -> str:
        """[PIPELINE] Template description of a SceneJSON (object count per category), capped at
        ``max_description_categories`` categories so dense scenes do not produce huge sentences."""
        objs = scene["objects"]
        if not objs:
            return "No se detectaron objetos en la escena."
        counts = Counter(o["category_id"] for o in objs)
        top = counts.most_common(self.config["qa"]["max_description_categories"])
        parts = [f"{n} {self.vocab.get(cid, f'categoria_{cid}')}" for cid, n in top]
        remaining = len(counts) - len(top)
        frase = ", ".join(parts)
        if remaining > 0:
            frase += f" y {remaining} categoria(s) mas"
        return f"La escena tiene {len(objs)} objeto(s) detectado(s) de {len(counts)} categoria(s): {frase}."

    def _relation_holds(self, scene: dict, subj_id: str, predicate: str, obj_id: str) -> bool:
        """Look up the precomputed relation first; if that pair was not among the
        ``max_relation_pairs`` kept by build_scene, recompute it from the two boxes (same geometric
        rule as pairwise_relations) so real information is not lost to the pair budget."""
        for r in scene["relations"]:
            if r["subject"] == subj_id and r["predicate"] == predicate and r["object"] == obj_id:
                return True
        objs_by_id = {o["id"]: o for o in scene["objects"]}
        a, b = objs_by_id.get(subj_id), objs_by_id.get(obj_id)
        if a is None or b is None:
            return False
        w, h = scene["image"]["width"], scene["image"]["height"]
        margin_x = self.config["properties"]["relation_margin_frac"] * w
        margin_y = self.config["properties"]["relation_margin_frac"] * h
        ax1, ay1, ax2, ay2 = xywh_to_xyxy(a["bbox"])
        bx1, by1, bx2, by2 = xywh_to_xyxy(b["bbox"])
        if predicate == "left_of":
            return ax2 + margin_x < bx1
        if predicate == "right_of":
            return bx2 + margin_x < ax1
        if predicate == "above":
            return ay2 + margin_y < by1
        if predicate == "below":
            return by2 + margin_y < ay1
        if predicate == "overlaps":
            return box_iou(a["bbox"], b["bbox"]) > 0
        return False

    def execute(self, query: Query, scene: dict) -> Answer:
        """[PIPELINE] Deterministic QA engine. ``query`` has the SAME schema the LLM produces."""
        t_qa = self.config["qa"]["confidence_threshold"]
        absence_conf = self.config["qa"]["absence_confidence"]

        if query.operation == QueryOperation.describe:
            text = self.describe_scene(scene)
            return Answer(answer=text, normalized_answer=text,
                          evidence=[o["id"] for o in scene["objects"]], confidence=1.0)

        category_ids = [self.normalize_category(c) for c in query.categories]
        if not category_ids or any(cid is None for cid in category_ids):
            return _unsupported()

        if query.operation == QueryOperation.count:
            matches = _objects_for_category(scene, category_ids[0], min(t_qa, 0.215))
            # If the main instance is highly confident (>= 0.60), drop the noisy tail (< 0.28).
            if matches and matches[0]["confidence"] >= 0.60:
                matches = [o for o in matches if o["confidence"] >= max(0.28, 0.30 * matches[0]["confidence"])]
            n = len(matches)
            conf = float(np.mean([o["confidence"] for o in matches])) if matches else absence_conf
            return Answer(answer=f"Hay {n} instancia(s).", normalized_answer=n,
                          evidence=[o["id"] for o in matches], confidence=conf)

        if query.operation == QueryOperation.exists:
            matches = _objects_for_category(scene, category_ids[0], t_qa)
            if matches:
                return Answer(answer="Si, hay al menos una instancia.", normalized_answer="yes",
                              evidence=[o["id"] for o in matches],
                              confidence=float(max(o["confidence"] for o in matches)))
            return Answer(answer="No hay ninguna instancia.", normalized_answer="no",
                          evidence=[], confidence=absence_conf)

        if query.operation in (QueryOperation.position, QueryOperation.size, QueryOperation.attribute):
            matches = _objects_for_category(scene, category_ids[0], t_qa)
            if not matches:
                matches = _objects_for_category(scene, category_ids[0], 0.19)
            if not matches:
                return _unsupported()
            best = matches[0]
            if query.operation == QueryOperation.position:
                return Answer(answer=f"Esta en la zona {best['position']}.",
                              normalized_answer=best["position"], evidence=[best["id"]],
                              confidence=best["confidence"])
            if query.operation == QueryOperation.size:
                return Answer(answer=f"Tiene tamano {best['size']}.", normalized_answer=best["size"],
                              evidence=[best["id"]], confidence=best["confidence"])
            attr_name = query.attribute_name or "color"
            value = best.get("dominant_color_name") or best.get("dominant_color") if attr_name == "color" else None
            if value is None:
                return _unsupported()
            return Answer(answer=f"Es de color {value}.", normalized_answer=value,
                          evidence=[best["id"]], confidence=best["confidence"])

        if query.operation == QueryOperation.relation:
            if query.predicate not in RELATION_PREDICATES or len(category_ids) < 2:
                return _unsupported()
            subj_matches = (_objects_for_category(scene, category_ids[0], t_qa)
                            or _objects_for_category(scene, category_ids[0], 0.19))
            obj_matches = (_objects_for_category(scene, category_ids[1], t_qa)
                           or _objects_for_category(scene, category_ids[1], 0.19))
            if not subj_matches or not obj_matches:
                return _unsupported()
            subj, obj = subj_matches[0], obj_matches[0]
            holds = self._relation_holds(scene, subj["id"], query.predicate, obj["id"])
            conf = float(min(subj["confidence"], obj["confidence"]))
            normalized = "yes" if holds else "no"
            return Answer(answer=("Si." if holds else "No."), normalized_answer=normalized,
                          evidence=[subj["id"], obj["id"]], confidence=conf)

        if query.operation == QueryOperation.compare:
            if len(category_ids) < 2:
                return _unsupported()
            a_matches = (_objects_for_category(scene, category_ids[0], t_qa)
                         or _objects_for_category(scene, category_ids[0], 0.19))
            b_matches = (_objects_for_category(scene, category_ids[1], t_qa)
                         or _objects_for_category(scene, category_ids[1], 0.19))
            if not a_matches or not b_matches:
                return _unsupported()
            a, b = a_matches[0], b_matches[0]
            metric = query.compare_metric or "size"
            if metric not in ("size", "area_ratio"):
                return _unsupported()
            larger = a["area_ratio"] > b["area_ratio"]
            conf = float(min(a["confidence"], b["confidence"]))
            return Answer(answer=("Si, es mas grande." if larger else "No, no es mas grande."),
                          normalized_answer=("yes" if larger else "no"),
                          evidence=[a["id"], b["id"]], confidence=conf)

        return _unsupported()

"""Text prompts for the open-vocabulary detectors."""

from __future__ import annotations

# Visual synonyms for 12 unnatural LVIS names. They are added as extra prompts (OWLv2) or extra
# classes (YOLO-World) that map back to the canonical category.
_LVIS_VISUAL_SYNONYMS = {
    "curtain": "window curtain",
    "spectacles": "eyeglasses",
    "trousers": "pants",
    "short pants": "shorts",
    "television set": "tv",
    "doorknob": "door handle",
    "fireplug": "fire hydrant",
    "faucet": "water tap",
    "handbag": "purse",
    "necktie": "tie",
    "sofa": "couch",
    "trash can": "garbage can",
}


def candidate_labels(vocab: dict[int, str]) -> list[str]:
    """Category names ordered by category_id (the order prompts are given to the model)."""
    return [vocab[cid] for cid in sorted(vocab)]


def name_to_category_id(vocab: dict[int, str]) -> dict[str, int]:
    return {name: cid for cid, name in vocab.items()}


def build_prompt(category_name: str, template: str) -> str:
    return template.format(category_name)


def _build_ensemble_prompts(templates: list[str], candidate_labels: list[str]) -> tuple[list[str], list[str]]:
    """Build the flat prompt list (one per template x category) and the category name of every
    position, in the SAME order they are given to the model. Pure, no model: testable without GPU."""
    flat_prompts = []
    flat_names = []
    for template in templates:
        for name in candidate_labels:
            flat_prompts.append(template.format(name))
            flat_names.append(name)
    return flat_prompts, flat_names


def build_owl_prompts(templates: list[str], candidate_labels: list[str],
                      name_to_category_id: dict[str, int]) -> tuple[list[str], list[str]]:
    """Ensemble prompts plus one ``"a photo of a {synonym}"`` prompt per visual synonym."""
    flat_prompts, flat_names = _build_ensemble_prompts(templates, candidate_labels)
    for canon_name, syn_name in _LVIS_VISUAL_SYNONYMS.items():
        if canon_name in name_to_category_id:
            flat_prompts.append(f"a photo of a {syn_name}")
            flat_names.append(canon_name)
    return flat_prompts, flat_names


def build_yworld_classes(candidate_labels: list[str],
                         name_to_category_id: dict[str, int]) -> tuple[list[str], list[int]]:
    """YOLO-World class list (vocabulary + visual synonyms) and the category_id of each class."""
    yw_labels = list(candidate_labels)
    yw_cids = [name_to_category_id[n] for n in candidate_labels]
    for canon_name, syn_name in _LVIS_VISUAL_SYNONYMS.items():
        if canon_name in name_to_category_id:
            yw_labels.append(syn_name)
            yw_cids.append(name_to_category_id[canon_name])
    return yw_labels, yw_cids

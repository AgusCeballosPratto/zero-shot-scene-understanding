"""The YAML config must reproduce the notebook's CONFIG exactly (graded run)."""

from scene_understanding.config import load_config

# Literal copy of CONFIG from notebooks/TPI_IA_2026P_23.ipynb (cell "Fase 0 — Setup"),
# without the runtime-resolved "device" key.
NOTEBOOK_CONFIG = {
    "seed": 42,
    "detect": {
        "model": "owlv2",
        "checkpoint": "google/owlv2-base-patch16-ensemble",
        "score_threshold": 0.22,
        "input_size": 960,
        "prompt_template": "a photo of a {}",
        "prompt_ensemble_templates": [
            "a photo of a {}",
            "a {}",
            "a close-up photo of a {}",
            "a photo of a small {}",
        ],
        "nms_iou": 0.50,
        "cross_class_nms": False,
        "max_detections": 100,
    },
    "segment": {
        "model": "sam2.1_hiera_base_plus",
        "multimask_output": False,
        "postprocess": {"clip_to_box": True, "min_component_px": 20, "fill_holes": True},
    },
    "properties": {
        "size_thresholds_rel_area": {"small": 0.01, "large": 0.10},
        "relation_margin_frac": 0.05,
        "near_dist_frac": 0.15,
        "max_relation_pairs": 80,
    },
    "qa": {
        "confidence_threshold": 0.24,
        "absence_confidence": 0.3,
        "max_description_categories": 6,
        "category_fuzzy_match_threshold": 82,
    },
    "llm": {"model": "Qwen/Qwen2.5-1.5B-Instruct", "max_new_tokens": 256, "retries": 2},
}


def test_default_config_matches_notebook():
    config = load_config()
    device = config.pop("device")
    assert device in {"cuda", "cpu"}
    assert config == NOTEBOOK_CONFIG


def test_overrides_are_deep_merged_and_do_not_mutate_defaults():
    config = load_config(overrides={"detect": {"score_threshold": 0.30}})
    assert config["detect"]["score_threshold"] == 0.30
    assert config["detect"]["nms_iou"] == 0.50
    assert load_config()["detect"]["score_threshold"] == 0.22

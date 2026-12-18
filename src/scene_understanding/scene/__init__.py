"""SceneJSON construction: per-object properties, spatial relations and self-consistency checks."""

from scene_understanding.scene.builder import build_scene
from scene_understanding.scene.consistency import check_scene_consistency
from scene_understanding.scene.relations import pairwise_relations

__all__ = ["build_scene", "check_scene_consistency", "pairwise_relations"]

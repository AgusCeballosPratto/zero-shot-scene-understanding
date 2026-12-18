"""[EVAL] Fixed tuning / hold-out split of the 120 development images."""

from __future__ import annotations

import numpy as np

from scene_understanding.config import SEED


def make_splits(image_ids, seed: int = SEED, n_tuning: int = 80) -> dict:
    """Deterministic split used by every phase: parameters are chosen on ``tuning`` (80 images)
    and results are reported on ``holdout`` (40 images)."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(sorted(image_ids))
    tuning = sorted(int(i) for i in shuffled[:n_tuning])
    holdout = sorted(int(i) for i in shuffled[n_tuning:])
    assert not (set(tuning) & set(holdout))
    return {"seed": seed, "tuning": tuning, "holdout": holdout}

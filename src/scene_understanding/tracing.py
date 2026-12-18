"""Run tracing: per-stage JSONL records, run metadata and artifacts, plus post-hoc analysis.

Every call of a traced stage appends one line to ``<output_dir>/traces/<run_id>.jsonl`` with
``run_id, image_id, stage, model, t_start, t_end, duration, status (ok/error), params, n_in, n_out,
artifact, error, traceback``. ``start_run`` writes ``<run_id>.meta.json`` with the config, seed,
library versions, GPU and a fingerprint of the INPUT data. Nothing here reads ground truth.

Replaces the notebook's module-level state (``_TRACE_STATE``, ``TRACES_DIR``, ``ARTIFACTS_DIR``)
with a ``Tracer`` instance.
"""

from __future__ import annotations

import functools
import hashlib
import json
import platform
import time
import traceback
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scene_understanding.io.data import list_dev_images, list_test_images


def _dataset_hash(data_dir: Path, vocab: dict[int, str]) -> str:
    """Fingerprint of the INPUT data (dev+test file names, vocabulary, schema) to detect dataset
    changes between runs. Never reads the annotation file (GT)."""
    h = hashlib.sha256()
    for p in list_dev_images(data_dir) + list_test_images(data_dir):
        h.update(p.name.encode("utf-8"))
    for cid in sorted(vocab):
        h.update(f"{cid}:{vocab[cid]}".encode("utf-8"))
    h.update((Path(data_dir) / "scene_schema.json").read_bytes())
    return h.hexdigest()


def _library_versions() -> dict:
    import importlib.metadata as _ilm

    versions = {"python": platform.python_version()}
    _dist_names = {"numpy": "numpy", "torch": "torch", "transformers": "transformers",
                   "cv2": "opencv-python-headless", "sklearn": "scikit-learn",
                   "jsonschema": "jsonschema"}
    for mod_name, dist_name in _dist_names.items():
        try:
            versions[mod_name] = _ilm.version(dist_name)
        except _ilm.PackageNotFoundError:
            try:
                mod = __import__(mod_name)
                versions[mod_name] = getattr(mod, "__version__", "unknown")
            except ImportError:
                versions[mod_name] = None
    return versions


def _gpu_info() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            return {"device": torch.cuda.get_device_name(0), "cuda_version": torch.version.cuda}
        return {"device": "cpu"}
    except ImportError:
        return {"device": "unknown (torch not installed)"}


def _count(x) -> int:
    if x is None:
        return 0
    if isinstance(x, dict) and "objects" in x:
        return len(x["objects"])
    try:
        return len(x)
    except TypeError:
        return 1


class Tracer:
    def __init__(self, output_dir: str | Path = "outputs"):
        self.traces_dir = Path(output_dir) / "traces"
        self.artifacts_dir = Path(output_dir) / "artifacts"
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.state = {"run_id": None, "image_id": None}

    # ------------------------------------------------------------------ recording
    def start_run(self, config: dict, data_dir: Path, vocab: dict[int, str], run_id: str = None) -> str:
        """Start a traced run: create (or receive) a run_id and write ``<run_id>.meta.json`` with
        reproducible metadata of the whole run. Must be called before any traced stage.

        If a JSONL already exists for that run_id it is deleted first: records are appended, so a
        re-run with a fixed run_id would otherwise accumulate duplicates (and two runs must produce
        the same result)."""
        run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        existing_jsonl = self.traces_dir / f"{run_id}.jsonl"
        if existing_jsonl.exists():
            existing_jsonl.unlink()
        meta = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": config["seed"],
            "config": config,
            "library_versions": _library_versions(),
            "gpu": _gpu_info(),
            "dataset_hash": _dataset_hash(data_dir, vocab),
            "dataset_counts": {"dev": len(list_dev_images(data_dir)), "test": len(list_test_images(data_dir))},
        }
        (self.traces_dir / f"{run_id}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.state["run_id"] = run_id
        self.state["image_id"] = None
        return run_id

    @contextmanager
    def current_image(self, image_id: str):
        """Set the image_id used by traced stages called inside the ``with`` block."""
        prev = self.state.get("image_id")
        self.state["image_id"] = image_id
        try:
            yield
        finally:
            self.state["image_id"] = prev

    def _append_trace_record(self, record: dict) -> None:
        path = self.traces_dir / f"{record['run_id']}.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _save_artifact(self, run_id: str, image_id: str, stage: str, payload) -> str:
        out_dir = self.artifacts_dir / run_id / str(image_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{stage}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    def traced(self, stage: str, model=None, params_fn=None, count_in=None, count_out=None,
               default_factory=None, serialize=None):
        """Decorator for a pipeline stage. On error, records the traceback and either re-raises
        (no ``default_factory``) or degrades gracefully by returning ``default_factory(*args)``."""
        def deco(fn):
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                run_id = self.state.get("run_id")
                if run_id is None:
                    raise RuntimeError("Call start_run() before using a traced function")
                image_id = self.state.get("image_id")
                n_in = count_in(*args, **kwargs) if count_in else _count(args[0] if args else None)
                params = params_fn() if params_fn else {}
                t0 = time.time()
                status, error, tb = "ok", None, None
                try:
                    result = fn(*args, **kwargs)
                except Exception as exc:
                    status, error, tb = "error", str(exc), traceback.format_exc()
                    if default_factory is None:
                        self._append_trace_record({
                            "run_id": run_id, "image_id": image_id, "stage": stage, "model": model,
                            "t_start": t0, "t_end": time.time(), "duration": time.time() - t0,
                            "status": status, "params": params, "n_in": n_in, "n_out": 0,
                            "artifact": None, "error": error, "traceback": tb,
                        })
                        raise
                    result = default_factory(*args, **kwargs)
                artifact_path = None
                if serialize is not None:
                    try:
                        artifact_path = self._save_artifact(run_id, image_id, stage, serialize(result))
                    except Exception:
                        pass  # saving artifacts must never break the run
                n_out = count_out(result) if count_out else _count(result)
                t1 = time.time()
                self._append_trace_record({
                    "run_id": run_id, "image_id": image_id, "stage": stage, "model": model,
                    "t_start": t0, "t_end": t1, "duration": t1 - t0,
                    "status": status, "params": params, "n_in": n_in, "n_out": n_out,
                    "artifact": artifact_path, "error": error, "traceback": tb,
                })
                return result
            return wrapper
        return deco

    # ------------------------------------------------------------------ analysis
    def reconstruct_run(self, run_id: str) -> dict:
        """Read ``<run_id>.jsonl`` + ``<run_id>.meta.json`` and group the stage records per image in
        chronological order. Together with the referenced artifacts, this shows for any image what
        went in and out of every stage, how long it took and whether it failed."""
        meta_path = self.traces_dir / f"{run_id}.meta.json"
        jsonl_path = self.traces_dir / f"{run_id}.jsonl"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        records_by_image = {}
        if jsonl_path.exists():
            with open(jsonl_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    records_by_image.setdefault(rec["image_id"], []).append(rec)
        for recs in records_by_image.values():
            recs.sort(key=lambda r: r["t_start"])
        return {"meta": meta, "images": records_by_image}

    def trace_analysis(self, run_id: str) -> dict:
        """Timing table (n, mean, median, total) and error count per stage over the whole run."""
        recon = self.reconstruct_run(run_id)
        durations_by_stage = defaultdict(list)
        errors_by_stage = Counter()
        for records in recon["images"].values():
            for r in records:
                durations_by_stage[r["stage"]].append(r["duration"])
                if r["status"] != "ok":
                    errors_by_stage[r["stage"]] += 1
        timing = {
            stage: {"n": len(durs), "mean_s": float(np.mean(durs)), "median_s": float(np.median(durs)),
                    "total_s": float(np.sum(durs))}
            for stage, durs in durations_by_stage.items()
        }
        return {"run_id": run_id, "n_images": len(recon["images"]), "timing_by_stage": timing,
                "errors_by_stage": dict(errors_by_stage)}

    def attribute_degradation(self, run_id: str, image_id: str) -> str | None:
        """Stage of the first non-ok record for ``image_id`` (records are in pipeline order), or
        ``None`` if no infrastructure degradation was recorded for that image."""
        recon = self.reconstruct_run(run_id)
        for r in recon["images"].get(image_id, []):
            if r["status"] != "ok":
                return r["stage"]
        return None

    def attribute_degradation_all(self, run_id: str) -> Counter:
        """How many images degraded at each stage (empty = healthy pipeline)."""
        recon = self.reconstruct_run(run_id)
        counts = Counter()
        for image_id in recon["images"]:
            stage = self.attribute_degradation(run_id, image_id)
            if stage is not None:
                counts[stage] += 1
        return counts

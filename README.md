# Zero-Shot Scene Understanding

[![tests](https://github.com/AgusCeballosPratto/zero-shot-scene-understanding/actions/workflows/tests.yml/badge.svg)](https://github.com/AgusCeballosPratto/zero-shot-scene-understanding/actions/workflows/tests.yml)
![Python](<https://img.shields.io/badge/python-3.10%20%7C%203.11-blue>)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**English** · [Español](README.es.md)

An end-to-end pipeline that turns **any image into a structured, queryable scene description**
(SceneJSON) and answers natural-language questions about it, **without training any model and
without ever looking at ground truth at inference time**.

* **Open-vocabulary detection**: OWLv2 and YOLO-Worldv2 fused by consensus over a 120-category
  LVIS vocabulary.
* **Instance segmentation**: SAM2, prompted with the detector's boxes.
* **Scene graph**: per-object geometry, position, size and colour derived from the masks, plus
  spatial relations.
* **Grounded QA**: a deterministic rule engine, and an LLM layer (Qwen2.5-1.5B) that only
  *interprets* the question. The LLM never computes an answer.

Built as the integrative project of the Artificial Intelligence course at UTN FRC (Spring 2026,
Kaggle competition). **Final grade: 10/10.**

![Threshold sweep, SAM2 oracle and ablations](docs/figures/fig4_threshold_oracle_ablations.png)

## Results

All metrics follow LVIS federated evaluation rules (IoU ≥ 0.5) and are reported on a **40-image
hold-out** split that was never used to choose parameters (selection was done on a separate
80-image tuning split, seed 42).

| Component          | Metric                                                    | Value                           |
| ------------------ | --------------------------------------------------------- | ------------------------------- |
| Detection          | Box F1 / Precision / Recall                               | **0.684** / 0.740 / 0.635 |
| Segmentation       | Mask F1 (real pipeline)                                   | **0.651**                 |
| Segmentation       | Mask F1 with ground-truth boxes (oracle)                  | 0.923                           |
| SceneJSON          | Valid against the schema / fully self-consistent          | 180/180 · 180/180              |
| Derived properties | Position / size agreement with GT masks (matched objects) | 0.988 / 0.981                   |
| QA, deterministic  | Accuracy (questions with an unambiguous answer)           | 0.85                            |
| QA, LLM            | Valid JSON / correct interpretation after validation      | 100% / 100%                     |
| QA, LLM            | End-to-end accuracy / hallucinated descriptions           | 0.85 / 0%                       |
| Kaggle             | Public score (PipelineScore)                              | 0.6817                          |

**Key finding.** With perfect boxes SAM2 reaches a mask F1 of 0.923, but with our detector's boxes
it reaches 0.651. The masks are equally precise when the object is found (mean IoU 0.834 vs 0.818).
So almost all of the loss comes from detection, and the experiments therefore focused on the
detector.

## How it works

```mermaid
flowchart LR
    IMG[Image] --> OWL["OWLv2 · 4 templates + synonyms"]
    IMG --> YW["YOLO-Worldv2 · TTA"]
    OWL --> CONS["Consensus fusion + LVIS bridges + NMS"]
    YW --> CONS
    CONS -->|box prompts| SAM[SAM2]
    SAM --> SCENE["SceneJSON: objects, properties, relations"]
    Q["Question text"] --> LLM["LLM → Query JSON (validated)"]
    LLM --> ENGINE[Rule engine]
    SCENE --> ENGINE
    ENGINE --> A[Answer + evidence]
```

1. **Detector ensemble with consensus.** OWLv2 (ViT) evaluates 4 prompt templates plus 12 visual
   synonyms for unnatural LVIS names (`television set` → `tv`) in a single forward pass. YOLO-World
   (CNN) runs on the same vocabulary. When both see the same object the scores are combined;
   objects seen by only one model must clear a stricter, size- and category-aware threshold. LVIS
   semantic bridges (handle ↔ doorknob, baseball glove → glove, …) and an NMS that preserves
   stacked instances (books, plates, chairs) complete the step. The consensus alone adds
   **+0.049 F1** over OWLv2 alone.
2. **SAM2 segmentation.** One mask per detected box, clipped to the box, cleaned of fragments, and
   de-duplicated when two detections claim the same object. The final box blends 70% detector and
   30% mask.
3. **SceneJSON.** Area, centroid, 3×3 grid position, size bucket and dominant colour (k-means in
   CIELAB) are derived from each mask. Spatial relations (`left_of`, `above`, `overlaps`, …) use a
   pair budget that reserves room for non-overlapping pairs, so dense scenes still get directional
   relations. Every field is labelled as *observed* or *derived*.
4. **QA through a shared intermediate `Query`.** Both modes translate the question into the same
   JSON and the same rule engine executes it.
   * **Deterministic mode:** uses the question's structured fields.
   * **LLM mode:** receives *only* the question text. Its JSON is validated against that text and
     corrected when it contradicts it.
   * **Shared policy:** the engine answers `unsupported` instead of guessing. The LLM may only
     rephrase an answer that was already computed, and the rephrasing is rejected if it does not
     mention the computed value.

### Ablations (hold-out, one change at a time)

| Variant vs adopted                       | F1 variant | F1 adopted | Δ       |
| ---------------------------------------- | ---------- | ---------- | -------- |
| OWLv2 only (no YOLO-World consensus)     | 0.6350     | 0.6837     | −0.0486 |
| Per-category thresholds (vs global 0.22) | 0.6319     | 0.6837     | −0.0517 |
| Per size×frequency thresholds           | 0.6822     | 0.6837     | −0.0015 |
| 1 prompt template (vs 4)                 | 0.6809     | 0.6837     | −0.0028 |
| SAM2 Hiera small (vs base+) · mask F1   | 0.6429     | 0.6512     | −0.0083 |
| No mask clean-up · mask F1              | 0.6502     | 0.6512     | −0.0010 |

One lesson: the per-bucket threshold improved during development but **lowered** the Kaggle public
score (0.6817 → 0.6609), because its calibration depended on the category mix of the development
set. See [`experiments/`](experiments/README.md).

## Quickstart

```bash
git clone https://github.com/AgusCeballosPratto/zero-shot-scene-understanding.git
cd zero-shot-scene-understanding
pip install -e ".[models]"        # torch, transformers, ultralytics, sam2 (GPU recommended)
# pip install -e ".[dev]"         # lightweight: tests, QA engine, evaluation only
```

The competition data (images, annotations, vocabulary) is not redistributed. Download it from the
[Kaggle competition](https://www.kaggle.com/competitions/tpi-ia-2026-primavera-comprension-visual-de-escenas).

```bash
# Image(s) -> SceneJSON
scene-understanding predict photo.jpg --categories path/to/categories.csv --out scenes/ --pretty

# Ask a question (Spanish) about a scene, LLM mode
scene-understanding ask scenes/photo.json "¿Cuántas personas hay en la imagen?" --categories path/to/categories.csv

# Reproduce the full Kaggle submission (80 SceneJSONs + benchmark answers in both modes)
scene-understanding submit --data-dir /kaggle/input/<competition> --out submission.csv

# Hold-out metrics (+ SAM2 oracle with ground-truth boxes)
scene-understanding evaluate --data-dir /kaggle/input/<competition> --oracle
```

```python
from scene_understanding import load_config
from scene_understanding.io import load_vocab
from scene_understanding.pipeline import ScenePipeline
from scene_understanding.qa import LLMQuestionAnswerer

config = load_config()
vocab = load_vocab("/kaggle/input/<competition>")  # {category_id: name}, from categories.csv
scene = ScenePipeline(config, vocab).run("photo.jpg")
answer, query, *_ = LLMQuestionAnswerer(config, vocab).answer("¿Hay algún perro?", scene)
print(query, answer.normalized_answer, answer.evidence)
```

## Repository structure

```
├── configs/default.yaml        # adopted configuration (threshold 0.22, SAM2 base+, ...)
├── src/scene_understanding/
│   ├── detection/              # OWLv2 + YOLO-World consensus ensemble, NMS
│   ├── segmentation/           # SAM2 wrapper and mask post-processing
│   ├── properties/ scene/      # mask-derived properties, SceneJSON, relations
│   ├── qa/                     # Query/Answer, rule engine, LLM layer
│   ├── evaluation/             # [EVAL only] LVIS evaluator, hold-out runner
│   ├── pipeline.py tracing.py submission.py cli.py
├── tests/                      # ~1,900 tests, CPU-only, no model downloads
├── notebooks/
│   ├── TPI_IA_2026P_23.ipynb   # original graded Kaggle notebook
│   └── verify_refactor.ipynb   # regenerates the submission and diffs it against the graded one
├── docs/                       # technical report (Spanish), figures, architecture
└── experiments/                # ablation table
```

## Testing and reproducibility

```bash
pip install -e ".[dev]" && pytest
```

The package is a refactor of the graded notebook, and the test suite checks that nothing changed
along the way:

* **Equivalence with the original notebook.** `tests/notebook_reference.py` extracts each function
  from the graded `.ipynb`, and every migrated function is compared against it on thousands of
  randomized inputs. This covers the consensus fusion, NMS, SAM2 post-processing, relations, the QA
  engine and the LLM layer (with a fake model that returns the same outputs to both sides).
* **Equivalence with the graded output.** Scenes taken from the submitted `submission.csv` are
  used as fixtures. From them, the tests recompute the relations, the geometry and **all 120 graded
  benchmark answers** and get exactly the same values.
* **Mutation-checked.** Changing a single constant in the detector fusion or the QA engine (even by
  0.001) makes the suite fail.
* **Design rules as tests.** No module of the inference path may import the evaluation package or
  reference annotation fields, and the LLM's signature, code and real prompt contain only the
  question text.
* **End to end.** [`notebooks/verify_refactor.ipynb`](notebooks/verify_refactor.ipynb) runs the
  package on Kaggle and diffs the regenerated submission against the graded one.

## Limitations and future work

* Small, frequent objects account for most misses (recall: small 0.59, medium 0.73, large 0.92). A
  second high-resolution OWLv2 pass would need interpolated position embeddings.
* Thresholds should be validated with k-fold splits of the development set, which would have
  anticipated the Experiment 7 regression without relying on the leaderboard.
* A detector ↔ SAM2 feedback loop could correct boxes that merge two objects or cover only part of
  one (`chair`, `curtain`, `broccoli`).

## Authors

Group 23 (5K2), Artificial Intelligence, Universidad Tecnológica Nacional, Facultad Regional
Córdoba.

| Member                                   | Student ID |
| ---------------------------------------- | ---------- |
| **Agustín José Ceballos Pratto** | 93203      |
| Alan Yair Ghibaudo                       | 97570      |
| Sebastián Sidorowicz                    | 90750      |
| Genaro Agustín Villegas                 | 91541      |

## License

[MIT](LICENSE). The competition data belongs to its owners and is not included.

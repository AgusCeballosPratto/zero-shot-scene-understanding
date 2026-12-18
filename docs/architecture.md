# Architecture

```mermaid
flowchart LR
    IMG[Image] --> OWL["OWLv2<br/>4 prompt templates<br/>+ 12 visual synonyms"]
    IMG --> YW["YOLO-Worldv2<br/>1024 px + TTA"]
    OWL --> CONS["Consensus fusion<br/>multi-patch support<br/>LVIS semantic bridges<br/>stack-aware NMS"]
    YW --> CONS
    CONS -->|boxes as prompts| SAM["SAM2 (Hiera base+)<br/>clip, clean-up,<br/>duplicate resolution"]
    SAM --> PROPS["Mask-derived properties<br/>area, centroid, 3x3 position,<br/>size, dominant colour"]
    PROPS --> SCENE["SceneJSON<br/>objects + relations<br/>+ provenance"]
    SCENE --> CHECK[Consistency checks]

    Q1["Question + structured fields"] --> DET[Deterministic mapping]
    Q2["Question TEXT only"] --> LLM["Qwen2.5-1.5B (greedy)<br/>synthetic few-shot"]
    LLM --> VAL["Validation against<br/>the question text"]
    DET --> QUERY[["Query (JSON)"]]
    VAL --> QUERY
    QUERY --> ENGINE["Rule engine<br/>execute(query, scene)"]
    SCENE --> ENGINE
    ENGINE --> ANS[Answer + evidence + confidence]
    ANS -.->|phrasing only, verified| LLM2[LLM verbalize]
```

## Design rules (enforced by tests)

| Rule | Where it is enforced |
|---|---|
| The inference pipeline never reads ground truth | `tests/test_no_gt_leakage.py` scans every module outside `evaluation/` |
| The LLM only receives the question text (never structured fields or the image) | `tests/test_qa.py::test_llm_receives_only_the_question_text` and the captured-prompt test |
| The LLM never computes an answer: its JSON is executed by the rule engine | `LLMQuestionAnswerer.answer`; graded LLM answers are replayed through the engine in `tests/test_qa.py` |
| Descriptions never mention categories absent from the scene | `_text_hallucinates_category` with Spanish names (`VOCAB_ES`) |
| Masks are uncompressed column-major RLE that round-trips exactly | `tests/test_io.py` |
| Same input, same output | seeded k-means, greedy decoding, fixed split (seed 42) |

## Package layout

| Module | Responsibility | Notebook phase |
|---|---|---|
| `io/` | RLE codec, data loaders (no annotations), schema validation | 0 |
| `detection/` | prompts, OWLv2 + YOLO-World ensemble, consensus, NMS | 2 |
| `segmentation/` | SAM2 wrapper, mask post-processing | 3 |
| `properties/` | geometry and colour from masks | 3 |
| `scene/` | SceneJSON builder, relations, consistency | 4 |
| `tracing.py` | per-stage JSONL traces, run metadata, degradation attribution | 5 |
| `pipeline.py` | `ScenePipeline`: image → SceneJSON (plain or traced) | 4–5 |
| `qa/` | `Query`/`Answer`, rule engine, deterministic mode, LLM layer, benchmark | 6–7 |
| `submission.py` | Kaggle CSV (xyxy boxes) | 6, 9 |
| `evaluation/` | **[EVAL only]** LVIS evaluator, hold-out runner, mask IoU, splits | 2–3 |
| `cli.py` | `predict`, `ask`, `submit`, `evaluate`, `validate` | — |

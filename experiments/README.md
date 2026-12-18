# Experiments

`ablations.csv` lists the Phase 8 ablations exactly as reported in the final technical report
([Table 6](../docs/REPORTE_TECNICO.md#34-experimentos)). Every experiment changes **one** thing
with respect to the adopted configuration (same images, same seed) and is evaluated on the
40-image hold-out split. An alternative is adopted only if it is **strictly** better.

| # | What changed | Variant F1 | Adopted F1 | Δ | Decision |
|---|---|---|---|---|---|
| 1 | OWLv2 input 640 px (vs 960) | — | 0.6837 | — | technical failure, keep 960 |
| 2 | Mask clean-up off | 0.6502 (mask) | 0.6512 | −0.0010 | keep |
| 3 | SAM2 Hiera small (vs base_plus) | 0.6429 (mask) | 0.6512 | −0.0083 | keep base_plus |
| 5 | 1 prompt template (vs 4) | 0.6809 | 0.6837 | −0.0028 | keep 4 |
| 6 | Per-category threshold | 0.6319 | 0.6837 | −0.0517 | not adopted |
| 7 | Per-bucket threshold | 0.6822 | 0.6837 | −0.0015 | not adopted |
| 8 | OWLv2 only (no YOLO-World) | 0.6350 | 0.6837 | −0.0486 | keep consensus |

Experiment 4 (image tiling) was discarded after repeated negative results. Experiment 7 is the
most instructive one: a per-bucket threshold looked promising during development but lowered the
Kaggle public score (0.6817 → 0.6609), because its calibration depended on the category mix of
the development images.

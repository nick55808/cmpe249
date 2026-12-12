# TeleopQ v7 — matched-N=20 confound-closing controls

Each arm: 20 seeds, Mimic-amplified to ~300 demos, BC-RNN × 4 training seeds × 50 rollouts (horizon 400, eval seed 101, final checkpoint at epoch 2000).

| Arm | Per-seed success (of 50) | Pooled | 95% Wilson CI |
|---|---|---|---|
| random20 | 14 / 28 / 33 / 29 | **52.0%** | [45.1, 58.8] |
| lat20 | 44 / 48 / 26 / 49 | **83.5%** | [77.7, 88.0] |

Bootstrap comparisons (resample 4 training seeds + per-seed rollout binomial noise, 20,000 replicates):

- vl20 (v5, 96%) vs. random20: **+44% [+29, +62], resolved**
- random20 vs. pooled random-N=10 (v4+v5, 80%): −28% [−47, −10], resolved worse (single-draw variance, not a contradiction of the curation result)
- lat20 vs. vl20 (H3): −13% [−34, +3], not resolved
- lat20 vs. random20: +32% [+7, +55], resolved

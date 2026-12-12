# TeleopQ v8 — completing the required baseline set

Each arm: 20 seeds, Mimic-amplified to ~300 demos, BC-RNN × 4 training seeds × 50 rollouts (horizon 400, eval seed 101, final checkpoint at epoch 2000).

| Arm | Per-seed success (of 50) | Pooled | 95% Wilson CI |
|---|---|---|---|
| psd20 | 36 / 16 / 4 / 18 | **37.0%** | [30.6, 43.9] |
| knn20 | 39 / 3 / 46 / 39 | **63.5%** | [56.6, 69.9] |

Bootstrap comparisons (resample 4 training seeds + per-seed rollout binomial noise, 20,000 replicates):

- vl20 vs. psd20: **+59% [+34, +81], resolved**
- vl20 vs. knn20: **+33% [+6, +72], resolved**
- psd20 vs. random20: −15% [−42, +14], not resolved
- knn20 vs. random20: +11% [−28, +44], not resolved
- psd20 vs. lat20: **−47% [−74, −16], resolved**
- knn20 vs. lat20: −20% [−60, +15], not resolved

Full matched-N=20 ranking: vl20 (96%) > lat20 (83.5%) > knn20 (63.5%) > random20 (52%) > psd20 (37%).

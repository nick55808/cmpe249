| Scorer | Spearman rho with yield (out-of-fold for learned) | 95% bootstrap CI |
|---|---|---|
| Learned: Ridge regression | 0.383 | [0.123, 0.576] |
| Learned: Random forest | 0.465 | [0.219, 0.650] |
| Learned: Gradient boosting | 0.489 | [0.249, 0.673] |
| Rule: TeleopQ q = z(V)-z(L)+z(S) | 0.250 | [0.005, 0.470] |
| Rule: z(V)-z(L) | 0.479 | [0.231, 0.668] |
| Rule: Latency alone (-L) | 0.447 | [0.201, 0.640] |
| Rule: Oracle (injected severity) | 0.440 | [0.214, 0.613] |

| Comparison (paired bootstrap) | Difference in rho | 95% CI |
|---|---|---|
| Gradient boosting (learned) - TeleopQ q = z(V)-z(L)+z(S) | +0.239 | [-0.034, +0.491] |
| Gradient boosting (learned) - z(V)-z(L) | +0.010 | [-0.198, +0.208] |
| Gradient boosting (learned) - Latency alone (-L) | +0.042 | [-0.168, +0.234] |

Random-forest feature importance (fit on all 56 seeds): L 0.42, S 0.17, psd_hf 0.10, knn 0.10, V 0.09, frozen_share 0.07, length 0.03, contact_events 0.00

| Injected factor recovered from features | Balanced accuracy, logistic regression | Balanced accuracy, random forest | Chance |
|---|---|---|---|
| Latency level (0/2/5 steps) | 95% | 96% | 33% |
| Occlusion (none/partial/heavy) | 98% | 98% | 33% |
| Jitter (0/5/15 mm) | 32% | 18% | 33% |

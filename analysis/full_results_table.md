# Cross-version results table

Consolidated numbers behind the final report (`report/TeleopQ_Final_Report.pdf`). All Wilson intervals are 95%; all bootstrap comparisons resample the training seeds with replacement and then redraw each resampled seed's rollout count as `Binomial(rollouts_per_seed, observed_rate)`, 20,000 replicates, percentile CI on the difference (see `methodology.md`).

## H1 — seed-level correlation with Mimic yield (v3, n = 56 seeds)

| Signal | ρ | 95% CI |
|---|---|---|
| Composite score q (pre-registered) | 0.25 | [0.00, 0.48] |
| Smoothness S alone | −0.29 | [−0.53, −0.04] |
| −Latency alone | 0.45 | [0.20, 0.65] |
| Visibility V alone | 0.22 | [−0.05, 0.46] |
| Oracle (injected severity) | 0.44 | — |

Key test: ρ(q) − ρ(S) = 0.54, 95% CI [0.24, 0.83] — entirely positive, H1 supported.

## H2 — ten-seed arms (v4; v5 adds the last three rows)

| Arm | Seeds | Pooled success | 95% CI |
|---|---|---|---|
| Random | 10 | 93% | [89, 96] |
| z(V) − z(L) (corrected score) | 10 | 84% | [79, 89] |
| TeleopQ without V | 10 | 72% | [66, 78] |
| Oracle | 10 | 72% | [65, 78] |
| Smoothness S only | 10 | 59% | [52, 66] |
| All 56 seeds | 56 | 52% | [45, 59] |
| TeleopQ q (pre-registered, uncorrected) | 10 | 44% | [37, 51] |
| z(V) − z(L) − z(S) (penalize S, v5) | 10 | 85% | [79, 89] |
| Drop worst 30% by z(V) − z(L), then random (v5) | 10 | 73% | [66, 79] |
| Random draws #2 / #3 (v5) | 10 | 71% / 76% | [64, 77] / [69, 81] |

## H2 — matched-20-seed arms (v5/v7/v8, the confound-closing and baseline-completing controls)

| Arm | Seeds | Pooled success | 95% CI | Per training-seed success rate |
|---|---|---|---|---|
| z(V) − z(L), 20 seeds (vl20) | 20 | 96% | [92, 98] | 100%, 98%, 98%, 88% |
| Latency alone, 20 seeds (lat20) | 20 | 83.5% | [77.7, 88.0] | 88%, 96%, 52%, 98% (44/48/26/49 of 50) |
| kNN typicality (literature baseline), 20 seeds (knn20) | 20 | 63.5% | [56.6, 69.9] | 78%, 6%, 92%, 78% (39/3/46/39 of 50) |
| Random, 20 seeds (random20) | 20 | 52.0% | [45.1, 58.8] | 28%, 56%, 66%, 58% (14/28/33/29 of 50) |
| PSD smoothness (literature baseline), 20 seeds (psd20) | 20 | 37.0% | [30.6, 43.9] | 72%, 32%, 8%, 36% (36/16/4/18 of 50) |

Bootstrap: vl20 vs. random20 **+44% [+29, +62], resolved**. vl20 vs. psd20 **+59% [+34, +81], resolved**. vl20 vs. knn20 **+33% [+6, +72], resolved**. psd20 vs. random20 −15% [−42, +14], not resolved. knn20 vs. random20 +11% [−28, +44], not resolved. psd20 vs. lat20 **−47% [−74, −16], resolved** (lat20 better). knn20 vs. lat20 −20% [−60, +15], not resolved.

Full ranking: **vl20 (96%) > lat20 (83.5%) > knn20 (63.5%) > random20 (52%) > psd20 (37%)**.

## H3 — does visibility add value beyond latency alone?

- N = 10 (v4): q vs. q_noV, −28% [−63, +10], not resolved (confounded by S's wrong-signed contribution).
- N = 20 (v7, cleaner test): lat20 vs. vl20, −13% [−34, +3], not resolved but tighter, point estimate favors visibility.

## Per-factor ablation (v6, 7 single-factor arms, pooled 200/arm)

| Arm | Pooled success | 95% CI | vs. clean |
|---|---|---|---|
| Clean | 53.5% | [46.6, 60.3] | — |
| Latency 100 ms | 75.5% | [69.1, 80.9] | +22% [−3, +44], not resolved |
| Latency 250 ms | 24.5% | [19.1, 30.9] | **−29% [−45, −14], resolved worse** |
| Occlusion, partial | 73.5% | [67.0, 79.1] | +20% [−9, +48], not resolved |
| Occlusion, heavy | 71.5% | [64.9, 77.3] | +18% [+5, +31], resolved better* |
| Jitter, 5 mm | 96.5% | [93.0, 98.3] | +43% [+34, +52], resolved better* |
| Jitter, 15 mm | 97.0% | [93.6, 98.6] | +43.5% [+35, +52], resolved better* |

\* Resolved against BC-RNN training-seed noise only — each arm is one fixed, un-replicated draw of 2–3 demo seeds, so this does not rule out the seed-identity confound. Treat the 250 ms collapse as the solid causal finding; treat the others as "real for this seed draw, not yet shown to generalize."

## Random-selection variance (observed across the project)

| Draw | N | Pooled success |
|---|---|---|
| v4 random (first draw) | 10 | 93% |
| v5 random draw #2 | 10 | 71% |
| v5 random draw #3 | 10 | 76% |
| v7 random20 | 20 | 52% |

Single random draws (three at N=10, one at N=20) range 52%–93%; the three N=10 draws pool to 479/600 = 80% [76, 83] — any single-draw comparison against random should be read with this spread in mind.

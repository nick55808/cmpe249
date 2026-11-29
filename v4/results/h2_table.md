| Curation arm | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Pooled (200 rollouts) | 95% Wilson CI | Seed spread |
|---|---|---|---|---|---|---|---|
| Random 10 | 96% | 94% | 88% | 94% | 186/200 = 93% | [89%, 96%] | 8% |
| All 56 seeds | 30% | 58% | 42% | 78% | 104/200 = 52% | [45%, 59%] | 48% |
| Smoothness S | 28% | 84% | 52% | 72% | 118/200 = 59% | [52%, 66%] | 56% |
| TeleopQ q | 94% | 32% | 8% | 42% | 88/200 = 44% | [37%, 51%] | 86% |
| TeleopQ without V | 80% | 78% | 92% | 40% | 145/200 = 72% | [66%, 78%] | 52% |
| z(V)-z(L) | 90% | 100% | 92% | 56% | 169/200 = 84% | [79%, 89%] | 44% |
| Oracle (injected severity) | 80% | 70% | 40% | 98% | 144/200 = 72% | [65%, 78%] | 58% |

| Comparison | Difference in success rate | 95% bootstrap CI | Verdict |
|---|---|---|---|
| H2: TeleopQ vs random | -49% | [-77%, -15%] | reversed |
| H2: TeleopQ vs no curation | -8% | [-42%, +30%] | not resolved (CI includes 0) |
| H2: TeleopQ vs smoothness | -15% | [-51%, +25%] | not resolved (CI includes 0) |
| H3: adding visibility to TeleopQ | -28% | [-63%, +10%] | not resolved (CI includes 0) |
| post-v3 arm: z(V)-z(L) vs q | +40% | [+3%, +73%] | supported |
| oracle vs TeleopQ | +28% | [-11%, +64%] | not resolved (CI includes 0) |

Mean training-seed spread across arms: 50% (max 86%). Bootstrap resamples training seeds, so seed noise widens the CIs.

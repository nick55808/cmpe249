# TeleopQ v6 — per-factor ablation

Each arm: Mimic 300 demos generated only from the seed demos of one condition; BC-RNN, 4 training seeds × 50 rollouts (horizon 400, eval seed 101, epoch 2000).

| Condition | Factor | Gen yield | Per-seed success | Pooled | 95% Wilson CI | Δ vs clean [95% boot CI] |
|---|---|---|---|---|---|---|
| Clean (no degradation) | - | 72.6% (305/420) | 52 / 52 / 60 / 50 | **53.5%** | [47, 60] | — |
| Latency 100 ms | L | 65.4% (301/460) | 40 / 100 / 90 / 72 | **75.5%** | [69, 81] | +22.0 [-3, +44] |
| Latency 250 ms | L | 26.8% (301/1124) | 4 / 26 / 30 / 38 | **24.5%** | [19, 31] | -29.0 [-45, -14] |
| Occlusion partial | V | 63.2% (302/478) | 44 / 50 / 100 / 100 | **73.5%** | [67, 79] | +20.0 [-9, +48] |
| Occlusion heavy | V | 40.2% (301/748) | 84 / 62 / 74 / 66 | **71.5%** | [65, 77] | +18.0 [+5, +31] |
| Jitter 5 | S | 62.7% (301/480) | 92 / 100 / 94 / 100 | **96.5%** | [93, 98] | +43.0 [+34, +52] |
| Jitter 15 | S | 61.9% (300/485) | 98 / 96 / 98 / 96 | **97.0%** | [94, 99] | +43.5 [+35, +52] |

Severity contrasts (higher vs lower level of the same factor):

- Latency 250 ms vs Latency 100 ms: -51.0 pts [-76, -24]
- Occlusion heavy vs Occlusion partial: -2.0 pts [-30, +27]
- Jitter 15 vs Jitter 5: +0.5 pts [-4, +6]

Generation yield vs policy success across the 7 conditions: Spearman ρ = 0.14, Pearson r = 0.58.

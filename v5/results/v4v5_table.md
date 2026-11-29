| Method | Policies | Per-seed success | Pooled success | 95% Wilson CI |
|---|---|---|---|---|
| z(V)-z(L)-z(S) | 4 | 62% / 86% / 98% / 94% | 170/200 = 85% | [79%, 89%] |
| z(V)-z(L) | 4 | 90% / 100% / 92% / 56% | 169/200 = 84% | [79%, 89%] |
| z(V)-z(L), 20 seeds | 4 | 100% / 98% / 98% / 88% | 192/200 = 96% | [92%, 98%] |
| Random, 3 draws pooled | 12 | 12 policies, range 48%-98% | 479/600 = 80% | [76%, 83%] |
| Random draw #1 (v4) | 4 | 96% / 94% / 88% / 94% | 186/200 = 93% | [89%, 96%] |
| Random draw #2 | 4 | 50% / 90% / 80% / 64% | 142/200 = 71% | [64%, 77%] |
| Random draw #3 | 4 | 48% / 82% / 98% / 74% | 151/200 = 76% | [69%, 81%] |
| Drop bottom 30% by z(V)-z(L), then random | 4 | 76% / 68% / 66% / 82% | 146/200 = 73% | [66%, 79%] |
| q without V: z(S)-z(L) | 4 | 80% / 78% / 92% / 40% | 145/200 = 72% | [66%, 78%] |
| Oracle (injected severity) | 4 | 80% / 70% / 40% / 98% | 144/200 = 72% | [65%, 78%] |
| Smoothness S | 4 | 28% / 84% / 52% / 72% | 118/200 = 59% | [52%, 66%] |
| All 56 seeds | 4 | 30% / 58% / 42% / 78% | 104/200 = 52% | [45%, 59%] |
| TeleopQ q = z(V)-z(L)+z(S) | 4 | 94% / 32% / 8% / 42% | 88/200 = 44% | [37%, 51%] |

| Comparison | Difference | 95% bootstrap CI | Verdict |
|---|---|---|---|
| TeleopQ q vs random (3 draws) | -36% | [-65%, -1%] | B better |
| z(V)-z(L) vs random (3 draws) | +5% | [-16%, +22%] | not resolved (CI includes 0) |
| z(V)-z(L)-z(S) vs random (3 draws) | +5% | [-13%, +21%] | not resolved (CI includes 0) |
| penalizing S vs dropping S | +1% | [-21%, +24%] | not resolved (CI includes 0) |
| z(V)-z(L)-z(S) vs q (sign of S) | +41% | [+4%, +73%] | A better |
| z(V)-z(L) vs q | +40% | [+2%, +73%] | A better |
| z(V)-z(L) 20 seeds vs random (3 draws) | +16% | [+5%, +28%] | A better |
| z(V)-z(L) 20 seeds vs q | +52% | [+18%, +80%] | A better |
| score as filter vs random | -7% | [-20%, +6%] | not resolved (CI includes 0) |
| 20 vs 10 seeds (z(V)-z(L)) | +12% | [-4%, +31%] | not resolved (CI includes 0) |
| H3: adding V to q | -28% | [-62%, +10%] | not resolved (CI includes 0) |
| smoothness vs random | -21% | [-45%, +2%] | not resolved (CI includes 0) |

Random draw-to-draw: 93%, 71%, 76% (spread 22%). A single random draw is not a reliable baseline.

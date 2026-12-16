# TeleopQ v8: completing the required baseline set

**Question:** the project outline's reviewer checklist promises five baselines plus an oracle: random, all-seeds, smoothness (SPARC and the 2026 PSD metric), and the audit paper's kNN scorer. Auditing the experiment log on Dec 12 found that PSD and kNN had only ever been computed as `scores.csv` diagnostics (`psd_hf`, `knn` columns), never selected-on, amplified, trained, or evaluated as their own curation arm. v8 closes that gap.

## Design

- **Arms** (pre-declared in `scripts/tq_v8_select.py` before any run): `psd20` (top-20 seeds by `psd_hf`, the already sign-corrected `-(share of action power above 2 Hz)`, a normalized variant of the 2026 PSD metric (Sojib & Begum, arXiv:2605.01544), not the authors' code) and `knn20` (top-20 by `knn`, the already sign-corrected `-(mean distance to 3 nearest seeds' object-relative right-hand trajectories)`, following the audit paper's state-trajectory kNN scorer (Bedi, arXiv:2606.05588), not the author's code).
- **Pool:** the same 56-seed pool (`v3/results/scores.csv`). Verified locally before deploying: `psd20` spans all three latency levels (L0/L2/L5), confirming it measures something different from `lat20`; `knn20` skews toward L0/L2.
- **Pipeline:** identical to v4–v7. Mimic gen yield: psd20 300/733 (40.9%), knn20 300/547 (54.8%).
- **Compute:** AWS `i-09e59233b3b5bede8`, same instance/container as v4–v7. Ran 2026-12-12 09:47:45–14:31:16 UTC (≈4h44m).

## Results (4 training seeds × 50 rollouts = 200 rollouts per arm)

| Arm | Per-seed success (of 50) | Pooled | 95% Wilson CI |
|---|---|---|---|
| psd20 | 36, 16, 4, 18 | **37.0%** | [30.6, 43.9] |
| knn20 | 39, 3, 46, 39 | **63.5%** | [56.6, 69.9] |

Bootstrap comparisons (resample 4 training seeds + per-seed rollout binomial noise, 20,000 replicates):

- **vl20 (ours, 96%) vs. psd20: +59% [+34, +81], resolved**, ours is better.
- **vl20 (ours, 96%) vs. knn20: +33% [+6, +72], resolved**, ours is better.
- psd20 vs. random20: −15% [−42, +14], not resolved (psd20's point estimate is actually below random).
- knn20 vs. random20: +11% [−28, +44], not resolved.
- **psd20 vs. lat20: −47% [−74, −16], resolved**, lat20 is better.
- knn20 vs. lat20: −20% [−60, +15], not resolved.

Full ranking across every matched-N=20 arm run in this project: **vl20 (96%) > lat20 (83.5%) > knn20 (63.5%) > random20 (52%) > psd20 (37%).**

## Findings

1. Both required literature baselines are resolved worse than TeleopQ's own composite score. This is the strongest evidence the project has for its novelty claim.
2. psd20 is the *lowest*-scoring arm run in this project, including below random selection. This is consistent with (not contradictory to) the H1 finding (v3) that smoothness-type signals correlate negatively with training value here: PSD is a smoothness proxy by construction, and the same survivor-bias mechanism that broke SPARC and the original q score appears to break it too.
3. knn20 is the stronger of the two literature baselines and the strongest baseline the project did not design itself, but it is still clearly behind the composite score.
4. **This closes the baseline-completion gap found Dec 12.** Every baseline named in the project outline's reviewer checklist has now been run as a trained-and-evaluated curation arm.

## Files

- `scripts/tq_v8_select.py`: arm pre-declaration (below), verified against the real `tq_pool_scores.py` source before deploying.
- `results/v8_table.md`, `results/eval.csv`: summary and the real per-seed results pulled directly off the instance disk.
- **Run drivers:** the generation/training/evaluation shell drivers for v8 were adapted from `v5/scripts/run_v5_*.sh` and `start_v5.sh` (same Mimic, BC-RNN and evaluation settings; only the arm names and output folder changed) and deployed directly to the instance; they are not in the run archive. What they executed is recorded step by step in `logs/progress.txt` and the per-step logs.
- **Raw evidence:** unedited run logs (gen/merge/train/eval logs, driver logs, `progress.txt`) are in `logs/`, with a SHA-256 manifest `logs/files.sha256`; archive hashes and a claim-to-log index are in `PROOF.md`.

```python
# scripts/tq_v8_select.py, pre-declared Dec 12, 2026, before any v8 run
"""TeleopQ v8 step 1: seed selection for the two baselines promised in the project outline but never
run as full curation arms (pre-declared Dec 12, 2026, before any v8 run).
Usage: tq_v8_select.py scores.csv arms_v8.json"""
import sys, csv, json
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1]))); ids = [r["seed_id"] for r in rows]
col = lambda k: np.array([float(r[k]) for r in rows])
def top(s, k):
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))[:k]]
arms = {
  "psd20": top(col("psd_hf"), 20),
  "knn20": top(col("knn"), 20),
}
json.dump(arms, open(sys.argv[2], "w"), indent=1)
for a, v in arms.items(): print(a, len(v), ",".join(v))
```

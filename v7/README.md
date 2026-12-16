# TeleopQ v7: matched-N=20 confound-closing controls

**Question:** v5's headline result (z(V) − z(L), 20 seeds = 96%) was compared against random draws of only 10 demos each (v4) — so "better curation" was confounded with "more training data." Does curation still beat random selection when the sample size is held fixed at 20 seeds? And does visibility add value on top of latency alone, tested cleanly at that same size?

*Note: this was originally planned on Dec 7 under the name "v6." An unrelated per-factor ablation that a teammate had already run and not logged turned out to occupy that name (see this repo's `v6/`), so this work was renamed v7 once that was discovered on Dec 8.*

## Design

- **Arms** (pre-declared in `scripts/tq_v7_select.py` before any run): `random20` (20 seeds via `numpy.random.default_rng(2030)`, the matched-size random control) and `lat20` (top-20 seeds by `z(-L)` alone — latency only, no visibility, no smoothness).
- **Pool:** the same 56-seed pool used throughout (`v3/results/scores.csv`).
- **Pipeline:** identical to v4/v5/v6 — Mimic-generate ~300 demos/arm, BC-RNN × 4 training seeds × 2000 epochs, 50 rollouts/seed (horizon 400, eval seed 101, final checkpoint).
- **Compute:** AWS `i-09e59233b3b5bede8` (g6e.2xlarge, L40S), same instance and `tq` container reused from v4–v6 (restarted after being stopped since v6 finished). Ran 2026-12-08 02:07:40–06:44:34 UTC (≈4h37m for both arms). Per `logs/progress.txt`: Mimic generation 18 min (random20, 300/561 attempts) and 43 min (lat20, 300/505); training and evaluation were pipelined (random20 was evaluated while lat20 trained), so only the end-to-end time is a clean per-arm cost (≈2.3 h/arm). On-demand price of g6e.2xlarge in us-east-2 at the time: $2.24/h.

## Results (4 training seeds × 50 rollouts = 200 rollouts per arm)

| Arm | Per-seed success (of 50) | Pooled | 95% Wilson CI |
|---|---|---|---|
| random20 | 14, 28, 33, 29 | **52.0%** | [45.1, 58.8] |
| lat20 | 44, 48, 26, 49 | **83.5%** | [77.7, 88.0] |

Bootstrap comparisons (resample the 4 training seeds + per-seed rollout binomial noise, 20,000 replicates):

- **vl20 (v5's z(V) − z(L), 20 seeds, 96%) vs. random20: +44% [+29, +62], resolved.** This is the headline result — curation beats random selection at an equal sample size, closing the seed-count confound flagged Dec 7.
- random20 vs. the earlier pooled random-N=10 baseline (80%, v4+v5's three draws): −28% [−47, −10], resolved worse — consistent with random selection being high-variance (see `analysis/full_results_table.md`), not evidence that more random data hurts; this is one new draw against the average of three older ones.
- **lat20 vs. vl20 (H3 test — does visibility add value beyond latency alone?): −13% [−34, +3], not resolved**, but far tighter than the earlier N=10 test ([−63, +10]) and the point estimate favors visibility adding value.
- lat20 vs. random20 (matched N=20): +32% [+7, +55], resolved — latency-only curation also clearly beats random.

## Findings

1. The seed-count confound in the original v5 comparison is closed: curation beats random selection even when both use 20 seeds, not just more seeds.
2. H3 (visibility's independent contribution) remains suggestive, not confirmed — the interval is much tighter than before but still touches zero.
3. random20 landing below the older pooled random baseline is a reminder that single random draws are noisy (v4's original random-10 draw at 93% was itself a lucky outlier); it does not contradict the curation result above.

## Files

- `scripts/tq_v7_select.py`: arm pre-declaration (below).
- `results/v7_table.md`, `results/eval.csv`: summary and per-seed results tables (above).
- **Run drivers:** the generation/training/evaluation shell drivers for v7 were adapted from `v5/scripts/run_v5_*.sh` and `start_v5.sh` (same Mimic, BC-RNN and evaluation settings; only the arm names and output folder changed) and deployed directly to the instance; they are not in the run archive. What they executed is recorded step by step in `logs/progress.txt` and the per-step logs.
- **Raw evidence:** unedited run logs (gen/merge/train/eval logs, driver logs, `progress.txt`) are in `logs/`, with a SHA-256 manifest `logs/files.sha256`; archive hashes and a claim-to-log index are in `PROOF.md`.

```python
# scripts/tq_v7_select.py — pre-declared Dec 8, 2026, before any v7 run
"""TeleopQ v7 step 1: seed selection for the two confound-closing controls planned Dec 7
(random, matched-size; latency alone, no V, no S). Usage: tq_v7_select.py scores.csv arms_v7.json"""
import sys, csv, json
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1]))); ids = [r["seed_id"] for r in rows]
col = lambda k: np.array([float(r[k]) for r in rows])

rng = np.random.default_rng(2030)  # first unused seed in the house sequence (2026=v4, 2027-2029=v5)
random20 = list(rng.choice(ids, size=20, replace=False))

def top(s, k):
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))[:k]]
lat20 = top(-col("L"), 20)  # top-20 by z(-L) alone

arms = {"random20": random20, "lat20": lat20}
json.dump(arms, open(sys.argv[2], "w"), indent=1)
for a, v in arms.items(): print(a, len(v), ",".join(v))
```

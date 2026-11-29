# TeleopQ v5 — Follow-ups: random baseline, sign of smoothness, filter, larger set

**Questions after v4:** was v4's random result (93%) typical? Does penalizing smoothness help? Does the score work as a
filter? Does selecting more seeds help?

**Answer:** **selecting 20 seeds by z(V) − z(L) gives 96% policy success**, the best of all 12 methods, and beats random
selection (80% pooled over 3 draws) by **+16 points, 95% CI [+5, +28]**. v4's random draw was lucky: two more draws
gave 71% and 76%. Penalizing smoothness (85%) works about as well as dropping it (84%); using the score only as a filter
(73%) does not help.

**Status:** complete (Nov 28, 2026, AWS g6e.2xlarge, NVIDIA L40S, 09:31–21:02 UTC). 5 arms × 4 training seeds × 50
test runs = 20 policies, 1,000 rollouts.

## Design (fixed before any v5 run)

| Arm | Seeds (same 56-seed v3 pool) | Question |
|---|---|---|
| `random2` | 10 at random, `default_rng(2027)` | is v4's random (rng 2026) typical? |
| `random3` | 10 at random, `default_rng(2028)` | same |
| `vlS` | top 10 by z(V) − z(L) − z(S) | does penalizing "too smooth" help? |
| `filt30` | drop the bottom 30% by z(V) − z(L) (keep 39), then 10 at random, `default_rng(2029)` | score as a filter |
| `vl20` | top 20 by z(V) − z(L) | does a larger curated set help? |

Code: `scripts/tq_v5_select.py`; seed lists: `results/arms_v5.json`. Seed merging and training reuse v4's `tq_merge.py` and `tq_train.py` ([`../v4/scripts/`](../v4/scripts/)). Everything else is identical to v4 (300 Mimic demos,
BC-RNN 2,000 epochs, training seeds 1–4, 50 rollouts, horizon 400, eval seed 101, final checkpoint).

## Results

### Demo generation (Mimic yield)

| Arm | random2 | random3 | vlS | filt30 | vl20 |
|---|---|---|---|---|---|
| Successful / attempts | 300/625 | 300/515 | 300/386 | 300/547 | 300/459 |
| Yield | 48.0% | 58.3% | **77.7%** | 54.8% | 65.4% |

### Policy success, v4 + v5 together

![policy success by method](results/v4v5_success_by_method.png)

| Method | Policies | Per training seed | Pooled | 95% Wilson CI |
|---|---|---|---|---|
| **z(V) − z(L), 20 seeds (v5)** | 4 | 100 / 98 / 98 / 88% | **96%** | [92, 98] |
| z(V) − z(L) − z(S) (v5) | 4 | 62 / 86 / 98 / 94% | 85% | [79, 89] |
| z(V) − z(L), 10 seeds (v4) | 4 | 90 / 100 / 92 / 56% | 84% | [79, 89] |
| **Random, 3 draws pooled** | 12 | 48–98% | **80%** | [76, 83] |
| Random draw #1 (v4) | 4 | 96 / 94 / 88 / 94% | 93% | [89, 96] |
| Random draw #2 (v5) | 4 | 50 / 90 / 80 / 64% | 71% | [64, 77] |
| Random draw #3 (v5) | 4 | 48 / 82 / 98 / 74% | 76% | [69, 81] |
| Drop bottom 30%, then random (v5) | 4 | 76 / 68 / 66 / 82% | 73% | [66, 79] |
| TeleopQ q (v4) | 4 | 94 / 32 / 8 / 42% | 44% | [37, 51] |

Full table (13 rows, incl. v4's other arms): `results/v4v5_table.md`.

### Comparisons (bootstrap over training seeds, then rollouts; `scripts/tq_v5_analysis.py`)

| Comparison | Difference | 95% CI | Verdict |
|---|---|---|---|
| **z(V) − z(L) 20 seeds vs random (3 draws)** | **+16** | **[+5, +28]** | **better** |
| z(V) − z(L) 20 seeds vs q | +52 | [+18, +80] | better |
| z(V) − z(L) − z(S) vs q | +41 | [+4, +73] | better |
| z(V) − z(L) vs q | +40 | [+2, +73] | better |
| q vs random (3 draws) | −36 | [−65, −1] | worse |
| z(V) − z(L) 10 seeds vs random (3 draws) | +5 | [−16, +22] | not resolved |
| z(V) − z(L) − z(S) vs random (3 draws) | +5 | [−13, +21] | not resolved |
| penalizing S vs dropping S | +1 | [−21, +24] | not resolved |
| score as filter vs random | −7 | [−20, +6] | not resolved |
| 20 vs 10 seeds | +12 | [−4, +31] | not resolved |
| H3: adding V to q | −28 | [−62, +10] | not resolved |

## Findings

1. **A single random draw is not a reliable baseline.** Three draws gave 93%, 71% and 76% (22-point spread).
2. **Visibility + latency selection beats random once enough seeds are selected** (20 seeds: +16 points).
3. **Smoothness should not be rewarded.** Rewarding it (q) is worst; dropping it or penalizing it are equally good.
4. **The score does not help as a filter.** Dropping the worst 30% then picking at random matched plain random.

Caveat: `vl20` was declared after v4 (as a follow-up), not in the original plan; its seed list was fixed in code before
v5 ran.

## Problems during the run (logged)

- One test run (`filt30` seed 4) froze at start-up for 2 h 12 min (0% CPU). Killed and rerun; the test script now has
  a 40-minute timeout with 3 retries. Frozen log: `logs/discarded/eval_filt30_s4_hung_1828.log`.
- Generation had a built-in hang guard from the start (no hangs occurred). The machine stopped itself after the run.

## Files

| Path | Contents |
|---|---|
| `scripts/` | selection, generation, training, evaluation drivers, combined v4+v5 analysis |
| `results/` | `eval.csv` (20 policies), `arms_v5.json`, `v4v5_table.md`, `v4v5_results.json`, `v4v5_success_by_method.png` |
| `logs/progress.txt` | timeline of the run (UTC) |
| `logs/gen/`, `logs/merge/`, `logs/train/` (gzip), `logs/eval/` | one log per arm / policy, unedited |
| `logs/policies/<arm>_s<seed>/` | robomimic `config.json` + `normalization_params.txt` per policy |
| `logs/checkpoints_final.sha256`, `logs/checkpoints_all.sha256`, `logs/datasets.sha256` | SHA-256 from the GPU machine |
| `logs/files.sha256` | SHA-256 of every file in `logs/` |
| `PROOF.md` | claim → evidence index |

Large files are in the project's S3 bucket: `v5/v5_results.tgz` (logs + 20 final checkpoints), `v5/v5_datasets.tgz`,
`v5/v5_ckpt_all.tar` (every checkpoint). Ask Sai for access.

# TeleopQ v4 — Curation arms and policy success (H2, H3)

**Question (H2):** if seeds are selected by the TeleopQ score before Isaac Lab Mimic amplifies them, does the trained
policy succeed more often? **(H3):** does the visibility term add value?

**Answer:** **no for the pre-declared score q.** Policies trained from q's 10 seeds succeeded **44%** of the time, below
every other arm. The cause is the smoothness term (v3 already showed it ranks seeds backwards): the pre-declared
variant without it, **z(V) − z(L), reached 84%**, +40 points over q (95% CI [+3, +73]). H3 is not resolved.
v4's single random draw scored 93%; v5 shows that was a lucky draw (see [`../v5/`](../v5/)).

**Status:** complete (Nov 24–25, 2026, AWS g6e.2xlarge, NVIDIA L40S). 7 arms × 4 training seeds × 50 test runs = 28
policies, 1,400 rollouts.

## Design (fixed before any v4 run)

| Arm | Seeds (from the 56-seed v3 pool) | Why |
|---|---|---|
| `q` | top 10 by q = z(V) − z(L) + z(S) | the TeleopQ score as proposed |
| `smooth` | top 10 by smoothness S (SPARC) | common "quality" heuristic |
| `random` | 10 at random, `numpy.default_rng(2026)` | baseline |
| `all` | all 56 | no curation |
| `q_noV` | top 10 by z(S) − z(L) | H3: q without visibility |
| `vl` | top 10 by z(V) − z(L) | declared Nov 23, after v3 showed S has the wrong sign, before any v4 run |
| `oracle` | top 10 by the injected severity (−(z(lat)+z(occ)+z(jit))) | upper reference |

Selection code: `scripts/tq_v4_select.py`; the selected seed lists: `logs/arms.json`. Ties broken by seed id.

Per arm: merge its seeds → **Isaac Lab Mimic generates 300 demos** (20 envs, same settings as v1) → **BC-RNN,
2,000 epochs** (robomimic config of v1; `scripts/tq_train.py` = Isaac Lab's `train.py` plus one line that sets the
training seed from `TQ_SEED`) → **50 closed-loop rollouts**, horizon 400, eval seed 101, final checkpoint
(`model_epoch_2000.pth`). Training seeds 1–2 were run first; seeds 3–4 were added for **every** arm after seeds 1–2
showed up to a 62-point spread between seeds.

## Results

### Demo generation (Mimic yield)

| Arm | q | smooth | random | all | q_noV | vl | oracle |
|---|---|---|---|---|---|---|---|
| Successful / attempts | 301/563 | 300/890 | 300/486 | 300/635 | 300/588 | 301/439 | 302/463 |
| Yield | 53.5% | **33.7%** | 61.7% | 47.2% | 51.0% | **68.6%** | 65.2% |

### Policy success (H2)

| Arm | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Pooled (200 rollouts) | 95% Wilson CI |
|---|---|---|---|---|---|---|
| random (1 draw) | 96% | 94% | 88% | 94% | 93% | [89, 96] |
| **vl = z(V) − z(L)** | 90% | 100% | 92% | 56% | **84%** | [79, 89] |
| q_noV | 80% | 78% | 92% | 40% | 72% | [66, 78] |
| oracle | 80% | 70% | 40% | 98% | 72% | [65, 78] |
| smooth | 28% | 84% | 52% | 72% | 59% | [52, 66] |
| all | 30% | 58% | 42% | 78% | 52% | [45, 59] |
| **q** | 94% | 32% | 8% | 42% | **44%** | [37, 51] |

![policy success by arm](results/h2_success_by_arm.png)

Comparisons (bootstrap over training seeds, then rollouts; 10,000 samples; `scripts/tq_v4_h2.py`):

| Comparison | Difference | 95% CI | Verdict |
|---|---|---|---|
| q vs random (1 draw) | −49 | [−77, −15] | q worse |
| q vs all | −8 | [−42, +30] | not resolved |
| q vs smooth | −15 | [−51, +25] | not resolved |
| H3: q vs q_noV | −28 | [−63, +10] | not resolved |
| vl vs q | +40 | [+3, +73] | vl better |

## Findings

1. **H2 fails for q.** The proposed score picks seeds that train the worst policies of all seven arms.
2. **Smoothness is the culprit.** Under latency, only slow, cautious attempts succeed and become seeds, so smooth seeds
   look good but teach poorly. Removing S (vl) recovers +40 points.
3. **Demo yield ≠ policy quality.** Smoothness had the lowest yield (33.7%) but not the worst policies; q had a
   middling yield (53.5%) but the worst policies.
4. **Training-seed variance is large** (q: 8–94% on the same data). Two seeds were not enough; four were run.
5. The single random draw (93%) looked best; v5 tested whether that was luck. It was.

## Problems during the run (all logged)

- Seeds 1–2 of `q` crashed into each other: both runs normalized actions into the same file. Fixed by giving each run
  its own dataset copy; q retrained cleanly. First attempts: `logs/discarded/train_q_s{1,2}.log.gz`.
- The `q_noV` generation froze at start-up (0% CPU for 57 min). Restarted; a 20-min watchdog
  (`scripts/gen_watchdog.sh`) was added. Frozen log: `logs/discarded/gen_q_noV_hung.log`.
- The seeds 3–4 test driver did not launch at first; started 2.4 h later. No results lost.

## Files

| Path | Contents |
|---|---|
| `scripts/` | selection, merge, generation, training (`tq_train.py`), evaluation, watchdog, analysis |
| `results/` | `eval.csv` (28 policies), `h2_table.md`, `h2_results.json`, `h2_success_by_arm.png` |
| `logs/progress.txt` | timeline of the whole run (UTC) |
| `logs/arms.json` | the 10 (or 56) seed ids of every arm |
| `logs/gen/`, `logs/merge/` | Mimic generation and seed-merge log per arm |
| `logs/train/` | BC training log per policy (gzip, unedited) |
| `logs/eval/` | 50-rollout test log per policy; last lines give "Successful trials: k, out of 50" |
| `logs/policies/<arm>_s<seed>/` | robomimic `config.json` + `normalization_params.txt` per policy |
| `logs/checkpoints.sha256`, `logs/datasets.sha256` | SHA-256 recorded on the GPU machine for the 28 final checkpoints and the generated datasets |
| `logs/files.sha256` | SHA-256 of every file in `logs/` |
| `PROOF.md` | claim → evidence index |

Checkpoints (`.pth`) and datasets (`.hdf5`) are not in git (see `.gitignore`); they are archived in the project's S3
bucket (`v4/v4_results.tgz`, `v4/v4b_results.tgz`, `v4/v4_datasets.tgz`, `v4/v4_ckpt_s12.tar`, `v4/v4_ckpt_s34.tar`)
and identified by the hashes above. Ask Sai for access.

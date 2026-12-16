# TeleopQ: Perception-Aware Seed Curation for Humanoid Imitation Learning
Sai Teja Nomula, Nicholas Bao, Baron Cai. CMPE 249 (Research Track), Fall 2026, San José State University

| | |
|---|---|
| **Final report (PDF)** | [`report/TeleopQ_Final_Report.pdf`](report/TeleopQ_Final_Report.pdf) (IEEE conference format; LaTeX source in `report/`) |
| **Video demo (2 min)** | [Google Drive](https://drive.google.com/file/d/1o8d2guTAbLzAA_y2e790sr_4eawrTR5g/view?usp=sharing) |
| **Datasets and checkpoints** | [Shared drive, about 22 GB](https://drive.google.com/drive/folders/1ucy_uGty56GHwQ8u_r0XXhxl5-Y6ZhW2) (see [below](#datasets-and-checkpoints)) |

## Summary of results (all experiments v1–v8 complete)

**Result:** selecting 20 seed demonstrations by visibility and latency, z(V) − z(L), before Isaac Lab Mimic amplifies them
gives a **96% policy success rate**. At matched sample size (20 seeds), this beats a dedicated random-selection control
by **+44 points, 95% CI [+29, +62]** (v7), closing the seed-count confound in the earlier +16-point estimate against
pooled smaller random draws. The originally proposed score q = z(V) − z(L) + z(S) failed (44%), because action smoothness
ranks teleoperated demos backwards: under latency only slow, cautious attempts succeed.

The per-factor ablation (v6) shows that **high latency (250 ms) is the one teleop degradation that hurts the trained policy**
(24.5% vs 53.5% clean, −29 points [−45, −14]). Heavy occlusion mainly wastes generation compute (Mimic yield 40% vs 73%), and
the jitter arms did not lose policy success (each arm used one fixed draw of 2–3 seeds, so this may be a seed-draw effect). A learned scorer (gradient boosting, ρ = 0.49) performs about on par with the simple
rule z(V) − z(L) (ρ = 0.48), both well above the original q (ρ = 0.25).

v8 completes the full baseline set required by the project outline: the 2026 PSD-based smoothness metric and the audit
paper's kNN typicality scorer, both run as full matched-N=20 curation arms for the first time (previously only computed as
`scores.csv` diagnostics). Both underperform the project's own score. PSD scores lowest of every N=20 arm (37.0%), even
below random, a second confirmation (after v3's own smoothness result) that smoothness-type signals rank seeds backwards
here; the kNN scorer does better (63.5%) but is still resolved worse than z(V) − z(L) (+33 points [+6, +72]).

| Version | What it tested | Key result | Folder |
|---|---|---|---|
| v1 | Baseline: Isaac Lab Mimic → robomimic BC-RNN on the Fourier GR-1 pick-and-place task | 300/388 demos (77.3%); policy **48/50 = 96%** | [`v1/`](v1/) |
| v2 | Scripted operator with latency and jitter injectors | 250 ms latency drops demo yield to 25.6%; jitter barely matters | [`v2/`](v2/) |
| v3 | Occlusion injector, 56-seed pool, TeleopQ score vs per-seed yield (H1) | **H1 supported**: ρ(q) − ρ(S) = 0.54 [0.24, 0.83]; smoothness ρ = −0.29 | [`v3/`](v3/) |
| v4 | 7 seed-selection arms × 4 training seeds × 50 rollouts (H2, H3) | q = **44%**; z(V) − z(L) = 84% (+40 vs q); H3 not resolved | [`v4/`](v4/) |
| v5 | 3 random draws, z(V) − z(L) − z(S), score as filter, 20-seed selection | z(V) − z(L), 20 seeds = **96%**, +16 [+5, +28] vs pooled random | [`v5/`](v5/) |
| v6 | Per-factor ablation: 7 single-condition arms (clean, latency 100/250 ms, occlusion partial/heavy, jitter 5/15) × 4 seeds × 50 rollouts; learned scorer | lat250 = **24.5%** vs clean 53.5% (−29 [−45, −14]); occlusion costs yield, not policy; jitter arms ≈ 97% (seed-draw caveat); learned ≈ rule | [`v6/`](v6/) |
| v7 | Matched-N=20 confound-closing controls: `random20`, `lat20` (latency alone) | **H2 resolved at matched N**: vl20 vs random20 +44 [+29, +62]; lat20 = 83.5% (H3 test vs vl20: −13 [−34, +3], not resolved) | [`v7/`](v7/) |
| v8 | Completes the required baseline set: `psd20` (2026 PSD metric), `knn20` (audit paper's kNN scorer), matched N=20 | psd20 = **37.0%** (lowest of all N=20 arms); knn20 = **63.5%**; both resolved worse than vl20 | [`v8/`](v8/) |

Every number in v1–v8 links to unedited logs and SHA-256 checksums in each folder's `PROOF.md` (for v7/v8 the
checkpoints were not part of the archived results, so those folders have log and archive hashes but no checkpoint manifest). Compute: NVIDIA
Brev L40S (v1–v3) and AWS g6e.2xlarge L40S (v4–v8); Isaac Sim 6.0.1, Isaac Lab 3.0.0-beta2-post1, robomimic 0.4.0. Large
files (datasets, checkpoints) are archived outside git and identified by hash; see [Datasets and checkpoints](#datasets-and-checkpoints). Architecture and workflow:
[`docs/TeleopQ_Architecture_Workflow.pdf`](docs/TeleopQ_Architecture_Workflow.pdf). Final report: [`report/TeleopQ_Final_Report.pdf`](report/TeleopQ_Final_Report.pdf).

**Limitations:** one task, simulation only, a scripted operator, one 56-seed pool, final checkpoints only, and H3 (does visibility add value beyond latency?) is still unresolved (−13 points [−34, +3]). In v6, each
condition uses its own recorded seed demos, so only large effects (250 ms latency) can be attributed to the factor itself.
v7's single `random20` draw and v6's single-draw-per-arm design mean neither fully rules out a seed-identity confound on
top of the training-seed bootstrap (see `analysis/methodology.md`). Not delivered from the original proposal: the real-time
ROS 2 monitor, camera noise (jitter was studied instead), and the stretch factors (resolution, depth, operator mistakes).

## Claim

A score of what the teleoperator could perceive while recording a seed demonstration (object visibility around contact, V, and the delay of the operator's video feed, L), computed from the seed and its teleoperation log alone, ranks seeds by downstream training value better than smoothness, and curating by it before Isaac Lab Mimic amplification gives a better policy than random selection or published curation signals at the same number of seeds. The pre-registered version of the score also included smoothness S; that version failed (see Summary), and the final method is z(V) − z(L).

## Track

**Research** (primary), a falsifiable experiment on which seed demonstrations are worth amplifying, not a system build. Closest to the course's "VLA robotics" example direction, reframed from "fine-tune a policy for capability" to "diagnose what makes that policy's training data good." Secondary touch: Safety and evaluation (the score is a data-quality monitor for a teleoperation pipeline).

## Core question

Does a perception-based score predict seed demonstration value (H1), does curating by it improve closed-loop policy success at a fixed data budget (H2), and does visibility contribute independently of latency alone (H3)?

## Method summary

- **Simulator:** Isaac Sim 6.0.1 + Isaac Lab 3.0.0-beta2-post1, GR-1 humanoid pick-and-place task, Isaac Lab Mimic for demonstration amplification, BC-RNN (robomimic 0.4.0) for policy training.
- **Degradation method:** injected into the scripted teleoperator's *perception* during collection, not into recorded trajectories: latency delays the video frame the operator acts on (0/100/250 ms), jitter adds Gaussian noise (5/15 mm) to the hand position it sees, and occlusion freezes its view with a probability set by how much of the object is visible. The operator corrects errors with gain K = 0.2 (see `operator/`). Only three factors are used (latency, occlusion, jitter), not the original proposal's six; see `NOVELTY_AUDIT.md` for why.
- **Score:** pre-registered q = z(V) − z(L) + z(S); the corrected score z(V) − z(L) was declared before v4 after v3 showed S has the wrong sign (survivor bias), and is the method reported (see `score/`).
- **Baselines (all run as trained-and-evaluated arms):** random selection, all seeds, smoothness (SPARC), a PSD-based smoothness score (our normalized variant of Sojib & Begum, 2026), a state-trajectory kNN typicality score (following Bedi, 2026), and an oracle from the injected degradation levels.
- **Evaluation:** each arm amplifies its seeds to about 300 Mimic demos and trains 4 BC-RNN policies (2000 epochs), each evaluated on 50 rollouts; Wilson 95% intervals on pooled success and a two-stage bootstrap (20,000 replicates) for differences between arms.

## Repository layout

- `v1/` … `v8/`, per-version scripts, logs, results, and a version-local README and `PROOF.md` (claim-to-log index). Branches `v1`–`v5` mark where those versions first landed.
- `operator/`, the operator-side perception-injection method (latency/jitter/occlusion), canonical implementation and description.
- `score/`, the V/L/S/q score definition and computation.
- `experiments/`, the pre-declared seed-selection scripts for every curation arm (v4–v8), one entry per arm set.
- `analysis/`, the full cross-version results table and the bootstrap/Wilson-CI methodology used throughout.
- `report/`, the final report (PDF, LaTeX source, IEEE template class).
- `docs/`, architecture/workflow diagram export.
- `COMMAND_LOG.md`, job IDs, instance IDs, and the exact commands behind every run, from v1 onward.
- `NOVELTY_AUDIT.md`, `LITERATURE_SURVEY.md`, kept current against the literature as the project's own baselines (CUPID, DemInf, the June 2026 audit paper, MoMaGen, the 2026 PSD metric) were identified.

## Project documents

- Architecture & workflow: [`docs/TeleopQ_Architecture_Workflow.pdf`](docs/TeleopQ_Architecture_Workflow.pdf)
- Final report: [`report/TeleopQ_Final_Report.pdf`](report/TeleopQ_Final_Report.pdf) (LaTeX source: `report/TeleopQ_Final_Report.tex`)
- Video demo: [Google Drive](https://drive.google.com/file/d/1o8d2guTAbLzAA_y2e790sr_4eawrTR5g/view?usp=sharing)

## Datasets and checkpoints

All generated datasets, run archives and model checkpoints (about 22 GB) are in the team's Google shared drive:
[CMPE 249 Project / Datasets](https://drive.google.com/drive/folders/1ucy_uGty56GHwQ8u_r0XXhxl5-Y6ZhW2)
(shared with the team and the course instructor; ask a team member for access).

| Drive folder | Contents |
|---|---|
| `v1-v3` | Brev-era archives: v1 baseline, v2 operator tests, v3 seed pool and per-seed yields (`brev_all.tgz`, `brev_datasets.tgz`, `brev_extras.tgz`) |
| `v4`, `v5`, `v6` | `*_datasets.tgz` (Isaac Lab Mimic HDF5), `*_results.tgz` (logs, eval), `*_ckpt*.tar` (all BC-RNN checkpoints) |
| `v7`, `v8` | `*_datasets.tgz`, `*_results.tgz` (checkpoints were not archived for these two runs) |

`README.txt` in that folder describes each file, and `MD5SUMS.txt` lets you verify a download (`md5sum -c MD5SUMS.txt`).
Each version's `PROOF.md` in this repository lists the SHA-256 of its archives.

## Reproduction

**Environment.** NVIDIA container `nvcr.io/nvidia/isaac-lab:3.0.0-beta2-post1` (Isaac Sim 6.0.1, Isaac Lab 3.0.0-beta2, Isaac Lab Mimic, robomimic 0.4.0, PyTorch 2.10 + CUDA 12.8) on one NVIDIA L40S (46 GB). A full GPU/driver/package snapshot is in `v1/logs/environment.txt`. Run one simulator at a time.

**Pipeline** (inside the container; paths as used on the run machine):

1. Seed pool with operator-side degradation: `v3/scripts/run_v3_pool.sh` (runs `v3/scripts/tq_generate.py` over the 27-condition grid).
2. Seed scores V, L, S, PSD, kNN, oracle: `python v3/scripts/tq_pool_scores.py` → `scores.csv` (copy in `v3/results/`).
3. H1, per-seed Mimic yield and correlations: `v3/scripts/run_v3_yield.sh <lane> <n_lanes>`, then `v3/scripts/tq_h1.py`.
4. Curation arms: `python vN/scripts/tq_vN_select.py scores.csv arms_vN.json` (N = 4…8; fixed RNG seeds, written before each run).
5. Generate, train, evaluate each arm: `v5/scripts/start_v5.sh` launches `run_v5_gen.sh` (Mimic, 300 demos), `run_v5_train.sh` (BC-RNN via `v4/scripts/tq_train.py`, training seeds 1–4) and `run_v5_eval.sh` (50 rollouts per policy). v4 and v6–v8 use the same drivers with their own arm lists.
6. Statistics: `python v5/scripts/tq_v5_analysis.py v4/results/eval.csv v5/results/eval.csv out/` and `python v6/scripts/tq_v6_analysis.py v6/results/eval.csv out/` (Wilson intervals, two-stage bootstrap).


Each version's `README.md` (under `vN/`) gives that version's exact commands and settings. v7 and v8 reused the v5 run drivers (`v5/scripts/`) with new arm lists; their selection scripts and full run logs are in `v7/` and `v8/`. The analysis tables can be regenerated from each folder's `eval.csv` (e.g. `python v6/scripts/tq_v6_analysis.py v6/results/eval.csv out/`). `COMMAND_LOG.md` has the full job/instance history.

## Original proposal abstract (kept for reference)

*The project was substantially narrowed and reframed from this Sep 22 proposal; see `NOVELTY_AUDIT.md` for the full reasoning. Kept here unchanged for reference, per the team's existing convention.*

Humanoid robots are increasingly trained via imitation learning on teleoperated demonstrations, and recent work confirms that demonstration *quality*, not just task success, is a major bottleneck: novice operators produce jerky, inconsistent, or otherwise flawed demonstrations that still "succeed" but poison downstream policy learning. The closest existing system for this problem (DQAF, 2026) scores real operator sessions holistically after the fact, but because real sessions confound many issues at once and have no ground-truth label for *why* a given demonstration is bad, it cannot say which specific factor, latency, camera noise, occlusion, reduced resolution, incorrect depth, or operator error, actually drives policy failure, or by how much. This project uses a simulator (Isaac Sim, or a fallback simulator if setup time proves prohibitive) to generate humanoid manipulation demonstrations with each of these six factors injected independently at controlled, graded severity levels, trains behavior-cloning policies per condition, and measures policy degradation factor-by-factor, producing, for the first time, a ranked, causal picture of which teleoperation-pipeline weaknesses matter most. A ROS 2 pipeline records, scores (rule-based scorer vs. a lightweight learned classifier/vision model), and labels demonstrations in real time on a laptop, and is evaluated against the simulator's ground-truth corruption labels rather than human judgment.

# Cmpe249 - Perception-Aware Teleoperation Data Quality for Imitation Learning
Created by: Nicholas Bao, Baron Cai, Sai Teja Nomula

## Current status (Nov 30, 2026): all experiments complete (v1–v6)

**Result:** selecting 20 seed demonstrations by visibility and latency, z(V) − z(L), before Isaac Lab Mimic amplifies them
gives a **96% policy success rate**, beating random selection (80% over 3 random draws) by **+16 points, 95% CI [+5, +28]**.
The originally proposed score q = z(V) − z(L) + z(S) failed (44%), because action smoothness ranks teleoperated demos
backwards: under latency only slow, cautious attempts succeed.

The per-factor ablation (v6) shows that **high latency (250 ms) is the one teleop degradation that hurts the trained policy**
(24.5% vs 53.5% clean, −29 points [−45, −14]). Heavy occlusion mainly wastes generation compute (Mimic yield 40% vs 73%), and
jitter does not hurt at all. A learned scorer (gradient boosting) matches the simple z(V) − z(L) rule (ρ = 0.49 vs 0.48).

| Version | What it tested | Key result | Folder (branch) |
|---|---|---|---|
| v1 | Baseline: Isaac Lab Mimic → robomimic BC-RNN on the Fourier GR-1 pick-and-place task | 300/388 demos (77.3%); policy **48/50 = 96%** | [`v1/`](v1/) (`v1`) |
| v2 | Scripted operator with latency and jitter injectors | 250 ms latency drops demo yield to 25.6%; jitter barely matters | [`v2/`](v2/) (`v2`) |
| v3 | Occlusion injector, 56-seed pool, TeleopQ score vs per-seed yield (H1) | **H1 supported**: ρ(q) − ρ(S) = 0.54 [0.24, 0.83]; smoothness ρ = −0.29 | [`v3/`](v3/) (`v3`) |
| v4 | 7 seed-selection arms × 4 training seeds × 50 rollouts (H2, H3) | q = **44%**; z(V) − z(L) = 84% (+40 vs q); H3 not resolved | [`v4/`](v4/) (`v4`) |
| v5 | 3 random draws, z(V) − z(L) − z(S), score as filter, 20-seed selection | z(V) − z(L), 20 seeds = **96%**, +16 [+5, +28] vs random | [`v5/`](v5/) (`v5`) |
| v6 | Per-factor ablation: 7 single-condition arms (clean, latency 100/250 ms, occlusion partial/heavy, jitter 5/15) × 4 seeds × 50 rollouts; learned scorer | lat250 = **24.5%** vs clean 53.5% (−29 [−45, −14]); occlusion costs yield, not policy; jitter ≈ 97%; learned ≈ rule | [`v6/`](v6/) |

Every number links to unedited logs and SHA-256 checksums in each folder's `PROOF.md`. Compute: NVIDIA Brev L40S
(v1–v3) and AWS g6e.2xlarge L40S (v4–v6); Isaac Sim 6.0.1, Isaac Lab 3.0.0, robomimic 0.4.0. Large files (datasets,
checkpoints) are archived outside git and identified by hash. Architecture and workflow:
[`docs/TeleopQ_Architecture_Workflow.pdf`](docs/TeleopQ_Architecture_Workflow.pdf).

**Limitations:** one task, simulation only, a scripted operator, one 56-seed pool, final checkpoints only. In v6, each
condition uses its own recorded seed demos, so only large effects (250 ms latency) can be attributed to the factor itself.
Not delivered from the original proposal: the real-time ROS 2 monitor, camera noise (jitter was studied instead), and the
stretch factors (resolution, depth, operator mistakes).

*The sections below are the original project proposal, kept unchanged for reference.*

## Abstract
Humanoid robots are increasingly trained via imitation learning on teleoperated demonstrations, and recent work confirms that demonstration *quality* — not just task success — is a major bottleneck: novice operators produce jerky, inconsistent, or otherwise flawed demonstrations that still "succeed" but poison downstream policy learning. The closest existing system for this problem (DQAF, 2026) scores real operator sessions holistically after the fact, but because real sessions confound many issues at once and have no ground-truth label for *why* a given demonstration is bad, it cannot say which specific factor — latency, camera noise, occlusion, reduced resolution, incorrect depth, or operator error — actually drives policy failure, or by how much. This project uses a simulator (Isaac Sim, or a fallback simulator if setup time proves prohibitive) to generate humanoid manipulation demonstrations with each of these six factors injected independently at controlled, graded severity levels, trains behavior-cloning policies per condition, and measures policy degradation factor-by-factor — producing, for the first time, a ranked, causal picture of which teleoperation-pipeline weaknesses matter most. A ROS 2 pipeline records, scores (rule-based scorer vs. a lightweight learned classifier/vision model), and labels demonstrations in real time on a laptop, and is evaluated against the simulator's ground-truth corruption labels rather than human judgment.

## Why this project

There is a consensus that data quality is the bottleneck in humanoid imitation learning (that premise is well supported — see `LITERATURE_SURVEY.md`), but no existing system isolates *which* quality dimension matters most, because real recorded teleoperation sessions can't cleanly separate "the camera was noisy" from "the operator was clumsy" from "there was 200ms of latency" — they all happen together, uncontrolled. Simulation is what makes the controlled version of this question answerable: it can inject exactly one factor at exactly one severity and hold everything else fixed, which is not possible with real operator recordings. That controlled, causal, per-factor design — rather than a holistic quality score — is this project's specific contribution.

## Alignment with the course-suggested direction

*Track: research*

This project sits closest to the "**VLA robotics**" example from CMPE 249 Lecture 1's "Example research project directions" slide: *"Fine-tune OpenVLA on a small manipulation task or simulated robot."* It reframes that direction from "fine-tune a policy for capability" to "diagnose what makes the training data for that policy good or bad" — same problem space (robot learning from demonstrations on a simulated manipulation task), different question. It also touches the "Safety and evaluation" suggested track, since a ranked, causal understanding of which data-collection failures matter most is directly a safety/reliability question for any team deploying a teleoperation data pipeline at scale.

## Scope

Given how fast a full 6-factor × multi-severity × multi-seed experimental grid grows, the core deliverable is scoped to a smaller subset — a small number of factors (e.g., latency, camera noise, occlusion) at two severity levels each, on one manipulation task — with the remaining factors and severities as a stretch goal once the pipeline is validated end-to-end. "Operator mistakes" is treated separately from the other five sensor-pipeline corruptions, since it requires its own operational definition (scripted deliberate errors vs. an actual human operator instructed to err) before it can be injected in a controlled way (see Novelty & Feasibility Audit).


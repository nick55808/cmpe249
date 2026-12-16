# Literature & SOTA Survey (updated)

Organized around the final project design — a composite perception score (visibility, latency, smoothness) validated against curation outcomes — rather than the original six-factor causal-ablation proposal. The Sep 22 survey below the line is kept for the record; the themes above it reflect what the project actually needed once it searched the current literature for its own required baselines.

## Theme 0 — Directly competing/baseline curation methods (found after the proposal, now run as experimental baselines)

**Auditing Demonstration Curation Metrics: Action-Only Scorers Fail on the Structural Defects That Degrade Imitation Policies — Bedi, arXiv:2606.05588, 2026.**
Audits seven curation metrics (including a kNN trajectory-distance scorer) against a testbed with known injected defects, on two axes: detection AUROC and downstream policy success. Finds action-only metrics miss structural defects entirely, and that kNN is the best of the seven on structural errors. TeleopQ runs this paper's kNN scorer as a required baseline (v8): it reaches 63.5% pooled success, better than random but resolved worse than TeleopQ's composite score (+33 points, [+6, +72]).

**An Efficient Metric for Data Quality Measurement in Imitation Learning (the 2026 PSD metric) — Sojib & Begum, arXiv:2605.01544, 2026.**
Proposes ranking demonstrations by total power-spectral-density of the end-effector trajectory (lower power = smoother), with no policy training or rollouts required — reported to beat two competing ranking methods and uncurated baselines in a user study. TeleopQ runs this as a required baseline (v8, implemented as a normalized variant: the negative share of right-wrist command power above 2 Hz): it reaches only 37.0% pooled success, the lowest of every matched-N=20 arm run in this project, including below random. This is a second, independent confirmation (after v3's own SPARC result) that smoothness-type signals rank seeds backwards under this project's degraded-perception setting (survivor bias: only already-calm recordings succeed, so smoothness flags the easy seeds, not the valuable ones).

**CUPID: Curating Data your Robot Loves with Influence Functions — Agia et al., arXiv:2506.19121, 2025.**
Estimates each demonstration's causal contribution to policy return via an influence-function formulation over evaluation rollouts; reports strong gains (state-of-the-art diffusion-policy results on under a third of the data). Requires policy training/rollouts in the loop. Cited as the strongest related method; not run, given compute budget — the project's own reviewer checklist names this limitation explicitly rather than hiding it.

**Robot Data Curation with Mutual Information Estimators (DemInf) — Hejna et al., arXiv:2502.08623, 2025.**
Scores demonstrations by estimated mutual information between states and actions via k-nearest-neighbor estimates in a learned VAE latent space; reports 5–10% policy improvement from filtering. Also requires training a VAE per task and is not run here for the same compute-budget reason as CUPID.

**MoMaGen: Generating Demonstrations under Soft and Hard Constraints for Multi-Step Bimanual Mobile Manipulation — Li et al., ICLR 2026, arXiv:2510.18316.**
Frames synthetic demonstration generation as constrained optimization, with camera visibility as a soft constraint during generation. This is the opposite direction from TeleopQ, which measures visibility in the human seed before generation rather than enforcing it in the generated trajectories — complementary, not competing, work.

## Theme 1 — Teleoperation demonstration quality (closest holistic-scoring prior work)

**Closing the Loop in Teleoperation: Episode-Level Data Quality Assessment and Feedback for High-Quality Demonstration Collection (DQAF) — Narayanan et al., arXiv:2605.26349, 2026.**
Scores completed novice-operator sessions using a vision-language model plus telemetry (action saturation, smoothness, gripper chatter, stalling) and gives real-time natural-language coaching feedback. Its own validation is a small, explicitly preliminary 3-operator pilot, and it is designed for operator coaching, not static-seed-set curation before amplification — the gap TeleopQ's score fills.

## Theme 2 — Why demonstration quality matters causally (imitation-learning theory)

**Feedback in Imitation Learning: The Three Regimes of Covariate Shift — arXiv:2102.02872.**
Explains the mechanism: behavior-cloning policies only learn states seen in training demonstrations, so small deployment-time errors compound because the policy drifts into unseen states — the theoretical reason why *which* demonstrations are collected, not just how many, determines downstream policy reliability.

**DART: Noise Injection for Robust Imitation Learning — Laskey et al., CoRL 2017 — PMLR PDF.**
The methodological ancestor of this project's operator-side injection design: deliberately injects noise into demonstrations to study/improve policy robustness. TeleopQ extends the same controlled-injection idea to named, teleoperation-specific perception factors (latency, occlusion, jitter) rather than generic noise, and uses it to validate a curation score rather than to directly improve a single policy.

## Theme 3 — Demonstration amplification infrastructure

**MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations — Mandlekar et al., arXiv:2310.17596, 2023.**
The data-amplification system this project's pipeline is built on (via its Isaac Lab Mimic implementation): generates large demonstration sets from a small human seed set by adapting recorded sub-task segments. Does not itself judge seed quality — the gap this project addresses.

**NVIDIA Isaac Sim: Enabling Scalable, GPU-Accelerated Simulation for Robotics — arXiv:2606.03551.**
The simulator underlying the data-generation pipeline (Isaac Sim 6.0.1 + Isaac Lab 3.0.0-beta2-post1 in this project).

## Theme 4 — Smoothness-based curation (motivates and contextualizes the project's own negative smoothness result)

**Learning from the Best: Smoothness-Driven Metrics for Data Quality in Imitation Learning (RINSE) — Kulkarni, Dhar & Cui, arXiv:2604.23000, 2026.**
Proposes spectral-arc-length and trajectory-envelope-distance smoothness metrics and reports strong filtering gains on RoboMimic and real hardware. TeleopQ's own results (v3's SPARC correlation, v8's PSD-metric baseline) found the opposite sign in its own degraded-perception setting, which the final report discusses as a setting-dependent finding rather than a contradiction of RINSE's results.

## Where the gap is (updated)

Every baseline the project's reviewer checklist required — random, all-seeds, smoothness (SPARC and the 2026 PSD metric), the audit paper's kNN scorer, and an oracle — has now been run as a trained-and-evaluated curation arm (v4 through v8), and all of them underperform TeleopQ's composite visibility-and-latency score at matched sample size. The two strongest methods in the literature by reported results, CUPID and DemInf, both require policy rollouts or iterative training to compute and were not run given the project's compute budget; this is disclosed as a limitation rather than omitted. No existing method measures what the operator could perceive at the moment of recording and validates that measurement against closed-loop policy success at the scale this project does (8 experiment versions, up to 200 rollouts per arm) — that remains this project's specific, demonstrated contribution.

---

## Original Sep 22 survey (kept for the record, six-factor framing)

Organized around why demonstration quality matters, what the closest existing system does (and doesn't) diagnose, and the infrastructure this project's ablation study builds on. Papers are all from the last 1–3 years (with one classic exception, DART, kept because it is the direct methodological ancestor of this project's design), per the assignment requirement.

### Theme 1 — Teleoperation demonstration quality (closest prior work — defines the gap)
**Closing the Loop in Teleoperation: Episode-Level Data Quality Assessment and Feedback for High-Quality Demonstration Collection (DQAF) — arXiv:2605.26349, 2026.**
The closest existing system: scores real novice-operator teleoperation sessions on motion smoothness, joint saturation, stalling, and gripper chatter, and shows task success and demonstration quality are not the same thing. Critically, it is observational and holistic — it scores whole sessions after the fact and cannot isolate which specific factor (latency vs. noise vs. occlusion vs. operator error) caused a low score, because real sessions confound all of these at once and provide no ground-truth label for the cause. This project's controlled, per-factor simulation design is the direct answer to that limitation.

### Theme 2 — Why demonstration quality matters causally (imitation-learning theory)
**Feedback in Imitation Learning: The Three Regimes of Covariate Shift — arXiv:2102.02872.**
Explains the mechanism: behavior-cloning policies only learn states seen in training demonstrations, so small deployment-time errors compound because the policy drifts into unseen states — this is the theoretical reason why which demonstrations you collect, not just how many, determines downstream policy reliability.
**DART: Noise Injection for Robust Imitation Learning — Laskey et al., CoRL 2017 — PMLR PDF.**
The direct methodological ancestor of this project: deliberately injects noise into demonstrations to study/improve policy robustness. This project extends the same "controlled injection" idea from generic noise to a structured comparison across six named, teleoperation-specific corruption factors, each at graded severity — DART does not decompose noise into named causes and compare their relative effect.

### Theme 3 — Teleoperation-specific latency and sensing degradation (defines which factors to simulate)
**A Latency-Aware Framework for Visuomotor Policy Learning on Industrial Robots — arXiv:2602.14255v1.**
Shows control-loop latency specifically degrades visuomotor policy learning; motivates latency as one of the controlled factors.
**A Learning-Driven Visual Servoing Framework for Latency Compensation in Image-Guided Teleoperation — Lyu et al., Computer Modeling in Engineering & Sciences 146(2), 2026, doi:10.32604/cmes.2025.075178.**
Further evidence that latency compensation is an active, unresolved problem in image-guided teleoperation specifically (not just generic robot control).

### Theme 4 — Simulation infrastructure for humanoid demonstration generation
**NVIDIA Isaac Sim: Enabling Scalable, GPU-Accelerated Simulation for Robotics — arXiv:2606.03551.**
The simulator this project's data-generation pipeline is built on; documents the sensor-physics and synthetic-data-generation capabilities needed to inject controlled camera noise, occlusion, resolution, and depth-error conditions.
**OASIS: From Simulation Data Collection to Real-World Humanoid Loco-Manipulation — arXiv:2606.08548.**
A recent example of a simulation-based humanoid demonstration-collection pipeline; used as a feasibility reference for how much simulation infrastructure is realistic to stand up in a semester.

### Theme 5 — ROS 2 real-time execution (relevant to the System/Deployment components)
**A Survey of Real-Time Support, Analysis, and Advancements in ROS 2 — arXiv:2601.10722.**
What ROS 2's executor model does and doesn't guarantee timing-wise — relevant since the quality-monitor pipeline needs to score and label demonstrations in real time within a ROS 2 node.
**Timing Analysis and Priority-driven Enhancements of ROS 2 Multi-threaded Executors — arXiv:2408.08440.**
Shows ROS 2's own executor scheduling is itself a source of timing variance — relevant context for keeping the "real-time" claim about the laptop-based quality monitor honest and scoped.

### Where the gap is (original framing)
DQAF establishes that demonstration quality is a real, measurable bottleneck, and the covariate-shift theory explains mechanistically why quality (not just quantity) drives policy reliability — but neither isolates which teleoperation-pipeline factor is responsible, because real recorded sessions confound latency, sensing noise, occlusion, and operator skill simultaneously with no ground-truth label separating them. DART shows controlled noise injection is a viable experimental design, but only for generic, undifferentiated noise, not a comparison across named, realistic corruption sources. Nobody has run a controlled, per-factor, graded-severity ablation — using simulation's ability to inject exactly one factor at a time and hold everything else fixed — to produce a ranked, causal answer to "which specific teleoperation weakness should a team fix first." That ranked, causal picture is this project's specific, previously unmeasured contribution.

# Operator-side perception injection

Degradation is injected into what the scripted teleoperator perceives and acts on during collection, not into the recorded trajectory afterward. Isaac Lab Mimic reads object pose once at subtask start (the object is static thereafter), so degrading the recorded object pose would have no effect on amplification — latency, jitter, and occlusion are therefore properties of the operator's perception loop, while the ground-truth recorded trajectory stays true.

## Latency

Implemented as a lagging tracker. The operator's commanded pose at time *t* is

```
c_t = T_t + e_t
e_t = clip(e_{t-1} + K * (T_{t-k} - P_{t-k}), ±3 cm)
```

where `P` is the target pose seen `k` steps late and `K` is the tracker gain. `k = 0, 2, 5` steps correspond to 0, 100, and 250 ms at the 20 Hz (0.05 s) simulation step. `K = 0.4` (first attempt) collapsed yield even at zero latency and was replaced with `K = 0.3` (later `K = 0.2` specifically for the 250 ms condition, to avoid loop instability) after confirming the zero-latency condition reproduces the undegraded Mimic yield (v2 sanity check).

## Jitter

Gaussian position noise (5 mm or 15 mm standard deviation) added to the commanded pose.

## Occlusion

Modeled probabilistically: at each step the operator receives a fresh observation frame with a per-step visibility probability, rather than a fixed geometric mask — an earlier geometric implementation (block N of 8 frame corners) produced a degenerate all-or-nothing boundary and was replaced with this graded version.

## Canonical implementation

`v2/scripts/tq_generate.py` (a copy of Isaac Lab's `generate_dataset.py` with a `TeleopQOperator` hook on `target_eef_pose_to_action`) is the reference implementation; later versions reuse it unmodified.

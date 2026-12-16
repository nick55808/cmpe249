# Operator-side perception injection

Degradation is injected into what the scripted teleoperator perceives and acts on during collection, not into the recorded trajectory afterward. Isaac Lab Mimic reads the object pose once at subtask start (the object is static then), so degrading the recorded data would have no effect on amplification. Latency, jitter and occlusion are therefore properties of the operator's perception loop; only the commands are degraded and the recorded observations stay the true simulator state.

## Operator model

The scripted operator follows Mimic's intended hand target `T_t` and corrects the tracking error it perceives:

```
c_t = T_t + e_t
e_t = clip(e_{t-1} + K * (T_{t-k} - P~_{t-k}), ±3 cm)
```

`P~` is the hand position in the video frame shown to the operator and `K` is the correction gain. Orientation and finger commands pass through unchanged.

- **Gain history (v2):** `K = 0.4` dropped even the no-delay yield to about 25% and was abandoned. With `K = 0.3` the undegraded operator matched clean Mimic (76.9% vs. 77.3%), but 250 ms latency collapsed collection yield to 12.0%. `K = 0.2` was therefore used for the v3 seed pool and every later experiment (`v3/scripts/run_v3_pool.sh`, `--op_gain 0.2`).

## Latency

The frame shown to the operator is `k` env steps old; `k = 0, 2, 5` steps = 0, 100, 250 ms at 20 Hz (0.05 s per step).

## Jitter

Gaussian noise (standard deviation 5 mm or 15 mm) is added to the **perceived** hand position `P~`, not to the command. Because the correction is gradual (`K = 0.2`), the operator largely filters this noise; the v6 learned-scorer analysis could not recover the jitter level from the seed features (chance-level accuracy).

## Occlusion

A virtual plate between the operator's head and the object (perception only, no physics). Each step, `v_t` is the fraction of the object's 8 bounding-box corners visible from the head; the operator gets a fresh frame with probability `v_t`, otherwise its view of the hand stays frozen at the last fresh frame. An earlier version froze the view whenever fewer than half the corners were visible; "partial" occlusion blocked exactly 4 of 8 corners and so had no effect (v3 occlusion test), which is why the graded version is used.

## Canonical implementation

`v3/scripts/tq_generate.py` (a copy of Isaac Lab's `generate_dataset.py` with a `TeleopQOperator` hook on `target_eef_pose_to_action`) generated the seed pool used by every curation experiment. `v2/scripts/tq_generate.py` is the earlier latency/jitter-only version.

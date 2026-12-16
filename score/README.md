# Score definition

For each seed demonstration, three signals are computed and standardized (z-scored) across the seed pool:

- **V — visibility at contact.** Mean visible fraction `v_t` (share of the object's 8 bounding-box corners visible from the operator's head, computed geometrically, no rendering) within ±0.5 s (10 steps) of the right hand's grasp and release.
- **L — observation latency.** Mean age, in steps, of the hand frame the operator acted on, read from the per-step operator log (`frame_age` column) rather than from the condition label.
- **S — motion smoothness.** SPARC (spectral arc length) of the recorded right-hand speed profile; closer to 0 is smoother, so higher is better.

## Composite score

```
q = z(V) - z(L) + z(S)
```

with the sign on L flipped so that higher `q` always means a higher-value seed.

**Correction (from v4 onward):** v3's seed-level analysis found S carries the wrong sign — smoother surviving demonstrations under degraded perception are a product of survivor bias (only calm attempts succeed), not a sign of a better seed. The corrected curation score used for every arm from v4 onward drops the smoothness term entirely:

```
score = z(V) - z(L)
```

This corrected score is referred to as "TeleopQ's score" or "ours" in the final report and in `analysis/`; `q` (with S) is reported only as the first, rejected hypothesis for H2.

## Additional diagnostics (computed alongside V/L/S from v3 onward, used as literature baselines from v8)

- **psd_hf** = `-(share of right-wrist command power above 2 Hz)` — higher is smoother. A normalized, PSD-based variant of the 2026 PSD metric (Sojib & Begum, arXiv:2605.01544), which uses the total spectral power of the end-effector position; this is our implementation, not the authors' code.
- **knn** = `-(mean Euclidean distance to the 3 nearest seeds' object-relative right-hand trajectories, each resampled to 50 points)` — higher is more typical. Follows the state-trajectory kNN scorer audited by Bedi (arXiv:2606.05588); our implementation, not the author's code.

## Canonical implementation

`v3/scripts/tq_pool_scores.py` computes V, L, S, q, psd_hf, knn, episode length, and the oracle label for every seed in the pool, writing `scores.csv` (the file every `tq_vN_select.py` arm-selection script reads from).

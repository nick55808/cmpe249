# Score definition

For each seed demonstration, three signals are computed and standardized (z-scored) across the seed pool:

- **V — visibility at contact.** Object visibility to the operator's camera at the moment of contact, computed geometrically (no rendering required).
- **L — observation latency.** Measured from operator-command timestamps, not read from the injected setting, to avoid label leakage.
- **S — motion smoothness.** SPARC (spectral arc length) on the recorded trajectory.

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

- **psd_hf** = `-(share of action-signal power above 2 Hz)`, matching the sign convention of the 2026 PSD metric (Sojib, Arthanat & Begum, arXiv:2605.01544) — higher is smoother.
- **knn** = `-(mean distance to the 3 nearest seeds' object-relative right-hand trajectories)`, matching the audit paper's kNN typicality scorer (Bedi, arXiv:2606.05588) — higher is more typical.

## Canonical implementation

`v3/scripts/tq_pool_scores.py` computes V, L, S, q, psd_hf, knn, episode length, and the oracle label for every seed in the pool, writing `scores.csv` (the file every `tq_vN_select.py` arm-selection script reads from).

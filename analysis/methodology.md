# Statistical methodology

## Wilson 95% confidence interval

Used for every pooled (count/total) success rate reported in this project. Standard closed form with z = 1.96:

```
p_hat = successes / n
center = (p_hat + z^2/(2n)) / (1 + z^2/n)
half_width = (z / (1 + z^2/n)) * sqrt(p_hat*(1-p_hat)/n + z^2/(4n^2))
CI = [center - half_width, center + half_width]
```

## Two-stage bootstrap (for comparing two arms)

Every "resolved" / "not resolved" verdict in this project's results comes from this procedure, applied to each arm's per-training-seed rollout counts:

1. Resample the arm's training seeds **with replacement** (same count as the original, e.g. 4).
2. For each resampled seed, redraw its rollout outcome as `Binomial(rollouts_per_seed, observed_success_rate_for_that_seed)` — this captures both which seeds happened to be in the training-seed draw and the rollout-level noise within each seed.
3. Pool the resampled rollouts into a single success rate for that replicate.
4. Repeat 20,000 times for each of the two arms being compared, take the elementwise difference between the two arms' replicate success rates, and report the 2.5th/97.5th percentiles as the 95% CI on the difference.
5. **Resolved** means the CI does not cross zero (the sign of the difference is determined at 95% confidence); **not resolved** means it does.

This resamples BC-RNN training-seed and rollout noise only. It does **not** resample which demo seeds were drawn into an arm in the first place — an arm built from one fixed, un-replicated draw of demo seeds (e.g. every v6 single-factor arm) can be "resolved" against training noise while still reflecting which particular seeds were drawn rather than a fully generalizable causal effect. See the per-factor ablation table in `full_results_table.md` for where this caveat matters.

## Reference implementation

`v4/scripts/tq_v4_h2.py` and `v6_bootstrap.py` / `v8_bootstrap.py` (referenced in `COMMAND_LOG.md`'s analysis section) implement this procedure; all later comparisons reuse the same pattern.

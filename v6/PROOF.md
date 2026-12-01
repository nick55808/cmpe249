# TeleopQ v6 — evidence index

All logs here are copied unedited from the AWS GPU machine; the training logs are gzip-compressed. The `checkpoints_*.sha256` and `datasets.sha256` files were computed on that machine. `logs/files.sha256` covers every file in `logs/`. The full archives (`v6_results.tgz`, `v6_datasets.tgz`, `v6_ckpt_all.tar`) are kept outside git, identified by `v6_pack.sha256`:

```
86863d9304102966f55db9257edc18dc697278b2334e32e8b2e47c60ac44bc30  v6_results.tgz
990afd0ad6fc8e00fd8f9b79fb5a7fae5278a6fd8122a90f8116ec4277eadc6e  v6_datasets.tgz
c596c0712fc5c8329f6525009451b280ed4cd773d1333848ec6a46f29ec69574  v6_ckpt_all.tar
```

| Claim | Where to look | What you will see |
|---|---|---|
| Arms fixed before the run (one condition each) | `scripts/tq_v6_select.py`, `results/arms_v6.json`, `logs/arms_v6.json`; `v6 started` in `logs/progress.txt` | clean = `L0_Onone_J0`; lat100/lat250 = `L2`/`L5`; occP/occH = `Opartial`/`Oheavy`; jit5/jit15 = `J5`/`J15` |
| Mimic yields per condition | `logs/gen/gen_<arm>.log`, `logs/progress.txt` | e.g. `301/1124 (26.8%) successful` for lat250, `305/420 (72.6%)` for clean |
| 28 policies trained for 2,000 epochs each | `logs/train/*.log.gz`, `logs/policies/<run>/config.json` | `Train Epoch 2000`, `finished run successfully!` |
| 250 ms latency = 49/200 (24.5%) | `logs/eval/eval_lat250_s{1,2,3,4}.log` | 2, 13, 15, 19 successful trials |
| Clean = 107/200 (53.5%) | `logs/eval/eval_clean_s*.log` | 26, 26, 30, 25 |
| Jitter arms ≈ 97% | `logs/eval/eval_jit5_s*.log`, `eval_jit15_s*.log` | 46, 50, 47, 50 and 49, 48, 49, 48 |
| Per-factor analysis | `results/v6_table.md`, `results/v6_results.json`, `scripts/tq_v6_analysis.py` | lat250 vs clean −29 [−45, −14] |
| Frozen evaluation handled | `logs/discarded/eval_occH_s3_try1.log`, `logs/progress.txt` | `occH s3 eval try 1 failed/hung, retry`; the rerun gave 37/50 |
| Learned scorer (proposal item) | `scripts/tq_learned_scorer.py`, `results/learned_scorer_*` | GB ρ = 0.49 ≈ rule z(V) − z(L) ρ = 0.48; ground-truth recovery: latency 95–96%, occlusion 98% |

## Quick checks

```bash
cat v6/results/v6_table.md
grep -h "Successful trials" v6/logs/eval/eval_lat250_*.log          # 2, 13, 15, 19 (any order)
grep -h "Successful trials" v6/logs/eval/*.log | wc -l              # 28
python v6/scripts/tq_v6_analysis.py v6/results/eval.csv /tmp/v6chk  # reproduces the table
cd v6 && sha256sum -c logs/files.sha256 | grep -vc ": OK"           # 0
```

## Questions to expect

| Question | Answer |
|---|---|
| Why is clean only 53.5%? | Each arm starts from just 2–3 seed demos of its own condition, not the 10–20 used in v4/v5. Compare arms within v6. |
| Is the drop caused by latency? | For 250 ms latency, yes with reasonable confidence: the drop is −29 points and the CI excludes 0, and Mimic yield also falls to 27%. For the other arms, the condition is mixed with *which* seed demos were recorded, so smaller differences should not be read as causal. |
| Why do the jitter arms do best? | Untested hypothesis: small action noise in the seeds acts like noise-injection data augmentation. |

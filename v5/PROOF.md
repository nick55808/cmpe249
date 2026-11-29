# TeleopQ v5 — evidence index

Logs are copied unedited from the AWS GPU machine (training logs gzip-compressed). The `checkpoints_*.sha256` and
`datasets.sha256` files were computed on that machine; `logs/files.sha256` covers every file in `logs/`.

| Claim | Where to look | What you will see |
|---|---|---|
| Arms fixed before the run | `scripts/tq_v5_select.py`, `results/arms_v5.json`; selection ran before `v5 started` in `logs/progress.txt` | rng seeds 2027/2028/2029, top-10 / top-20 rules |
| Demo yields | `logs/gen/gen_<arm>.log`, `logs/progress.txt` | e.g. `300/459 (65.4%) successful` for vl20 |
| 20 policies, 2,000 epochs each | `logs/train/*.log.gz` | `Train Epoch 2000`, `finished run successfully!` |
| vl20 = 192/200 | `logs/eval/eval_vl20_s{1,2,3,4}.log` | 50, 49, 49, 44 successful trials |
| Random draws 71% and 76% | `logs/eval/eval_random2_*.log`, `eval_random3_*.log` | 25+45+40+32 = 142, 24+41+49+37 = 151 of 200 |
| Combined analysis | `results/v4v5_table.md`, `scripts/tq_v5_analysis.py` | +16 [+5, +28] for vl20 vs random |
| Frozen test handled | `logs/discarded/eval_filt30_s4_hung_1828.log`, `logs/progress.txt` | log ends at start-up; rerun gave 41/50 |

## Quick checks

```bash
cat v5/results/v4v5_table.md
grep -h "Successful trials" v5/logs/eval/eval_vl20_*.log                # 50, 49, 49, 44
grep -h "Successful trials" v5/logs/eval/*.log | wc -l                  # 20
cd v5 && sha256sum -c logs/files.sha256 | grep -vc ": OK"               # 0
```

## Questions to expect

| Question | Answer |
|---|---|
| Isn't vl20 cherry-picked? | It was declared in code before v5 ran, with all five arms; it is still a follow-up to v4, and the README says so. |
| Why pool the random draws? | Each draw is one random sample of 10 seeds; pooling 3 draws (12 policies) estimates what random selection typically gives. |
| Is +16 points robust? | The bootstrap resamples training seeds and rollouts; the 95% CI [+5, +28] excludes 0. It is one 56-seed pool and one task. |

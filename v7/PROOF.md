# TeleopQ v7 — evidence index

All logs in `logs/` are copied unedited from the AWS GPU machine (g6e.2xlarge, NVIDIA L40S) via the run archive `v7_results.tgz`; training logs are gzip-compressed. `logs/files.sha256` covers every file in `logs/`. The full archives are kept outside git (S3 bucket and the project's Drive upload folder) and are identified by:

```
6a08f7e101d032e2d5485a740a4033433d32953261812c61b73568fa795b6b7c  v7_results.tgz   (logs, eval.csv, arms, progress)
95d13ba85176459478a7ba616b7b29818790037716fb9ec291f50a673781cf67  v7_datasets.tgz  (Mimic-generated HDF5 per arm and per training seed)
```

Model checkpoints were not included in these two archives, so no checkpoint manifest exists for v7; the checkpoint path of every evaluated policy is recorded in `logs/eval.csv`.

| Claim | Where to look | What you will see |
|---|---|---|
| Arms fixed before the run | `scripts/tq_v7_select.py`, `logs/arms_v7.json`; `v7 started 02:07:40` in `logs/progress.txt` | random20 = `default_rng(2030)`; lat20 = top-20 by z(−L) |
| Mimic generation per arm | `logs/gen/gen_<arm>.log`, `logs/progress.txt` | `300/561 (53.5%)` random20, `300/505 (59.4%)` lat20 |
| 8 policies trained for 2,000 epochs | `logs/train/*.log.gz` | `Train Epoch 2000`, `finished run successfully!` |
| random20 = 104/200 (52.0%) | `logs/eval/eval_random20_s*.log` | 14, 28, 33, 29 successful trials |
| lat20 = 167/200 (83.5%) | `logs/eval/eval_lat20_s*.log` | 44, 48, 26, 49 |
| Wall-clock | `logs/progress.txt` | started 02:07:40, `EVAL_ALL_DONE` after 06:44:34 UTC |

## Quick checks

```bash
grep -h "Successful trials" v7/logs/eval/*.log          # 8 lines matching results/eval.csv
cd v7 && sha256sum -c logs/files.sha256 | grep -vc ": OK"   # 0
```

# TeleopQ v8 — evidence index

All logs in `logs/` are copied unedited from the AWS GPU machine (g6e.2xlarge, NVIDIA L40S) via the run archive `v8_results.tgz`; training logs are gzip-compressed. `logs/files.sha256` covers every file in `logs/`. The full archives are kept outside git (S3 bucket and the project's Drive upload folder) and are identified by:

```
5d05398cc0f741c23026ddbe464bdb26a72b7b42b13c6c03ee83d8613a42ff1c  v8_results.tgz   (logs, eval.csv, arms, progress)
cf86c6f45af36e648d48e849f760aeb41bf3abb12fbf73692b9ed14fb8be8361  v8_datasets.tgz  (Mimic-generated HDF5 per arm and per training seed)
```

Model checkpoints were not included in these two archives, so no checkpoint manifest exists for v8; the checkpoint path of every evaluated policy is recorded in `logs/eval.csv`.

| Claim | Where to look | What you will see |
|---|---|---|
| Arms fixed before the run | `scripts/tq_v8_select.py`, `logs/arms_v8.json`; `v8 started 09:47:45` in `logs/progress.txt` | psd20 = top-20 by `psd_hf`; knn20 = top-20 by `knn` |
| Mimic generation per arm | `logs/gen/gen_<arm>.log`, `logs/progress.txt` | `300/733 (40.9%)` psd20, `300/547 (54.8%)` knn20 |
| 8 policies trained for 2,000 epochs | `logs/train/*.log.gz` | `Train Epoch 2000`, `finished run successfully!` |
| psd20 = 74/200 (37.0%) | `logs/eval/eval_psd20_s*.log` | 36, 16, 4, 18 successful trials |
| knn20 = 127/200 (63.5%) | `logs/eval/eval_knn20_s*.log` | 39, 3, 46, 39 |
| Wall-clock | `logs/progress.txt` | started 09:47:45, `EVAL_ALL_DONE` after 14:31:16 UTC |

## Quick checks

```bash
grep -h "Successful trials" v8/logs/eval/*.log          # 8 lines matching results/eval.csv
cd v8 && sha256sum -c logs/files.sha256 | grep -vc ": OK"   # 0
```

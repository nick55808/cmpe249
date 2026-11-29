# TeleopQ v4 — evidence index

Logs are copied unedited from the AWS GPU machine (training logs gzip-compressed). `logs/checkpoints.sha256` and
`logs/datasets.sha256` were computed on that machine; `logs/files.sha256` covers every file in `logs/`.

| Claim | Where to look | What you will see |
|---|---|---|
| Arms were fixed before any run | `scripts/tq_v4_select.py`, `logs/arms.json`; `logs/progress.txt` starts after selection | deterministic top-10 / `default_rng(2026)` |
| 300 demos per arm, yields as in the README | `logs/gen/gen_<arm>.log` (last progress line), `logs/progress.txt` | e.g. `301/563 (53.5%) successful` for q |
| Every policy trained 2,000 epochs | `logs/train/train_<arm>_s<seed>.log.gz` | `Train Epoch 2000`, `finished run successfully!` |
| Training seeds differ | `scripts/tq_train.py` (TQ_SEED line), `logs/policies/*/config.json` → `train.seed` | seeds 1–4 |
| Each test result | `logs/eval/eval_<arm>_s<seed>.log` | `Successful trials: k, out of 50 trials` |
| The table | `results/eval.csv`, `results/h2_table.md` | 28 rows; pooled rates and CIs |
| Checkpoints exist and are the ones tested | `logs/checkpoints.sha256`; checkpoint path in `logs/eval.csv` | 28 SHA-256 lines, `model_epoch_2000.pth` |
| Problems were handled, not hidden | `logs/discarded/`, `logs/progress.txt` | race-condition retrain, start-up hang, late test driver |

## Quick checks

```bash
cat v4/results/h2_table.md
grep -h "Successful trials" v4/logs/eval/*.log | wc -l                 # 28
zgrep -l "finished run successfully" v4/logs/train/*.gz | wc -l        # 28
cd v4 && sha256sum -c logs/files.sha256 | grep -vc ": OK"              # 0
```

## Questions to expect

| Question | Answer |
|---|---|
| Did you pick the arms after seeing results? | No. `tq_v4_select.py` and its seed lists were fixed before the first run; vl was declared on Nov 23 from the v3 result. |
| Why add training seeds 3–4? | Seeds 1–2 disagreed by up to 62 points. Seeds 3–4 were added for all seven arms equally, not for chosen ones. |
| Why only the final checkpoint? | Fixed in advance (same as v1). Other checkpoints exist in S3 if a re-test is needed. |
| Random won. Doesn't that kill the project? | One random draw is one sample; v5 ran two more (71%, 76%). Pooled random is 80%, below vl. |

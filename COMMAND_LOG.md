# Command Log

Infrastructure IDs, job references, and the exact commands behind every run, v1 through v8. Kept at the repo root per the reviewer checklist so any run is traceable without digging through the daily report.

## Infrastructure

- **AWS account:** "TeleopQ CMPE249", region locked to us-east-2 (Ohio).
- **AWS GPU instance:** `i-09e59233b3b5bede8` ("teleopq-v4"), g6e.2xlarge (NVIDIA L40S 46 GB, 8 vCPU, 64 GB RAM), controlled via AWS SSM (`AWS-RunShellScript`), used for v4 through v8.
- **Docker container:** `tq`, image `nvcr.io/nvidia/isaac-lab:3.0.0-beta2-post1` (Isaac Sim 6.0.1-rc.7, Isaac Lab 6.1.16, Mimic 1.3.3, robomimic 0.4.0, torch 2.10.0+cu128) — pulled once, reused (`docker start tq`) across v4–v8 rather than re-pulled each time.
- **NVIDIA Brev instance (v1–v3):** `isaac-launchable-9c2657`, L40S 48 GB, used before the AWS GPU quota was approved.
- **S3 bucket:** `teleopq-cmpe249-371244968302` (us-east-2), prefixes `v4/` through `v8/` hold each version's `*_results.tgz` (scripts, logs, eval.csv, final checkpoints) and `*_datasets.tgz` (generated Mimic datasets). Uploaded via presigned PUT URLs (`aws s3 cp` from the instance fails — the instance's IAM role `teleopq-ec2-role` has no direct `s3:PutObject`).
- **AWS GPU quota:** approved Nov 18, 8 vCPU (case 179462777200454), one 8-vCPU G-class instance.

## v1 — Nov 14 (Brev)

Reproduces NVIDIA's documented GR-1 Mimic → BC pipeline.
```
# generation
./isaaclab.sh -p scripts/00_download_seed.sh
./isaaclab.sh -p scripts/02_generate.sh --num_envs 20      # -> datasets/v1_generated_gr1.hdf5
# training
./isaaclab.sh -p scripts/03_train.sh                        # BC-RNN, 2000 epochs
# evaluation
./isaaclab.sh -p scripts/04_eval.sh --checkpoint model_epoch_2000.pth --horizon 400 --num_rollouts 50
```
Result: 48/50 = 96% (95% Wilson CI [86.5, 98.9]).

## v2 — Nov 14–16 (Brev)

Operator-side latency/jitter injection (`tq_generate.py`), sanity-tested against the clean v1 yield.
```
./isaaclab.sh -p v2/scripts/run_latency_test.sh     # lat0/lat2/lat5, 20 demos each
./isaaclab.sh -p v2/scripts/run_v2_batch2.sh         # K=0.2 batch: lat0/2/5 x jitter0/5/15
```

## v3 — Nov 16 (Brev)

56-seed pool, 27 conditions, per-seed Mimic yield + H1 correlation test.
```
./isaaclab.sh -p v3/scripts/run_v3_pool.sh           # occlusion injector tuning
./isaaclab.sh -p v3/scripts/run_v3_yield.sh           # ~20 gen attempts/seed, 3 lanes
python v3/scripts/tq_pool_scores.py v3/results/merged.csv v3/results/scores.csv   # V, L, S, q + psd_hf, knn, oracle
python v3/scripts/tq_h1.py v3/results/scores.csv     # Spearman + bootstrap, -> h1_results.json, h1_table.md
```

## v4 — Nov 23–25 (AWS, first GPU run)

First policy-level curation comparison, 10 seeds/arm, 7 arms (q, smoothness, all-seeds, TeleopQ-without-V, oracle, random, + the post-hoc z(V)-z(L) arm).
```
python v3/scripts/tq_v4_select.py v3/results/scores.csv arms_v4.json
bash v4/scripts/run_v4_gen.sh      # Mimic amplification, ~300 demos/arm
bash v4/scripts/run_v4_train.sh    # BC-RNN x training seeds 1-2 (seeds 3-4 added as v4b)
bash v4/scripts/run_v4b_train.sh
bash v4/scripts/run_v4_eval.sh     # 50 rollouts/seed, horizon 400, eval seed 101
bash v4/scripts/run_v4b_eval.sh
python v4/scripts/tq_v4_h2.py v4/results/eval.csv  # -> h2_table.md, h2_results.json, h2_success_by_arm.png
```
Archived: `v4/v4_results.tgz`, `v4/v4b_results.tgz`, `v4/v4_datasets.tgz`, `v4/v4_ckpt_s12.tar`, `v4/v4_ckpt_s34.tar`.

## v5 — Nov 28 (AWS)

5 new arms: random draw #2/#3, z(V)-z(S)-z(L), filter-30%+random, z(V)-z(L) at 20 seeds (vl20, the project's best method).
```
python tq_v5_select.py scores.csv arms_v5.json
bash run_v5_gen.sh && bash run_v5_train.sh && bash run_v5_eval.sh
```
Autostop script added after this run (`shutdown -h now` on the host once `EVAL_ALL_DONE` is written, 1 h after). Archived: `v5/v5_results.tgz`, `v5/v5_datasets.tgz`, `v5/v5_ckpt_all.tar`.

## v6 — Nov 29–30 (AWS; discovered Dec 8, not originally logged)

Seven single-factor arms (clean, lat100, lat250, occP, occH, jit5, jit15) from the existing v3 pool.
```
python tq_v6_select.py scores.csv arms_v6.json
# gen/train/eval driven the same way as v4/v5; autostop_v6.sh added
```
Pulled from S3 after the fact via small-range `GetObject` reads (the full `v6_results.tgz` is 251 MB) since this run was not logged when it happened; `out_v6/eval.csv` later pulled in full directly off the still-live instance disk for the Dec 12 bootstrap writeup.

## v7 — Dec 8 (AWS; the confound-closing controls originally planned as "v6" on Dec 7, renamed after the above was discovered)

`random20` and `lat20` (latency alone), matched to 20 seeds.
```
python tq_v7_select.py scores.csv arms_v7.json
bash run_v7_gen.sh && bash run_v7_train.sh && bash run_v7_eval.sh
```
Instance restarted (`StartInstances`, retried once after `InsufficientInstanceCapacity`), container restarted with `docker start tq` (previously exited, not removed; all v4–v6 data intact on disk). Ran 02:07:40–06:44:34 UTC. Archived Dec 12 (delayed because the S3-upload permission issue was only found then): `v7/v7_results.tgz` (4.3 MB), `v7/v7_datasets.tgz` (2.3 GB), via presigned PUT.

## v8 — Dec 12 (AWS)

`psd20` and `knn20` — completes the required baseline set (the 2026 PSD metric and the audit paper's kNN scorer, previously only computed as `scores.csv` columns).
```
python tq_v8_select.py scores.csv arms_v8.json
bash run_v8_gen.sh && bash run_v8_train.sh && bash run_v8_eval.sh
```
Ran 09:47:45–14:31:16 UTC (`EVAL_ALL_DONE`). Archived same day: `v8/v8_results.tgz` (4.2 MB), `v8/v8_datasets.tgz` (2.3 GB), via presigned PUT (`aws s3 cp` from the instance confirmed broken — no direct `s3:PutObject` on the instance role). Instance autostopped on schedule, confirmed via `DescribeInstances`.

## Analysis scripts (run off-instance, on the raw `eval.csv` per version)

All use the same two-stage bootstrap: resample the N training seeds with replacement, then redraw each resampled seed's rollout count as `Binomial(rollouts_per_seed, observed_rate)`, 20,000 replicates, percentile CI on the difference. Wilson 95% CIs on pooled counts use the standard closed form (z = 1.96). See `analysis/` for the consolidated cross-version table and methodology notes.

# TeleopQ v6: per-factor ablation (policy level)

**Question:** Does each teleoperation degradation (latency, occlusion, jitter) on its own change (a) how efficiently Isaac Lab Mimic amplifies the seed demos and (b) how well the final BC-RNN policy performs?

## Design
- **Arms:** 7 single-factor conditions. Each arm uses only the seed demos recorded under that one condition:
  - clean: `L0_Onone_J0`, 2 demos
  - lat100 / lat250: `L2` / `L5`, 2 demos each
  - occP: `Opartial`, 3 demos
  - occH: `Oheavy`, 2 demos
  - jit5 / jit15: `J5` / `J15`, 2 demos each

  Selection is done by `scripts/tq_v6_select.py`, which writes `results/arms_v6.json`.
- **Pipeline:** the same as v4/v5, reusing v4's `tq_merge.py` and `tq_train.py`:
  1. merge the arm's seed demos;
  2. Mimic-generate 300 successful demos (`num_envs` 20);
  3. train BC-RNN for 2000 epochs × 4 training seeds, each on its own dataset copy;
  4. `play.py` evaluation: 50 rollouts, horizon 400, eval seed 101, final checkpoint.
- **Compute:** AWS g6e.2xlarge (L40S), Nov 29 2:01 PM to Nov 30 4:46 AM PST (≈14.7 h). The instance stopped itself via `autostop_v6.sh`.

## Results (4 training seeds × 50 rollouts = 200 rollouts per arm)

| Condition | Factor | Mimic gen yield | Per-seed success | Pooled | 95% Wilson CI | Δ vs clean [95% bootstrap CI] |
|---|---|---|---|---|---|---|
| Clean | – | 72.6% (305/420) | 52 / 52 / 60 / 50 | **53.5%** | [47, 60] | — |
| Latency 100 ms | L | 65.4% (301/460) | 40 / 100 / 90 / 72 | **75.5%** | [69, 81] | +22.0 [−3, +44] |
| Latency 250 ms | L | 26.8% (301/1124) | 4 / 26 / 30 / 38 | **24.5%** | [19, 31] | **−29.0 [−45, −14]** |
| Occlusion partial | V | 63.2% (302/478) | 44 / 50 / 100 / 100 | **73.5%** | [67, 79] | +20.0 [−9, +48] |
| Occlusion heavy | V | 40.2% (301/748) | 84 / 62 / 74 / 66 | **71.5%** | [65, 77] | +18.0 [+5, +31] |
| Jitter 5 | S | 62.7% (301/480) | 92 / 100 / 94 / 100 | **96.5%** | [93, 98] | +43.0 [+34, +52] |
| Jitter 15 | S | 61.9% (300/485) | 98 / 96 / 98 / 96 | **97.0%** | [94, 99] | +43.5 [+35, +52] |

Severity contrasts:
- Latency 250 vs 100 ms: −51.0 points [−76, −24]
- Occlusion heavy vs partial: −2.0 [−30, +27]
- Jitter 15 vs 5: +0.5 [−4, +6]

Across the 7 conditions, generation yield vs policy success: Spearman ρ = 0.14, Pearson r = 0.58.

![v6 chart](results/v6_success_by_condition.png)

## Findings
1. **High latency is the one degradation that hurts the policy.** 250 ms latency drops success to 24.5% (−29 points vs clean; CI excludes 0) and also cuts Mimic yield to 27%, so 2.7× more generation attempts were needed for the same 300 demos. 100 ms latency does not hurt. The latency effect has a threshold.
2. **Occlusion mainly costs generation compute, not policy quality.** Heavy occlusion cuts Mimic yield from 73% to 40%. Mimic keeps only successful demos, so the trained policy is not worse (71.5%).
3. **Jitter does not hurt; the jitter arms scored highest (≈97%).** Plausible explanation: small action noise in the seed demos acts like noise-injection data augmentation (as in DART), which makes BC more robust. This is a hypothesis, not tested here.
4. Together with v4/v5 and the learned scorer, this supports V and L, the two factors that change Mimic yield, as the useful selection signals. S (smoothness/jitter) is not a useful penalty.

## Limitations (important for interpretation)
- **Each condition uses different source demos:** 2–3 demos recorded under that condition. Differences between arms therefore mix the effect of the degradation with the effect of which specific demos were recorded. Only the 250 ms latency drop is large and consistent enough to attribute with confidence.
- **The clean baseline is low (53.5%) because it comes from only 2 seed demos.** v6 numbers should be compared within v6, not with v4/v5 arms built from 10–20 seeds.
- 4 training seeds per arm, and several arms have high between-seed variance (lat100, occP). Wilson CIs understate this, so the bootstrap CIs are the ones to quote.

## Files
- `scripts/`: `tq_v6_select.py`, `run_v6_gen.sh`, `run_v6_train.sh`, `run_v6_eval.sh` (with eval hang guard), `start_v6.sh`, `autostop_v6.sh`, `tq_v6_analysis.py`, `tq_learned_scorer.py`
- `results/`: `eval.csv`, `v6_table.md`, `v6_results.json`, `v6_success_by_condition.png`, `arms_v6.json`, plus learned-scorer outputs (`learned_scorer_*`)
- `logs/`: unedited run logs: `progress.txt`, driver logs, `gen/`, `merge/`, `train/` (gzip), `eval/`, `discarded/`, policy configs (`policies/`), and SHA-256 manifests for checkpoints, datasets and every log file (`files.sha256`)
- `PROOF.md`: evidence index. Each claim is mapped to the log line that shows it.
- Datasets and checkpoints are archived outside git (`v6_results.tgz`, `v6_datasets.tgz`, `v6_ckpt_all.tar`) and identified by SHA-256 in `PROOF.md`.

Reproduce the analysis:

```
python v6/scripts/tq_v6_analysis.py v6/results/eval.csv v6/results
```

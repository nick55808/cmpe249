"""TeleopQ v6 step 1: per-factor policy ablation (the proposal's headline question), declared Nov 29, 2026, before any v6 run.
Each arm = ALL seeds of ONE single-factor condition of the v3 pool (only one factor degraded, the others clean):
  clean  : L0_Onone_J0   (no latency, no occlusion, no jitter)
  lat100 : L2_Onone_J0   (100 ms latency)         lat250 : L5_Onone_J0   (250 ms latency)
  occP   : L0_Opartial_J0 (partial occlusion)      occH   : L0_Oheavy_J0  (heavy occlusion)
  jit5   : L0_Onone_J5   (5 mm jitter)             jit15  : L0_Onone_J15  (15 mm jitter)
Then, as in v4/v5: Mimic 300 demos, BC-RNN 2000 epochs x training seeds 1-4, 50 rollouts (horizon 400, eval seed 101).
Usage: tq_v6_select.py scores.csv arms_v6.json"""
import sys, csv, json
rows = list(csv.DictReader(open(sys.argv[1])))
COND = {"clean": "L0_Onone_J0", "lat100": "L2_Onone_J0", "lat250": "L5_Onone_J0", "occP": "L0_Opartial_J0",
        "occH": "L0_Oheavy_J0", "jit5": "L0_Onone_J5", "jit15": "L0_Onone_J15"}
arms = {a: sorted(r["seed_id"] for r in rows if r["tag"] == t) for a, t in COND.items()}
assert all(arms.values()), arms
json.dump(arms, open(sys.argv[2], "w"), indent=1)
for a, v in arms.items(): print(a, len(v), ",".join(v))

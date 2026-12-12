"""TeleopQ v8 step 1: seed selection for the two baselines promised in the project outline but never
run as full curation arms (pre-declared Dec 12, 2026, before any v8 run).
Usage: tq_v8_select.py scores.csv arms_v8.json"""
import sys, csv, json
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1]))); ids = [r["seed_id"] for r in rows]
col = lambda k: np.array([float(r[k]) for r in rows])
def top(s, k):
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))[:k]]
arms = {
  "psd20": top(col("psd_hf"), 20),
  "knn20": top(col("knn"), 20),
}
json.dump(arms, open(sys.argv[2], "w"), indent=1)
for a, v in arms.items(): print(a, len(v), ",".join(v))

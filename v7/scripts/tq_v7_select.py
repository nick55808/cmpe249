"""TeleopQ v7 step 1: seed selection for the two confound-closing controls planned Dec 7
(random, matched-size; latency alone, no V, no S). Usage: tq_v7_select.py scores.csv arms_v7.json"""
import sys, csv, json
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1]))); ids = [r["seed_id"] for r in rows]
col = lambda k: np.array([float(r[k]) for r in rows])

rng = np.random.default_rng(2030)  # first unused seed in the house sequence (2026=v4, 2027-2029=v5)
random20 = list(rng.choice(ids, size=20, replace=False))

def top(s, k):
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))[:k]]
lat20 = top(-col("L"), 20)  # top-20 by z(-L) alone

arms = {"random20": random20, "lat20": lat20}
json.dump(arms, open(sys.argv[2], "w"), indent=1)
for a, v in arms.items(): print(a, len(v), ",".join(v))

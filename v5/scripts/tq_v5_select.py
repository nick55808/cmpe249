"""TeleopQ v5 step 1: seed selection for 5 new arms (pre-declared Nov 28, 2026, before any v5 run).
Motivation (from v4): q lost to Random (44% vs 93%); smoother seed sets gave worse policies; Random was a single draw.
Pool = the same 56 v3 seeds (v3/results/scores.csv); z-scores over the pool (population sd, same as v4).
  random2 : 10 seeds, numpy default_rng(2027)      -- is v4's Random (rng 2026) typical or lucky?
  random3 : 10 seeds, numpy default_rng(2028)
  vlS     : top-10 by z(V) - z(L) - z(S)            -- penalize "too smooth" survivor demos
  filt30  : drop the bottom 30% by z(V) - z(L) (keep top 39 of 56), then 10 at random, default_rng(2029)
  vl20    : top-20 by z(V) - z(L)                   -- larger curated set
Ties broken by seed_id. Usage: tq_v5_select.py scores.csv arms_v5.json"""
import sys, csv, json
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1]))); ids = [r["seed_id"] for r in rows]
col = lambda k: np.array([float(r[k]) for r in rows]); z = lambda x: (x - x.mean()) / x.std()
V, L, S = col("V"), col("L"), col("S")
def top(s, k):
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))[:k]]
vl = z(V) - z(L)
keep = top(vl, round(0.7 * len(ids)))
arms = {
  "random2": sorted(np.random.default_rng(2027).choice(ids, 10, replace=False).tolist()),
  "random3": sorted(np.random.default_rng(2028).choice(ids, 10, replace=False).tolist()),
  "vlS": top(vl - z(S), 10),
  "filt30": sorted(np.random.default_rng(2029).choice(sorted(keep), 10, replace=False).tolist()),
  "vl20": top(vl, 20),
}
json.dump(arms, open(sys.argv[2], "w"), indent=1)
for a, v in arms.items(): print(a, len(v), ",".join(v))

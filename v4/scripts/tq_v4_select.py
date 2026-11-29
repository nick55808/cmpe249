"""TeleopQ v4 step 1: choose the seed demos for each curation arm (pre-declared, Nov 23-24, 2026, before any v4 run).
Pool = the 56 v3 seeds (v3/results/scores.csv). Each arm except 'all' keeps K=10 seeds.
  random : 10 seeds drawn with numpy default_rng(2026)
  all    : all 56 seeds (no curation)
  smooth : top-10 by smoothness S (SPARC, higher = smoother)
  q      : top-10 by TeleopQ q = z(V) - z(L) + z(S)
  q_noV  : top-10 by z(S) - z(L)  (TeleopQ without visibility)
  vl     : top-10 by z(V) - z(L)  (7th arm, declared Nov 23 because v3 showed S ranks seeds backwards)
  oracle : top-10 by injected severity oracle = -(z(lat)+z(occ)+z(jit))
Ties are broken by seed_id (alphabetical), so the selection is deterministic.
Usage: tq_v4_select.py scores.csv arms.json"""
import sys, csv, json
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1])))
ids = [r["seed_id"] for r in rows]
col = lambda k: np.array([float(r[k]) for r in rows])
z = lambda x: (x - x.mean()) / x.std()
V, L, S = col("V"), col("L"), col("S")
scores = {"smooth": S, "q": col("q"), "q_noV": col("q_noV"), "vl": z(V) - z(L), "oracle": col("oracle")}
K = 10
def top(s):
    order = sorted(range(len(ids)), key=lambda i: (-s[i], ids[i]))
    return [ids[i] for i in order[:K]]
arms = {"random": sorted(np.random.default_rng(2026).choice(ids, K, replace=False).tolist()), "all": ids}
for name, s in scores.items():
    arms[name] = top(s)
json.dump(arms, open(sys.argv[2], "w"), indent=1)
for a, v in arms.items():
    print(a, len(v), ",".join(v) if len(v) <= K else "(all)")

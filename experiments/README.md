# Experiment arm selection

Every curation arm in this project is pre-declared by a small `tq_vN_select.py` script, committed before that version's run started, reading the pooled `scores.csv` (see `score/`) and writing an `arms_vN.json` of seed IDs per arm. This is a strict house convention: no arm's seed list is chosen after seeing that arm's results. The actual scripts live under each version's `vN/scripts/` folder on `main`; this file indexes what each one selects.

| Script | Folder | Arms selected |
|---|---|---|
| `tq_v4_select.py` | `v4/scripts/` | `q`, `smoothness`, `all` (56 seeds), `q_noV` (TeleopQ without visibility), `oracle`, `random` — 10 seeds each (56 for all-seeds) |
| `tq_v5_select.py` | `v5/scripts/` | random draw #2 (`rng=2027`), random draw #3 (`rng=2028`), `z(V)-z(S)-z(L)`, filter-bottom-30%-then-random (`rng=2029`), `vl20` = z(V)-z(L) top-20 |
| `tq_v6_select.py` | `v6/scripts/` | `clean`, `lat100`, `lat250`, `occP`, `occH`, `jit5`, `jit15` — single-factor arms drawn from the existing pool by condition tag, not by score |
| `tq_v7_select.py` | `v7/scripts/` | `random20` (`rng=2030`, matched-size control), `lat20` (top-20 by `z(-L)` alone) |
| `tq_v8_select.py` | `v8/scripts/` | `psd20` (top-20 by `psd_hf`), `knn20` (top-20 by `knn`) — the two literature baselines promised by the project outline but never run as full arms before v8 |

`tq_v8_select.py` in full, as a representative example of the convention (identical style to v4–v7):

```python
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
```

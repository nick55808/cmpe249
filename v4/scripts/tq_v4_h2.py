"""TeleopQ v4 analysis: H2 (does curation improve the trained policy?) and H3 (does visibility add value?).
Input: eval.csv (arm, train_seed, successes, rollouts, ...). Each arm: N training seeds x 50 rollouts (v4: seeds 1-2; v4b added seeds 3-4 for every arm).
Per arm we report each seed's rate, the pooled rate (100 rollouts) with a 95% Wilson interval, and the seed spread.
Comparisons (pre-declared): q vs random, q vs all, q vs smooth (H2); q vs q_noV and vl vs q_noV-free baseline (H3).
Difference CIs: bootstrap over (training seed, rollout) — resample seeds within arm, then rollouts within seed.
Usage: tq_v4_h2.py eval.csv OUTDIR"""
import sys, csv, json, os, math
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1]))); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
ORDER = ["random", "all", "smooth", "q", "q_noV", "vl", "oracle"]
NAME = {"random": "Random 10", "all": "All 56 seeds", "smooth": "Smoothness S", "q": "TeleopQ q",
        "q_noV": "TeleopQ without V", "vl": "z(V)-z(L)", "oracle": "Oracle (injected severity)"}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
arms = {}
for r in rows:
    if r["successes"] in ("", "NA"): continue
    arms.setdefault(r["arm"], []).append((int(r["train_seed"]), int(r["successes"]), int(r["rollouts"])))
rng = np.random.default_rng(0)
def boot(a, B=10000):
    seeds = arms[a]; res = np.empty(B)
    for b in range(B):
        pick = [seeds[i] for i in rng.integers(0, len(seeds), len(seeds))]
        res[b] = np.mean([rng.binomial(n, k / n) / n for _, k, n in pick])
    return res
NS = max(len(v) for v in arms.values())
summary = {}; lines = ["| Curation arm | " + " | ".join(f"Seed {i+1}" for i in range(NS)) + f" | Pooled ({NS*50} rollouts) | 95% Wilson CI | Seed spread |", "|---" * (NS + 4) + "|"]
for a in ORDER:
    if a not in arms: continue
    s = sorted(arms[a]); K = sum(k for _, k, _ in s); N = sum(n for _, _, n in s); lo, hi = wilson(K, N)
    rates = [k / n for _, k, n in s]
    summary[a] = dict(name=NAME[a], seed_rates=rates, pooled=K / N, ci=[lo, hi], spread=max(rates) - min(rates))
    lines.append(f"| {NAME[a]} | " + " | ".join(f"{x:.0%}" for x in rates) + f" | {K}/{N} = {K/N:.0%} | [{lo:.0%}, {hi:.0%}] | {max(rates)-min(rates):.0%} |")
B = {a: boot(a) for a in arms}
comps = [("q", "random", "H2: TeleopQ vs random"), ("q", "all", "H2: TeleopQ vs no curation"), ("q", "smooth", "H2: TeleopQ vs smoothness"),
         ("q", "q_noV", "H3: adding visibility to TeleopQ"), ("vl", "q", "post-v3 arm: z(V)-z(L) vs q"), ("oracle", "q", "oracle vs TeleopQ")]
lines += ["", "| Comparison | Difference in success rate | 95% bootstrap CI | Verdict |", "|---|---|---|---|"]
summary["comparisons"] = []
for a, b, label in comps:
    if a not in B or b not in B: continue
    d = B[a] - B[b]; lo, hi = np.percentile(d, [2.5, 97.5]); est = summary[a]["pooled"] - summary[b]["pooled"]
    v = "supported" if lo > 0 else ("reversed" if hi < 0 else "not resolved (CI includes 0)")
    summary["comparisons"].append(dict(label=label, a=a, b=b, diff=est, ci=[lo, hi], verdict=v))
    lines.append(f"| {label} | {est:+.0%} | [{lo:+.0%}, {hi:+.0%}] | {v} |")
sp = [summary[a]["spread"] for a in ORDER if a in summary]
lines += ["", f"Mean training-seed spread across arms: {np.mean(sp):.0%} (max {np.max(sp):.0%}). Bootstrap resamples training seeds, so seed noise widens the CIs."]
open(f"{out}/h2_table.md", "w").write("\n".join(lines) + "\n"); json.dump(summary, open(f"{out}/h2_results.json", "w"), indent=1)
print("\n".join(lines))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4)); xs = [a for a in ORDER if a in summary]
    for i, a in enumerate(xs):
        s = summary[a]; ax.errorbar(i, s["pooled"], yerr=[[s["pooled"] - s["ci"][0]], [s["ci"][1] - s["pooled"]]], fmt="o", color="#2b6cb0", capsize=4)
        ax.scatter(i + np.linspace(-0.18, 0.18, len(s["seed_rates"])), s["seed_rates"], marker="x", color="#888")
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([NAME[a] for a in xs], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1.02); ax.set_ylabel("Policy success rate (50 rollouts per seed)"); ax.set_title("v4: policy success by curation arm (dot = pooled, x = training seed)")
    ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig(f"{out}/h2_success_by_arm.png", dpi=150)
except Exception as e:
    print("plot skipped:", e)

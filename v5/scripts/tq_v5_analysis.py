"""TeleopQ v4+v5 combined analysis of policy success by seed-selection method.
Inputs: v4 eval.csv (7 arms x 4 training seeds) and v5 eval.csv (5 arms x 4 seeds); 50 rollouts per policy.
'Random (3 draws)' pools the three random 10-seed draws (v4 random rng 2026, v5 random2 rng 2027, random3 rng 2028): 12 policies.
Comparison CIs: bootstrap that resamples training seeds (policies) within each arm, then rollouts within each policy (10,000 reps).
Usage: tq_v5_analysis.py v4_eval.csv v5_eval.csv OUTDIR"""
import sys, csv, json, os, math
import numpy as np
out = sys.argv[3]; os.makedirs(out, exist_ok=True)
pol = {}
for f in sys.argv[1:3]:
    for r in csv.DictReader(open(f)):
        if r["successes"] in ("", "NA"): continue
        pol.setdefault(r["arm"], []).append((int(r["successes"]), int(r["rollouts"])))
pol["random_pooled"] = pol.get("random", []) + pol.get("random2", []) + pol.get("random3", [])
NAME = {"random": "Random draw #1 (v4)", "random2": "Random draw #2", "random3": "Random draw #3", "random_pooled": "Random, 3 draws pooled",
        "all": "All 56 seeds", "smooth": "Smoothness S", "q": "TeleopQ q = z(V)-z(L)+z(S)", "q_noV": "q without V: z(S)-z(L)",
        "vl": "z(V)-z(L)", "vlS": "z(V)-z(L)-z(S)", "vl20": "z(V)-z(L), 20 seeds", "filt30": "Drop bottom 30% by z(V)-z(L), then random",
        "oracle": "Oracle (injected severity)"}
ORDER = ["vlS", "vl", "vl20", "random_pooled", "random", "random2", "random3", "filt30", "q_noV", "oracle", "smooth", "all", "q"]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
rng = np.random.default_rng(0)
def boot(a, B=10000):
    P = pol[a]; res = np.empty(B)
    for b in range(B):
        pick = [P[i] for i in rng.integers(0, len(P), len(P))]
        res[b] = np.mean([rng.binomial(n, k / n) / n for k, n in pick])
    return res
S = {}
lines = ["| Method | Policies | Per-seed success | Pooled success | 95% Wilson CI |", "|---|---|---|---|---|"]
for a in ORDER:
    if a not in pol or not pol[a]: continue
    K = sum(k for k, _ in pol[a]); N = sum(n for _, n in pol[a]); lo, hi = wilson(K, N)
    rates = [k / n for k, n in pol[a]]
    S[a] = dict(name=NAME[a], n_policies=len(rates), seed_rates=rates, pooled=K / N, ci=[lo, hi])
    per = " / ".join(f"{x:.0%}" for x in rates) if len(rates) <= 4 else f"{len(rates)} policies, range {min(rates):.0%}-{max(rates):.0%}"
    lines.append(f"| {NAME[a]} | {len(rates)} | {per} | {K}/{N} = {K/N:.0%} | [{lo:.0%}, {hi:.0%}] |")
Bs = {a: boot(a) for a in S}
comps = [("q", "random_pooled", "TeleopQ q vs random (3 draws)"), ("vl", "random_pooled", "z(V)-z(L) vs random (3 draws)"),
         ("vlS", "random_pooled", "z(V)-z(L)-z(S) vs random (3 draws)"), ("vlS", "vl", "penalizing S vs dropping S"),
         ("vlS", "q", "z(V)-z(L)-z(S) vs q (sign of S)"), ("vl", "q", "z(V)-z(L) vs q"),
         ("vl20", "random_pooled", "z(V)-z(L) 20 seeds vs random (3 draws)"), ("vl20", "q", "z(V)-z(L) 20 seeds vs q"), ("filt30", "random_pooled", "score as filter vs random"), ("vl20", "vl", "20 vs 10 seeds (z(V)-z(L))"),
         ("q", "q_noV", "H3: adding V to q"), ("smooth", "random_pooled", "smoothness vs random")]
lines += ["", "| Comparison | Difference | 95% bootstrap CI | Verdict |", "|---|---|---|---|"]
S["comparisons"] = []
for a, b, label in comps:
    if a not in Bs or b not in Bs: continue
    d = Bs[a] - Bs[b]; lo, hi = np.percentile(d, [2.5, 97.5]); est = S[a]["pooled"] - S[b]["pooled"]
    v = "A better" if lo > 0 else ("B better" if hi < 0 else "not resolved (CI includes 0)")
    S["comparisons"].append(dict(label=label, a=a, b=b, diff=est, ci=[lo, hi], verdict=v))
    lines.append(f"| {label} | {est:+.0%} | [{lo:+.0%}, {hi:+.0%}] | {v} |")
dr = [S[a]["pooled"] for a in ("random", "random2", "random3") if a in S]
if dr: lines += ["", f"Random draw-to-draw: {', '.join(f'{x:.0%}' for x in dr)} (spread {max(dr)-min(dr):.0%}). A single random draw is not a reliable baseline."]
open(f"{out}/v4v5_table.md", "w").write("\n".join(lines) + "\n"); json.dump(S, open(f"{out}/v4v5_results.json", "w"), indent=1)
print("\n".join(lines))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    xs = [a for a in ORDER if a in S]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for i, a in enumerate(xs):
        s = S[a]; col = "#2b6cb0" if a in ("vl", "vlS", "vl20") else ("#888888" if a.startswith("random") else ("#c53030" if a in ("q", "smooth") else "#555555"))
        ax.errorbar(i, s["pooled"], yerr=[[s["pooled"] - s["ci"][0]], [s["ci"][1] - s["pooled"]]], fmt="o", color=col, capsize=4)
        ax.scatter(i + np.linspace(-0.2, 0.2, len(s["seed_rates"])), s["seed_rates"], marker="x", color="#aaa", s=14)
    rp = S.get("random_pooled", {}).get("pooled")
    if rp: ax.axhline(rp, ls="--", lw=1, color="#888"); ax.text(len(xs) - 0.5, rp + 0.01, "random (3 draws)", ha="right", fontsize=8, color="#666")
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([NAME[a] for a in xs], rotation=30, ha="right", fontsize=7.5)
    ax.set_ylim(0, 1.03); ax.set_ylabel("Policy success rate"); ax.grid(axis="y", alpha=.3)
    ax.set_title("v4+v5: policy success by seed-selection method (dot = pooled 95% CI, x = training seed)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/v4v5_success_by_method.png", dpi=150)
except Exception as e:
    print("plot skipped:", e)

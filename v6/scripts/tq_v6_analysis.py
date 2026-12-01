"""TeleopQ v6: per-factor ablation analysis.
Each arm = Mimic (300 demos) generated only from the seed demos of ONE condition,
4 BC-RNN training seeds x 50 rollouts. Compares each degraded condition to clean.
Usage: python tq_v6_analysis.py eval.csv outdir
"""
import csv, json, math, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
ORDER = ["clean", "lat100", "lat250", "occP", "occH", "jit5", "jit15"]
NAME = {"clean": "Clean (no degradation)", "lat100": "Latency 100 ms", "lat250": "Latency 250 ms",
        "occP": "Occlusion partial", "occH": "Occlusion heavy", "jit5": "Jitter 5", "jit15": "Jitter 15"}
FACTOR = {"clean": "-", "lat100": "L", "lat250": "L", "occP": "V", "occH": "V", "jit5": "S", "jit15": "S"}
# Mimic generation yield (successful / attempted), from progress.txt
GEN = {"clean": (305, 420), "lat100": (301, 460), "lat250": (301, 1124), "occP": (302, 478),
       "occH": (301, 748), "jit5": (301, 480), "jit15": (300, 485)}

pol = {a: [] for a in ORDER}
for r in csv.DictReader(open(src)):
    pol[r["arm"]].append((int(r["successes"]), int(r["rollouts"])))

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

rng = np.random.default_rng(0)
def boot(a, B=10000):
    """Hierarchical bootstrap: resample training seeds, then rollouts."""
    P = pol[a]; res = np.empty(B)
    for b in range(B):
        pick = [P[i] for i in rng.integers(0, len(P), len(P))]
        res[b] = np.mean([rng.binomial(n, k / n) / n for k, n in pick])
    return res

BS = {a: boot(a) for a in ORDER}
S = {}
lines = ["| Condition | Factor | Gen yield | Per-seed success | Pooled | 95% Wilson CI | Δ vs clean [95% boot CI] |",
         "|---|---|---|---|---|---|---|"]
for a in ORDER:
    K = sum(k for k, _ in pol[a]); N = sum(n for _, n in pol[a]); lo, hi = wilson(K, N)
    rates = [k / n for k, n in pol[a]]
    gk, gn = GEN[a]
    d = BS[a] - BS["clean"]
    dl, dh = np.percentile(d, [2.5, 97.5])
    S[a] = dict(name=NAME[a], factor=FACTOR[a], gen_yield=gk / gn, gen=[gk, gn], seed_rates=rates,
                pooled=K / N, ci=[lo, hi],
                delta_vs_clean=None if a == "clean" else [float(K / N - S["clean"]["pooled"]), float(dl), float(dh)])
    dtxt = "—" if a == "clean" else f"{100*(K/N - S['clean']['pooled']):+.1f} [{100*dl:+.0f}, {100*dh:+.0f}]"
    lines.append(f"| {NAME[a]} | {FACTOR[a]} | {100*gk/gn:.1f}% ({gk}/{gn}) | "
                 + " / ".join(f"{100*r:.0f}" for r in rates)
                 + f" | **{100*K/N:.1f}%** | [{100*lo:.0f}, {100*hi:.0f}] | {dtxt} |")

# Severity contrasts within a factor
extra = []
for hi_a, lo_a in [("lat250", "lat100"), ("occH", "occP"), ("jit15", "jit5")]:
    d = BS[hi_a] - BS[lo_a]; dl, dh = np.percentile(d, [2.5, 97.5])
    m = S[hi_a]["pooled"] - S[lo_a]["pooled"]
    S[f"{hi_a}_vs_{lo_a}"] = [float(m), float(dl), float(dh)]
    extra.append(f"- {NAME[hi_a]} vs {NAME[lo_a]}: {100*m:+.1f} pts [{100*dl:+.0f}, {100*dh:+.0f}]")

# Correlation between generation yield and policy success across conditions
gy = np.array([S[a]["gen_yield"] for a in ORDER]); ps = np.array([S[a]["pooled"] for a in ORDER])
from scipy.stats import spearmanr, pearsonr
rho = spearmanr(gy, ps).correlation; r = pearsonr(gy, ps)[0]
S["gen_vs_policy"] = dict(spearman=float(rho), pearson=float(r))

md = ["# TeleopQ v6 — per-factor ablation", "",
      "Each arm: Mimic 300 demos generated only from the seed demos of one condition; "
      "BC-RNN, 4 training seeds × 50 rollouts (horizon 400, eval seed 101, epoch 2000).", ""] + lines + [
      "", "Severity contrasts (higher vs lower level of the same factor):", ""] + extra + [
      "", f"Generation yield vs policy success across the 7 conditions: Spearman ρ = {rho:.2f}, Pearson r = {r:.2f}.", ""]
open(os.path.join(out, "v6_table.md"), "w").write("\n".join(md))
json.dump(S, open(os.path.join(out, "v6_results.json"), "w"), indent=2)

# Chart: policy success (bars, CI) + generation yield (dots)
fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=150)
col = {"-": "#6b7280", "L": "#c2410c", "V": "#1d4ed8", "S": "#047857"}
x = np.arange(len(ORDER))
for i, a in enumerate(ORDER):
    p = S[a]["pooled"] * 100; lo, hi = [v * 100 for v in S[a]["ci"]]
    ax.bar(i, p, 0.6, color=col[FACTOR[a]], alpha=0.85)
    ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], color="#111", capsize=4, lw=1)
    for rr in S[a]["seed_rates"]:
        ax.plot(i + rng.uniform(-0.15, 0.15), rr * 100, "o", ms=3, color="#111", alpha=0.5)
    ax.text(i, 2, f"{p:.1f}", ha="center", va="bottom", color="white", fontsize=9, fontweight="bold")
gl, = ax.plot(x, gy * 100, "D--", color="#111", ms=5, lw=1, label="Mimic generation yield")
ax.axhline(S["clean"]["pooled"] * 100, color="#6b7280", ls=":", lw=1)
ax.set_xticks(x); ax.set_xticklabels([NAME[a].replace(" (no degradation)", "") for a in ORDER], rotation=20, ha="right")
ax.set_ylabel("Success rate (%)"); ax.set_ylim(0, 105)
ax.set_title("TeleopQ v6: policy success by teleop degradation (bars, 95% CI) vs generation yield")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=col["-"], label="clean"), Patch(color=col["L"], label="latency (L)"),
                   Patch(color=col["V"], label="occlusion (V)"), Patch(color=col["S"], label="jitter (S)"),
                   gl], fontsize=8, loc="upper left", ncol=5, frameon=False, bbox_to_anchor=(0, -0.28))
fig.tight_layout(); fig.savefig(os.path.join(out, "v6_success_by_condition.png"), bbox_inches="tight")
print("\n".join(md))

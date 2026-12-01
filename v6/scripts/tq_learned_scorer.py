"""TeleopQ v6: learned scorer vs rule-based scores (closes the proposal's "rule-based vs learned" item). CPU only.
Data: the 56 v3 seeds (v3/results/scores.csv features + v3/results/merged.csv measured Mimic yield).
Features (all measured from the demo / operator log, none read from the injected settings):
  V, L, S, psd_hf, frozen_share, contact_events, knn, length
A) Predict each seed's yield. Models: ridge regression, random forest, gradient boosting.
   Cross-validation: leave-one-CONDITION-out (27 groups), so seeds from the same condition never appear in both train and test.
   Metric: Spearman rho of out-of-fold predictions with measured yield, 95% bootstrap CI (2000 resamples of seeds);
   compared with the rule-based scores q, z(V)-z(L), -L and the oracle on the same seeds (paired bootstrap of the difference).
B) Recover the injected ground truth: classify latency level (0/2/5 steps), occlusion (none/partial/heavy), jitter (0/5/15 mm)
   from the same features, same CV. Metric: balanced accuracy (chance = 33%).
Usage: tq_learned_scorer.py scores.csv merged.csv OUTDIR"""
import sys, os, csv, json
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
sc = {r["seed_id"]: r for r in csv.DictReader(open(sys.argv[1]))}
mg = {r["seed_id"]: r for r in csv.DictReader(open(sys.argv[2]))}
out = sys.argv[3]; os.makedirs(out, exist_ok=True)
ids = sorted(mg)
FEAT = ["V", "L", "S", "psd_hf", "frozen_share", "contact_events", "knn", "length"]
X = np.array([[float(sc[i][f]) for f in FEAT] for i in ids]); y = np.array([float(mg[i]["yield"]) for i in ids])
groups = np.array([sc[i]["tag"] for i in ids])
z = lambda v: (v - v.mean()) / v.std()
col = lambda k: np.array([float(sc[i][k]) for i in ids])
rule = {"TeleopQ q = z(V)-z(L)+z(S)": col("q"), "z(V)-z(L)": z(col("V")) - z(col("L")), "Latency alone (-L)": -col("L"),
        "Oracle (injected severity)": col("oracle")}
logo = LeaveOneGroupOut(); rng = np.random.default_rng(0); B = 2000
models = {"Ridge regression": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
          "Random forest": lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=0),
          "Gradient boosting": lambda: GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0)}
pred = {}
for name, mk in models.items():
    p = np.zeros(len(y))
    for tr, te in logo.split(X, y, groups):
        m = mk(); m.fit(X[tr], y[tr]); p[te] = m.predict(X[te])
    pred[name] = p
allsc = {**{f"Learned: {k}": v for k, v in pred.items()}, **{f"Rule: {k}": v for k, v in rule.items()}}
boots = {k: [] for k in allsc}
for _ in range(B):
    idx = rng.integers(0, len(y), len(y))
    for k, v in allsc.items(): boots[k].append(spearmanr(v[idx], y[idx])[0])
res = {}
lines = ["| Scorer | Spearman rho with yield (out-of-fold for learned) | 95% bootstrap CI |", "|---|---|---|"]
for k, v in allsc.items():
    r = spearmanr(v, y)[0]; lo, hi = np.nanpercentile(boots[k], [2.5, 97.5]); res[k] = dict(rho=r, ci=[lo, hi])
    lines.append(f"| {k} | {r:.3f} | [{lo:.3f}, {hi:.3f}] |")
best = max(pred, key=lambda k: spearmanr(pred[k], y)[0])
lines += ["", "| Comparison (paired bootstrap) | Difference in rho | 95% CI |", "|---|---|---|"]
for rk in ["TeleopQ q = z(V)-z(L)+z(S)", "z(V)-z(L)", "Latency alone (-L)"]:
    d = np.array(boots[f"Learned: {best}"]) - np.array(boots[f"Rule: {rk}"]); lo, hi = np.nanpercentile(d, [2.5, 97.5])
    est = res[f"Learned: {best}"]["rho"] - res[f"Rule: {rk}"]["rho"]; res[f"diff {best} - {rk}"] = dict(diff=est, ci=[lo, hi])
    lines.append(f"| {best} (learned) - {rk} | {est:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=0).fit(X, y)
imp = sorted(zip(FEAT, rf.feature_importances_), key=lambda t: -t[1]); res["rf_importance"] = imp
lines += ["", "Random-forest feature importance (fit on all 56 seeds): " + ", ".join(f"{f} {v:.2f}" for f, v in imp)]
# B) ground-truth recovery
truth = {"Latency level (0/2/5 steps)": np.array([sc[i]["latency_steps"] for i in ids]),
         "Occlusion (none/partial/heavy)": np.array([sc[i]["occlusion"] for i in ids]),
         "Jitter (0/5/15 mm)": np.array([sc[i]["jitter_mm"] for i in ids])}
lines += ["", "| Injected factor recovered from features | Balanced accuracy, logistic regression | Balanced accuracy, random forest | Chance |", "|---|---|---|---|"]
res["ground_truth"] = {}
for name, t in truth.items():
    accs = []
    for mk in (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
               lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=0)):
        p = np.empty(len(t), dtype=object)
        for tr, te in logo.split(X, t, groups):
            m = mk(); m.fit(X[tr], t[tr]); p[te] = m.predict(X[te])
        accs.append(balanced_accuracy_score(t, p.astype(str)))
    res["ground_truth"][name] = accs
    lines.append(f"| {name} | {accs[0]:.0%} | {accs[1]:.0%} | 33% |")
open(f"{out}/learned_scorer_table.md", "w").write("\n".join(lines) + "\n")
json.dump(res, open(f"{out}/learned_scorer_results.json", "w"), indent=1, default=float)
import csv as _c
with open(f"{out}/learned_scorer_oof_predictions.csv", "w", newline="") as f:
    w = _c.writer(f); w.writerow(["seed_id", "tag", "yield"] + list(pred))
    for j, i in enumerate(ids): w.writerow([i, groups[j], y[j]] + [f"{pred[k][j]:.4f}" for k in pred])
print("\n".join(lines))

"""End-to-end validation against ground truth. Every number printed here comes from running the code."""
import json, time, numpy as np
from simulator import *
from causal import *

t0 = time.time()
df0, nz, k = simulate_with_noise(4000, seed=1); export(df0, "data")
df = load_data("data/sensors.csv", "data/events.csv"); X = features(df)   # heterogeneous ingestion
G = discover(X); model = CausalModel(X, G); naive = NaiveModel(X)

learned = set(G.edges); sk = lambda E: {frozenset(e) for e in E}
res = {"edges_learned": len(learned),
       "skeleton_precision": len(sk(learned) & sk(TRUE_EDGES)) / len(sk(learned)),
       "skeleton_recall": len(sk(learned) & sk(TRUE_EDGES)) / len(sk(TRUE_EDGES)),
       "directed_precision": len(learned & TRUE_EDGES) / len(learned),
       "directed_recall": len(learned & TRUE_EDGES) / len(TRUE_EDGES)}
print("Learned edges:", sorted(learned)); print("Missing:", sorted(TRUE_EDGES - learned)); print("Extra:", sorted(learned - TRUE_EDGES))
print({a: round(b, 2) for a, b in res.items()})

# Correlation vs causation: lower vibration / power_draw by 30% (decoy sensors that merely correlate with failure)
test, nz2, k2 = simulate_with_noise(3000, seed=2); T = features(test); idx = np.arange(len(T))
base_true = true_risk(nz2, k2, {}, idx).mean()
for v in ["vibration", "power_draw", "core_temp"]:
    d = {v: -0.30}
    print(f"do({v} -30%): naive predicts {naive.risk(T,d).mean()-naive.risk(T).mean():+.4f} | "
          f"causal predicts {model.risk(T,d).mean()-model.risk(T).mean():+.4f} | TRUE {true_risk(nz2,k2,d,idx).mean()-base_true:+.4f}")
    res[f"do_{v}"] = dict(naive=float(naive.risk(T,d).mean()-naive.risk(T).mean()), causal=float(model.risk(T,d).mean()-model.risk(T).mean()), true=float(true_risk(nz2,k2,d,idx).mean()-base_true))

# Recommendations for individual high-risk states, checked against the true simulator
rk = model.risk(T); cand = np.where((rk > 0.4) & (rk < 0.85))[0]; hi = np.random.default_rng(0).choice(cand, 25, replace=False); rows = []
for i in hi:
    r = recommend(model, T.iloc[[i]], CONTROLLABLE, COST, target=0.05)
    true_before = float(true_risk(nz2, k2, {}, [i])[0]); true_after = float(true_risk(nz2, k2, r["deltas"], [i])[0])
    rows.append((r["risk_before"], r["risk_after"], true_before, true_after, r["cost"], r["reaches_target"], r["deltas"]))
a = np.array([x[:5] for x in rows], float)
res.update(states=len(rows), pred_before=a[:,0].mean(), pred_after=a[:,1].mean(), true_before=a[:,2].mean(), true_after=a[:,3].mean(),
           mean_abs_error_after=float(np.abs(a[:,1]-a[:,3]).mean()), mean_cost=a[:,4].mean())
print({k_: round(float(v), 3) for k_, v in res.items() if isinstance(v, (int, float, np.floating))})
print("Example:", rows[0][6], "| predicted", round(rows[0][0],3), "->", round(rows[0][1],3), "| true", round(rows[0][2],3), "->", round(rows[0][3],3))
json.dump({k_: (float(v) if not isinstance(v, dict) else v) for k_, v in res.items()}, open("validation_results.json", "w"), indent=2)
res["target_reached_rate"] = float(np.mean([x[5] for x in rows]))
i = hi[0]; r0 = recommend(model, T.iloc[[i]], CONTROLLABLE, COST); freq, ci = bootstrap(X, T.iloc[[i]], r0["deltas"], B=20)
res["bootstrap_min_true_edge_freq"] = float(min(freq.get(e, 0) for e in TRUE_EDGES)); res["risk_reduction_ci90"] = [float(c) for c in ci]
print("target reached:", res["target_reached_rate"], "| bootstrap min true-edge freq:", res["bootstrap_min_true_edge_freq"], "| reduction 90% CI:", [round(float(c),3) for c in ci])
dft, _, _ = simulate_with_noise(6000, seed=3, drift_at=3000); XD = features(dft)
cf = rolling_coefficients(XD, G, 1000, 500); print("drift detected:", detect_drift(cf))
json.dump({k_: (float(v) if not isinstance(v, (dict, list)) else v) for k_, v in res.items()}, open("validation_results.json", "w"), indent=2)
print("done in", round(time.time() - t0, 1), "s")

"""CausalTwin engine: ingestion -> causal discovery (PC) -> structural model ->
what-if simulation -> minimal-intervention recommender -> uncertainty + explanation."""
import numpy as np, pandas as pd, networkx as nx
from itertools import combinations, product
from scipy.stats import norm

SINK = "failure"
# Domain knowledge (time/physics order): drivers -> controls -> physical state -> sensors -> outcome
TIERS = {"ambient_temp": 0, "workload": 0, "maintenance_flag": 0, "oil_pressure": 0,
         "coolant_flow": 1, "core_temp": 2, "vibration": 3, "power_draw": 3, "failure": 4}


# ---------------- ingestion: time-series + event log ----------------
def load_data(sensors_csv, events_csv=None):
    df = pd.read_csv(sensors_csv, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if events_csv:
        ev = pd.read_csv(events_csv, parse_dates=["timestamp"])
        for etype, g in ev.groupby("event_type"):
            df[etype + "_flag"] = df["timestamp"].isin(g["timestamp"]).astype(float)
    return df


def features(df):
    return df.drop(columns=[c for c in ["timestamp"] if c in df]).astype(float)


# ---------------- causal discovery: PC algorithm (own implementation) ----------------
def _fisher_z_p(corr, n, x, y, S):
    idx = [x, y] + list(S)
    prec = np.linalg.pinv(corr[np.ix_(idx, idx)])
    r = np.clip(-prec[0, 1] / np.sqrt(prec[0, 0] * prec[1, 1]), -0.999999, 0.999999)
    z = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(max(n - len(S) - 3, 1))
    return 2 * (1 - norm.cdf(abs(z)))


def discover(df, alpha=0.01, max_depth=3):
    cols = list(df.columns); p = len(cols); n = len(df)
    corr = np.corrcoef(df.values.astype(float), rowvar=False)
    adj = {i: set(range(p)) - {i} for i in range(p)}; sep = {}
    for l in range(max_depth + 1):  # 1) skeleton via conditional-independence tests
        snap = {i: set(a) for i, a in adj.items()}
        for x, y in combinations(range(p), 2):
            if y not in adj[x]: continue
            done = False
            tmax = max(TIERS.get(cols[x], 2), TIERS.get(cols[y], 2))  # never condition on later-tier (descendant) variables
            for base in (snap[x] - {y}, snap[y] - {x}):
                base = {z for z in base if TIERS.get(cols[z], 2) <= tmax}
                if len(base) < l: continue
                for S in combinations(sorted(base), l):
                    if _fisher_z_p(corr, n, x, y, S) > alpha:
                        adj[x].discard(y); adj[y].discard(x); sep[(x, y)] = sep[(y, x)] = set(S)
                        done = True; break
                if done: break
    arrows = set()  # 2) orient: outcome is a sink, then v-structures (colliders), then Meek rules
    if SINK in cols:
        s = cols.index(SINK); arrows |= {(x, s) for x in adj[s]}
    for z in range(p):
        for x, y in combinations(sorted(adj[z]), 2):
            if y not in adj[x] and z not in sep.get((x, y), set()):
                for a in (x, y):
                    if (z, a) not in arrows: arrows.add((a, z))
    und = lambda a, b: b in adj[a] and (a, b) not in arrows and (b, a) not in arrows
    changed = True
    while changed:
        changed = False
        for a, b in list(arrows):
            for c in adj[b]:
                if c != a and c not in adj[a] and und(b, c): arrows.add((b, c)); changed = True
            for b2, c in list(arrows):
                if b2 == b and und(a, c): arrows.add((a, c)); changed = True
    G = nx.DiGraph(); G.add_nodes_from(cols)
    tier = lambda i: TIERS.get(cols[i], 2)
    for x, y in combinations(range(p), 2):
        if y not in adj[x]: continue
        if (x, y) in arrows: a, b, assumed = x, y, False
        elif (y, x) in arrows: a, b, assumed = y, x, False
        else: a, b, assumed = (x, y, True) if tier(x) <= tier(y) else (y, x, True)
        if tier(a) > tier(b): a, b, assumed = b, a, True  # physics/time ordering prior
        G.add_edge(cols[a], cols[b], assumed=assumed)
    return G


# ---------------- structural model + what-if simulator ----------------
def fit_logistic(X, y, l2=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[np.ones(len(X)), (X - mu) / sd]; w = np.zeros(Z.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-Z @ w)); W = p * (1 - p) + 1e-9
        step = np.linalg.solve((Z * W[:, None]).T @ Z + l2 * np.eye(len(w)), Z.T @ (y - p) - l2 * np.r_[0, w[1:]])
        w += step
        if np.abs(step).max() < 1e-8: break
    return w[0] - np.sum(w[1:] * mu / sd), w[1:] / sd


class CausalModel:
    """Linear structural equations on the learned graph + logistic failure model.
    Counterfactuals use abduction-action-prediction: keep each row's own noise,
    apply do(X := X*(1+delta)), and recompute only the descendants of X."""
    def __init__(self, df, G):
        self.G, self.cols = G, list(df.columns); self.order = list(nx.topological_sort(G))
        self.par = {n: list(G.predecessors(n)) for n in self.cols}; self.eq = {}
        for n in self.cols:
            if n != SINK and self.par[n]:
                A = np.c_[np.ones(len(df)), df[self.par[n]].values]
                self.eq[n] = np.linalg.lstsq(A, df[n].values, rcond=None)[0]
        sp = self.par[SINK]
        self.fail = fit_logistic(df[sp].values, df[SINK].values) if sp else (np.log(df[SINK].mean() / (1 - df[SINK].mean())), np.array([]))

    def _pred(self, n, v):
        b = self.eq[n]; return b[0] + sum(b[i + 1] * v[p] for i, p in enumerate(self.par[n]))

    def counterfactual(self, rows, deltas):
        obs = {c: rows[c].values.astype(float) for c in self.cols}; new = dict(obs); affected = set(deltas)
        for n in self.order:
            if n == SINK: continue
            if n in deltas: new[n] = obs[n] * (1 + deltas[n])
            elif n in self.eq and any(p in affected for p in self.par[n]):
                new[n] = self._pred(n, new) + (obs[n] - self._pred(n, obs)); affected.add(n)
        b0, coef = self.fail
        z = b0 + sum(c * new[p] for c, p in zip(coef, self.par[SINK]))
        return new, 1 / (1 + np.exp(-z))

    def risk(self, rows, deltas=None): return self.counterfactual(rows, deltas or {})[1]


class NaiveModel:
    """Conventional predictor: logistic regression on all sensors (correlation only)."""
    def __init__(self, df):
        self.f = [c for c in df if c != SINK]; self.b0, self.coef = fit_logistic(df[self.f].values, df[SINK].values)

    def risk(self, rows, deltas=None):
        X = rows[self.f].copy()
        for k, d in (deltas or {}).items(): X[k] = X[k] * (1 + d)
        return 1 / (1 + np.exp(-(self.b0 + X.values @ self.coef)))


def sensitivity(model, rows, delta=-0.10):
    base = model.risk(rows).mean()
    return {v: model.risk(rows, {v: delta}).mean() - base for v in rows.columns if v not in (SINK, "maintenance_flag")}


def recommend(model, rows, controllable, costs, target=0.05, step=0.025, max_change=0.4):
    """Smallest (cost-weighted) change to 1-2 controllable variables that brings risk <= target;
    if impossible, the change giving the lowest risk."""
    grid = [d for d in np.arange(-max_change, max_change + 1e-9, step) if abs(d) > 1e-9]
    before = float(model.risk(rows).mean()); cands = []
    for k in (1, 2):
        for combo in combinations(controllable, k):
            for ds in product(grid, repeat=k):
                dl = dict(zip(combo, [round(float(d), 4) for d in ds]))
                cands.append((sum(costs[v] * abs(d) for v, d in dl.items()), float(model.risk(rows, dl).mean()), dl))
    ok = [c for c in cands if c[1] <= target]
    cost, after, dl = min(ok, key=lambda c: c[0]) if ok else min(cands, key=lambda c: c[1])
    return dict(deltas=dl, risk_before=before, risk_after=after, cost=cost, reaches_target=bool(ok))


def explain(model, rows, deltas):
    new, r1 = model.counterfactual(rows, deltas); r0 = model.risk(rows); out = []
    for n in model.order:
        if n == SINK: continue
        ch = float((new[n] - rows[n].values).mean())
        if n in deltas: out.append(f"{n}: {deltas[n]*100:+.1f}% (intervention)")
        elif abs(ch) > 1e-6: out.append(f"{n} shifts by {ch:+.2f} (downstream effect)")
    out.append(f"failure risk: {r0.mean()*100:.1f}% -> {r1.mean()*100:.1f}%")
    return out


# ---------------- uncertainty + dynamic updating ----------------
def bootstrap(df, rows, deltas, B=30, seed=0, alpha=0.01):
    rng = np.random.default_rng(seed); freq = {}; red = []
    for _ in range(B):
        d = df.iloc[rng.integers(0, len(df), len(df))].reset_index(drop=True)
        G = discover(d, alpha); m = CausalModel(d, G)
        for e in G.edges: freq[e] = freq.get(e, 0) + 1
        red.append(float(m.risk(rows).mean() - m.risk(rows, deltas).mean()))
    return {e: c / B for e, c in freq.items()}, np.percentile(red, [5, 50, 95])


def rolling_coefficients(df, G, window=800, step=400):
    """Re-estimate every edge strength in sliding windows -> reveals when the system changes."""
    rows = []
    for s in range(0, len(df) - window + 1, step):
        w = df.iloc[s:s + window]; r = {"window_start": s}
        for n in G.nodes:
            ps = list(G.predecessors(n))
            if n != SINK and ps:
                beta = np.linalg.lstsq(np.c_[np.ones(len(w)), w[ps].values], w[n].values, rcond=None)[0]
                for p, b in zip(ps, beta[1:]): r[f"{p} -> {n}"] = b
        rows.append(r)
    return pd.DataFrame(rows).set_index("window_start")


def detect_drift(coefs, tol=0.4):
    base = coefs.iloc[0]; hits = []
    for c in coefs.columns:
        rel = (coefs[c] - base[c]).abs() / (abs(base[c]) + 1e-9)
        if (rel > tol).any(): hits.append((c, int(rel[rel > tol].index[0]), float(base[c]), float(coefs[c].iloc[-1])))
    return hits

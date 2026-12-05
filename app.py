import streamlit as st, numpy as np, pandas as pd, networkx as nx, matplotlib.pyplot as plt
from simulator import simulate_with_noise, true_risk, TRUE_EDGES, CONTROLLABLE, COST
from causal import *

st.set_page_config(page_title="CausalTwin", layout="wide")
st.title("CausalTwin: AI that discovers *why* a system is failing")
st.caption("Learns a causal graph from sensor + event data, simulates what-if interventions, and recommends the smallest fix.")

@st.cache_data
def make_data(n, drift):
    return simulate_with_noise(n, seed=7, drift_at=n // 2 if drift else None)

@st.cache_resource
def fit(_X, key):
    G = discover(_X); return G, CausalModel(_X, G), NaiveModel(_X)

# ---------------- data ----------------
src = st.sidebar.radio("Data source", ["Simulated machine (ground truth known)", "Upload CSVs"])
if src.startswith("Sim"):
    n = st.sidebar.slider("Rows (5-min readings)", 2000, 8000, 5000, 500)
    drift = st.sidebar.checkbox("Cooling pump degrades halfway (drift)", False)
    df, nz, k = make_data(n, drift); sim = True; ctrl = CONTROLLABLE; key = ("sim", n, drift)
else:
    f1 = st.sidebar.file_uploader("sensors.csv (timestamp, numeric sensors, binary 'failure')", type="csv")
    f2 = st.sidebar.file_uploader("events.csv (timestamp, event_type) - optional", type="csv")
    if not f1: st.info("Upload a sensors CSV, or switch to the simulated machine."); st.stop()
    df = load_data(f1, f2); nz = k = None; sim = False; key = ("up", f1.name, len(df))
    ctrl = st.sidebar.multiselect("Controllable variables", [c for c in features(df).columns if c != SINK])
    if not ctrl: st.info("Pick at least one controllable variable in the sidebar."); st.stop()
X = features(df)
win = st.sidebar.slider("Learn from latest N rows", 1000, len(X), len(X), 500)
costs = {v: COST.get(v, 1.0) for v in ctrl}
G, model, naive = fit(X.tail(win), key + (win,))
st.sidebar.metric("Rows", len(X)); st.sidebar.metric("Failure rate", f"{X[SINK].mean()*100:.1f}%")

risk_all = model.risk(X); cand = np.where(risk_all > 0.4)[0][-40:]
if len(cand) == 0: st.warning("No high-risk states found in this data."); st.stop()
i = st.sidebar.selectbox("Machine state to analyse", cand[::-1], format_func=lambda j: f"{df.timestamp[j]:%d %b %H:%M} - predicted risk {risk_all[j]*100:.0f}%")
state = X.iloc[[i]]

t1, t2, t3, t4 = st.tabs(["1. Causal graph", "2. What-if simulator", "3. Recommended fix", "4. Dynamic updating"])

with t1:
    tiers = {}
    for nd in G.nodes: tiers.setdefault(TIERS.get(nd, 2), []).append(nd)
    pos = {nd: (t, -j + len(v) / 2) for t, v in tiers.items() for j, nd in enumerate(v)}
    if SINK in pos: pos[SINK] = (pos[SINK][0], min(y for _, y in pos.values()))  # keep outcome clear of other edges
    fig, ax = plt.subplots(figsize=(11, 6))
    nx.draw_networkx_nodes(G, pos, node_color=["#d9534f" if nd == SINK else "#5b9bd5" for nd in G.nodes], node_size=3000, ax=ax)
    nx.draw_networkx_labels(G, pos, labels={nd: nd.replace("_", "\n") for nd in G.nodes}, font_size=8, font_color="white", ax=ax)
    for assumed in (False, True):
        el = [e for e in G.edges if G.edges[e]["assumed"] == assumed]
        col = ["#2e8b57" if (not sim or e in TRUE_EDGES) else "#d9534f" for e in el]
        nx.draw_networkx_edges(G, pos, edgelist=el, edge_color=col, style="dashed" if assumed else "solid", arrows=True, arrowsize=18, node_size=3000, width=2, connectionstyle="arc3,rad=0.15", ax=ax)
    ax.axis("off"); st.pyplot(fig)
    st.caption("Solid = orientation inferred from data. Dashed = orientation assumed from physical time-order. " + ("Green = matches the true simulator, red = wrong." if sim else ""))
    if sim:
        e = set(G.edges); st.success(f"Recovered {len(e & TRUE_EDGES)}/{len(TRUE_EDGES)} true causal edges; {len(e - TRUE_EDGES)} false edges.")
    st.subheader("Correlation vs causation")
    corr = X.corr()[SINK].drop(SINK); sens = sensitivity(model, X.tail(500), -0.10); nv = {v: naive.risk(X.tail(500), {v: -0.10}).mean() - naive.risk(X.tail(500)).mean() for v in sens}
    st.dataframe(pd.DataFrame({"correlation with failure": corr, "naive model: risk change if -10%": pd.Series(nv), "causal model: risk change if -10%": pd.Series(sens)}).loc[list(sens)].round(3), width="stretch")
    st.caption("A correlated sensor (e.g. vibration) looks important to a normal predictor, but changing it does nothing: the causal model sees it is only an effect of core temperature.")

with t2:
    st.write(f"Baseline predicted failure risk: **{risk_all[i]*100:.1f}%**")
    cols = st.columns(len(ctrl)); dl = {}
    for c, v in zip(cols, ctrl):
        d = c.slider(f"{v} change (%)", -40, 40, 0, 5, key=f"w_{v}")
        if d: dl[v] = d / 100
    new, r1 = model.counterfactual(state, dl)
    c1, c2, c3 = st.columns(3)
    c1.metric("Causal model: risk after", f"{r1[0]*100:.1f}%", f"{(r1[0]-risk_all[i])*100:+.1f} pts", delta_color="inverse")
    c2.metric("Naive model (correlation only)", f"{naive.risk(state, dl)[0]*100:.1f}%")
    if sim: c3.metric("Ground truth (simulator)", f"{true_risk(nz, k, dl, [i])[0]*100:.1f}%")
    st.write("**Why:**"); [st.write("- " + line) for line in explain(model, state, dl)]

with t3:
    target = st.slider("Target failure risk (%)", 1, 20, 5) / 100
    rec = recommend(model, state, ctrl, costs, target=target)
    d = rec["deltas"]
    st.subheader("Recommendation: " + ", ".join(f"{v} {x*100:+.1f}%" for v, x in d.items()))
    c1, c2 = st.columns(2)
    c1.metric("Predicted risk", f"{rec['risk_after']*100:.1f}%", f"{(rec['risk_after']-rec['risk_before'])*100:+.1f} pts", delta_color="inverse")
    if sim: c2.metric("Ground truth after applying fix", f"{true_risk(nz, k, d, [i])[0]*100:.1f}%")
    if not rec["reaches_target"]: st.warning("No allowed change reaches the target; showing the best mitigation.")
    [st.write("- " + line) for line in explain(model, state, d)]
    if st.button("Estimate confidence (bootstrap, ~10 s)"):
        freq, ci = bootstrap(X.tail(win), state, d, B=20)
        st.write(f"Risk reduction, 90% interval across resamples: **{ci[0]*100:.1f} to {ci[2]*100:.1f} points** (median {ci[1]*100:.1f}).")
        st.dataframe(pd.DataFrame([(a, b, f) for (a, b), f in sorted(freq.items(), key=lambda t: -t[1])], columns=["cause", "effect", "edge stability"]).round(2), width="stretch")

with t4:
    st.write("Edge strengths re-estimated in sliding windows. A change flags that the system's physics has shifted and the causal model must be re-learned.")
    cf = rolling_coefficients(X, G, 1000, 250); st.line_chart(cf)
    hits = detect_drift(cf)
    for e, w, b, a in hits: st.error(f"Drift in **{e}**: strength moved from {b:.2f} to {a:.2f} (first flagged at row {w}). Use the sidebar to re-learn from the latest rows.")
    if not hits: st.success("No significant change in causal strengths.")

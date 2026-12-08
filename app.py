import os, json
import streamlit as st, numpy as np, pandas as pd, networkx as nx, matplotlib.pyplot as plt
from simulator import simulate_with_noise, true_risk, TRUE_EDGES, CONTROLLABLE, COST
from causal import *

st.set_page_config(page_title="CausalTwin", page_icon="🧭", layout="wide")
st.markdown("""<style>
.stDeployButton, .stAppDeployButton, [data-testid="stAppDeployButton"], footer {display:none !important}
.block-container {padding-top:3.2rem; max-width:1250px}
.hero {background:linear-gradient(135deg,#1B2A41 0%,#0F8B8D 100%); border-radius:14px; padding:22px 28px; margin-bottom:14px}
.hero h1 {color:#fff; margin:0; font-size:2.1rem; padding:0} .hero p {color:#d5f2f2; margin:4px 0 0; font-size:1.05rem}
.kpi {background:#161b26; border:1px solid #263041; border-radius:12px; padding:12px 16px; margin-bottom:10px}
.kpi .l {color:#8aa0b8; font-size:.72rem; text-transform:uppercase; letter-spacing:.06em} .kpi .v {color:#fff; font-size:1.3rem; font-weight:700}
.act {background:#0f2a2b; border:1px solid #0F8B8D; border-left:6px solid #0F8B8D; border-radius:10px; padding:12px 16px; margin-bottom:8px; color:#fff; font-size:1.05rem}
.bar {background:#263041; border-radius:8px; height:20px; margin:4px 0 12px} .bar>div {height:100%; border-radius:8px}
.lbl {color:#8aa0b8; font-size:.85rem} .lbl b {color:#fff}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>CausalTwin</h1><p>AI that discovers <b>why</b> a system fails, then recommends the smallest fix that actually works.</p></div>', unsafe_allow_html=True)

def kpi(col, label, value): col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>', unsafe_allow_html=True)
def bar(label, p):
    c = "#2e8b57" if p < .1 else "#e0a800" if p < .3 else "#d9534f"
    return f'<div class="lbl">{label}: <b>{p*100:.1f}%</b></div><div class="bar"><div style="width:{min(p,1)*100:.1f}%;background:{c}"></div></div>'

@st.cache_data
def make_data(n, drift): return simulate_with_noise(n, seed=7, drift_at=n // 2 if drift else None)
@st.cache_resource
def fit(_X, key):
    G = discover(_X); return G, CausalModel(_X, G), NaiveModel(_X)

# ---------------- sidebar: data + controls ----------------
st.sidebar.header("Data")
src = st.sidebar.radio("Source", ["Simulated machine (ground truth known)", "Upload CSVs"])
if src.startswith("Sim"):
    n = st.sidebar.slider("Rows (5-min readings)", 2000, 8000, 5000, 500)
    drift = st.sidebar.checkbox("Cooling pump degrades halfway (drift)", False)
    df, nz, k = make_data(n, drift); sim = True; ctrl = CONTROLLABLE; key = ("sim", n, drift)
else:
    f1 = st.sidebar.file_uploader("sensors.csv (timestamp, numeric sensors, binary 'failure')", type="csv")
    f2 = st.sidebar.file_uploader("events.csv (timestamp, event_type), optional", type="csv")
    if not f1: st.info("Upload a sensors CSV, or switch to the simulated machine."); st.stop()
    df = load_data(f1, f2); nz = k = None; sim = False; key = ("up", f1.name, len(df))
    ctrl = st.sidebar.multiselect("Controllable variables", [c for c in features(df).columns if c != SINK])
    if not ctrl: st.info("Pick at least one controllable variable in the sidebar."); st.stop()
X = features(df)
win = st.sidebar.slider("Learn from latest N rows", 1000, len(X), len(X), 500)
costs = {v: COST.get(v, 1.0) for v in ctrl}
G, model, naive = fit(X.tail(win), key + (win,))
risk_all = model.risk(X); cand = np.where(risk_all > 0.4)[0][-40:]
if len(cand) == 0: st.warning("No high-risk states found in this data."); st.stop()
st.sidebar.header("Incident")
i = st.sidebar.selectbox("Machine state to analyse", cand[::-1], format_func=lambda j: f"{df.timestamp[j]:%d %b %H:%M} - risk {risk_all[j]*100:.0f}%")
target = st.sidebar.slider("Target failure risk (%)", 1, 20, 5) / 100
state = X.iloc[[i]]; rec = recommend(model, state, ctrl, costs, target=target); d = rec["deltas"]

# ---------------- shared analysis ----------------
risky = X[risk_all > 0.2] if (risk_all > 0.2).sum() > 50 else X.tail(500)
corr = X.corr()[SINK].drop(SINK); sens = sensitivity(model, risky, -0.20); lever = list(sens)
nv = {v: naive.risk(risky, {v: -0.20}).mean() - naive.risk(risky).mean() for v in lever}
tbl = pd.DataFrame({"correlation with failure": corr, "naive model": pd.Series(nv) * 100, "causal model": pd.Series(sens) * 100}).loc[lever]
if sim: tbl["ground truth"] = pd.Series({v: (true_risk(nz, k, {v: -0.20}, risky.index.values).mean() - true_risk(nz, k, {}, risky.index.values).mean()) * 100 for v in lever})
decoys = [v for v in lever if abs(corr[v]) > 0.2 and abs(sens[v]) < 0.01]
e = set(G.edges)
c1, c2, c3, c4 = st.columns(4)
kpi(c1, "Readings analysed", f"{len(X):,}"); kpi(c2, "Failure rate", f"{X[SINK].mean()*100:.1f}%")
kpi(c3, "Causal links recovered", f"{len(e & TRUE_EDGES)}/{len(TRUE_EDGES)} correct" if sim else f"{len(e)} found")
kpi(c4, "Misleading sensors flagged", ", ".join(decoys) or "none")

t1, t2, t3, t4, t5 = st.tabs(["Incident console", "Causal graph", "Correlation vs causation", "Monitoring and drift", "Method and validation"])

# ---------------- 1. incident console ----------------
with t1:
    a, b, c = st.columns([1.0, 1.5, 1.1], gap="large")
    with a:
        st.subheader("1. Machine state")
        st.caption(f"Reading at {df.timestamp[i]:%d %b %Y %H:%M}")
        m1, m2 = st.columns(2)
        for j, v in enumerate([x for x in ["core_temp", "coolant_flow", "oil_pressure", "workload", "ambient_temp", "vibration"] if x in X]):
            (m1 if j % 2 == 0 else m2).metric(v, f"{state[v].iloc[0]:.1f}")
        st.markdown(bar("Predicted failure risk now", rec["risk_before"]), unsafe_allow_html=True)
    with b:
        st.subheader("2. Recommended fix")
        for v, x in d.items():
            st.markdown(f'<div class="act">{"Increase" if x > 0 else "Reduce"} <b>{v}</b> by <b>{abs(x)*100:.1f}%</b></div>', unsafe_allow_html=True)
        st.markdown(bar("Risk before", rec["risk_before"]) + bar("Predicted risk after fix", rec["risk_after"]), unsafe_allow_html=True)
        if not rec["reaches_target"]: st.warning("No allowed change reaches the target; showing the best mitigation.")
        st.markdown("**Why this works**")
        st.markdown("\n".join("- " + line for line in explain(model, state, d)))
    with c:
        st.subheader("3. Verify")
        if sim:
            tr = true_risk(nz, k, d, [i])[0]
            st.metric("Simulator ground truth after fix", f"{tr*100:.1f}%", f"{(tr-rec['risk_after'])*100:+.1f} pts vs prediction", delta_color="off")
        else: st.caption("Ground truth is available only for the simulated machine.")
        if st.button("Estimate confidence (bootstrap, ~10 s)"):
            freq, ci = bootstrap(X.tail(win), state, d, B=20); st.session_state["boot"] = (freq, ci)
        if "boot" in st.session_state:
            ci = st.session_state["boot"][1]
            st.success(f"Risk reduction, 90% interval: {ci[0]*100:.1f} to {ci[2]*100:.1f} points")
    with st.expander("Try your own change (what-if simulator)"):
        cols = st.columns(len(ctrl)); dl = {}
        for cc, v in zip(cols, ctrl):
            x = cc.slider(f"{v} change (%)", -40, 40, 0, 5, key=f"w_{v}")
            if x: dl[v] = x / 100
        new, r1 = model.counterfactual(state, dl)
        w1, w2, w3 = st.columns(3)
        w1.metric("Causal model: risk after", f"{r1[0]*100:.1f}%", f"{(r1[0]-risk_all[i])*100:+.1f} pts", delta_color="inverse")
        w2.metric("Naive model (correlation only)", f"{naive.risk(state, dl)[0]*100:.1f}%")
        if sim: w3.metric("Ground truth", f"{true_risk(nz, k, dl, [i])[0]*100:.1f}%")
        for line in explain(model, state, dl): st.markdown("- " + line)

# ---------------- 2. causal graph ----------------
with t2:
    gcol, tcol = st.columns([1.2, 1.0], gap="large")
    with gcol:
        tiers = {}
        for nd in G.nodes: tiers.setdefault(TIERS.get(nd, 2), []).append(nd)
        pos = {nd: (t, -j + len(v) / 2) for t, v in tiers.items() for j, nd in enumerate(v)}
        if SINK in pos: pos[SINK] = (pos[SINK][0], min(y for _, y in pos.values()))
        fig, ax = plt.subplots(figsize=(10, 6)); fig.patch.set_alpha(0)
        ncol = ["#d9534f" if nd == SINK else "#e0a800" if nd in decoys else "#2f80b9" for nd in G.nodes]
        nx.draw_networkx_nodes(G, pos, node_color=ncol, node_size=3000, ax=ax)
        nx.draw_networkx_labels(G, pos, labels={nd: nd.replace("_", "\n") for nd in G.nodes}, font_size=8, font_color="white", ax=ax)
        for assumed in (False, True):
            el = [x for x in G.edges if G.edges[x]["assumed"] == assumed]
            col = ["#2e8b57" if (not sim or x in TRUE_EDGES) else "#d9534f" for x in el]
            nx.draw_networkx_edges(G, pos, edgelist=el, edge_color=col, style="dashed" if assumed else "solid", arrows=True, arrowsize=18, node_size=3000, width=2, connectionstyle="arc3,rad=0.15", ax=ax)
        ax.axis("off"); ax.margins(0.12); st.pyplot(fig)
        st.caption("Blue = sensor/cause, amber = misleading sensor (correlates with failure, no causal effect), red = failure. Solid arrow = direction inferred from data, dashed = assumed from physical time-order." + (" Green arrow = true link, red arrow = wrong link." if sim else ""))
    with tcol:
        st.markdown("**Learned causal strengths**")
        rows = []
        for x, y in G.edges:
            val = model.fail[1][model.par[SINK].index(x)] if y == SINK else model.eq[y][1 + model.par[y].index(x)]
            r = {"cause": x, "effect": y, "strength": round(float(val), 3), "direction": "assumed" if G.edges[x, y]["assumed"] else "from data"}
            if sim: r["true link"] = "yes" if (x, y) in TRUE_EDGES else "NO"
            rows.append(r)
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("Strength = change in the effect per unit change in the cause (for failure: change in log-odds).")

# ---------------- 3. correlation vs causation ----------------
with t3:
    st.subheader("Which levers really change failure risk?")
    st.caption("Effect of lowering each variable by 20% on at-risk states, in percentage points of failure risk.")
    cols_ = ["naive model", "causal model"] + (["ground truth"] if sim else [])
    st.bar_chart(tbl[cols_], height=330, stack=False, color=["#d9534f", "#0F8B8D", "#8aa0b8"][:len(cols_)])
    st.dataframe(tbl.round(2), width="stretch")
    st.info("A normal predictor is fooled by sensors that merely correlate with failure (it even claims that lowering power_draw raises risk), and it badly underestimates real levers such as workload and coolant_flow. The causal model matches the simulator.")

# ---------------- 4. monitoring ----------------
with t4:
    st.subheader("Predicted failure risk over time")
    st.line_chart(pd.DataFrame({"predicted risk (50-reading average)": pd.Series(risk_all).rolling(50).mean()}), height=220)
    st.subheader("Are the causal relationships changing?")
    st.caption("Every causal strength is re-estimated in sliding windows. A shift means the system's physics changed and the model should be re-learned (use 'Learn from latest N rows').")
    cf = rolling_coefficients(X, G, 1000, 250); st.line_chart((cf / cf.iloc[0] - 1) * 100, height=260)
    st.caption("Chart: change in each causal strength versus the first window, in %. Flat lines mean stable physics; a jump means the system changed.")
    hits = detect_drift(cf)
    for ed, w, b0, a0 in hits: st.error(f"Drift in **{ed}**: strength moved from {b0:.2f} to {a0:.2f} (first flagged near row {w}).")
    if not hits: st.success("No significant change in causal strengths.")

# ---------------- 5. method ----------------
with t5:
    st.subheader("How it works")
    st.markdown("""1. **Ingest** sensor time-series plus a maintenance event log.
2. **Discover** the causal graph with a from-scratch PC algorithm (conditional-independence tests, collider orientation, Meek rules, physical time-order prior).
3. **Model** cause and effect with structural equations on the learned graph.
4. **Simulate** what-if changes with counterfactual do-interventions (each reading keeps its own noise).
5. **Recommend** the cheapest change to controllable variables that reaches the target risk, with bootstrap confidence.
6. **Monitor** causal strengths over time to catch drift.""")
    if os.path.exists("validation_results.json"):
        v = json.load(open("validation_results.json")); st.subheader("Validation against ground truth (validate.py)")
        m = st.columns(4)
        m[0].metric("Causal links recovered", f"{v['directed_recall']*100:.0f}%"); m[1].metric("False links", f"{(1-v['directed_precision'])*100:.0f}%")
        m[2].metric("Predicted risk after fix", f"{v['pred_after']*100:.1f}%"); m[3].metric("True risk after fix", f"{v['true_after']*100:.1f}%")
    st.warning("Limits: validated on simulated, near-linear data with no hidden causes. Real systems are messier, and recommendations should be tested before use.")
    st.caption("Built with numpy, pandas, SciPy, NetworkX, Matplotlib and Streamlit. No pretrained models or external APIs. Developed with Claude (Anthropic) as a coding assistant.")

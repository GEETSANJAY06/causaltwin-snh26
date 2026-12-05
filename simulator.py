"""Ground-truth simulator of a machine (a known structural causal model).
Because WE define the true cause-and-effect rules, we can later check whether
the AI engine recovered them and whether its recommendations really work."""
import numpy as np, pandas as pd, os

COLS = ["ambient_temp", "workload", "maintenance_flag", "coolant_flow",
        "oil_pressure", "core_temp", "vibration", "power_draw", "failure"]
TRUE_EDGES = {("ambient_temp", "coolant_flow"), ("maintenance_flag", "coolant_flow"),
              ("ambient_temp", "core_temp"), ("workload", "core_temp"),
              ("coolant_flow", "core_temp"), ("core_temp", "vibration"),
              ("workload", "power_draw"), ("core_temp", "power_draw"),
              ("core_temp", "failure"), ("oil_pressure", "failure")}
CONTROLLABLE = ["coolant_flow", "oil_pressure", "workload"]
COST = {"coolant_flow": 1.0, "oil_pressure": 1.0, "workload": 2.0}  # throttling work is costlier
K_BEFORE, K_AFTER = 0.35, 0.15  # cooling effectiveness; drops after a pump degradation


def _noise(n, rng):
    return dict(ambient=rng.normal(25, 4, n), workload=np.clip(rng.normal(60, 15, n), 10, 100),
                maint=(rng.random(n) < 0.12).astype(float), coolant=rng.normal(0, 4, n),
                oil=rng.normal(40, 5, n), core=rng.normal(0, 2, n), vib=rng.normal(0, 0.3, n),
                power=rng.normal(0, 5, n), u=rng.random(n))


def _structural(nz, k, scales=None):
    s = scales or {}
    f = lambda name, val: val * (1 + s.get(name, 0.0))  # do(X): scale X's natural value
    ambient = f("ambient_temp", nz["ambient"]); workload = f("workload", nz["workload"])
    maint = nz["maint"]
    coolant = f("coolant_flow", 55 + 0.5 * (ambient - 25) + 12 * maint + nz["coolant"])
    oil = f("oil_pressure", nz["oil"])
    core = f("core_temp", 30 + 0.45 * workload + 0.5 * ambient - k * coolant + nz["core"])
    vib = f("vibration", 2 + 0.06 * core + nz["vib"])
    power = f("power_draw", 100 + 1.1 * workload + 0.5 * core + nz["power"])
    p = 1 / (1 + np.exp(-(-3.8 + 0.30 * (core - 47) - 0.12 * (oil - 40))))
    return dict(ambient_temp=ambient, workload=workload, maintenance_flag=maint, coolant_flow=coolant,
                oil_pressure=oil, core_temp=core, vibration=vib, power_draw=power,
                failure=(nz["u"] < p).astype(int), p=p)


def simulate_with_noise(n, seed=0, drift_at=None):
    rng = np.random.default_rng(seed); nz = _noise(n, rng)
    k = np.where(np.arange(n) >= drift_at, K_AFTER, K_BEFORE) if drift_at is not None else np.full(n, K_BEFORE)
    v = _structural(nz, k)
    df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=n, freq="5min"),
                       **{c: v[c] for c in COLS}})
    return df, nz, k


def true_risk(nz, k, scales, idx):
    """Ground-truth failure probability under do(scales) for the given rows."""
    sub = {key: val[idx] for key, val in nz.items()}
    return _structural(sub, k[idx], scales)["p"]


def export(df, folder):
    """Write heterogeneous inputs: sensor time-series CSV + separate event log CSV."""
    os.makedirs(folder, exist_ok=True)
    df.drop(columns="maintenance_flag").to_csv(f"{folder}/sensors.csv", index=False)
    ev = df.loc[df.maintenance_flag == 1, ["timestamp"]].assign(event_type="maintenance")
    ev.to_csv(f"{folder}/events.csv", index=False)

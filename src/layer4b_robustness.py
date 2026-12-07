"""Robustness for the one surprise result that survives the FDR correction in its own family (FinBERT surprise -> 24h USD move).
Checks: day-clustered errors (windows overlap), one event per day, split halves, winsorised outcome, permutation p-value."""
import numpy as np, pandas as pd, statsmodels.api as sm
from config import *
rng = np.random.default_rng(SEED)
import layer4_surprise as S4

def build():
    lab = pd.read_csv(LABELS / "truth_labels.csv.gz"); lab["ts"] = pd.to_datetime(lab.ts, utc=True, format="mixed")
    lab["fb_tone"] = lab.fb_neg - lab.fb_pos; lab["T0"] = lab.ts.dt.floor("h") + pd.Timedelta(hours=1)
    rel = lab[lab[[c for c in lab if c.startswith("tp_")]].sum(axis=1) > 0].sort_values("ts").copy()
    out = {}
    for c, nm in (("fb_tone", "sur_fb"), ("zs_esc", "sur_zs")):
        prev = rel[c].shift(1); rel[nm] = (rel[c] - prev.rolling(100, min_periods=30).mean()) / prev.rolling(100, min_periods=30).std()
    sur = rel.groupby("T0")[["sur_fb", "sur_zs"]].mean().reset_index()
    ev = pd.read_csv(PROC / "events_layer1.csv.gz"); ev["T0"] = pd.to_datetime(ev.T0, utc=True)
    return ev.merge(sur, on="T0", how="left")

ev = build(); rows = []
def fit(d, x, y, cluster=None, label=""):
    X = sm.add_constant((d[x] - d[x].mean()) / d[x].std())
    m = sm.OLS(d[y], X).fit(cov_type="cluster", cov_kwds={"groups": d.T0.dt.date.astype(str)}) if cluster else sm.OLS(d[y], X).fit(cov_type="HC1")
    rows.append({"check": label, "n": len(d), "beta_bp_per_sd": m.params.iloc[1], "t": m.tvalues.iloc[1], "p": m.pvalues.iloc[1]})
for x, nm in (("sur_fb", "FinBERT surprise"), ("sur_zs", "AI surprise")):
    d = ev.dropna(subset=[x, "y24"]).copy()
    fit(d, x, "y24", None, f"{nm}: baseline (HC1)")
    fit(d, x, "y24", True, f"{nm}: errors clustered by day")
    fit(d.sort_values("T0").groupby(d.T0.dt.date).head(1), x, "y24", None, f"{nm}: one event per day")
    mid = d.T0.median(); fit(d[d.T0 <= mid], x, "y24", None, f"{nm}: first half of sample"); fit(d[d.T0 > mid], x, "y24", None, f"{nm}: second half of sample")
    d2 = d.copy(); lo, hi = d2.y24.quantile([.02, .98]); d2["y24"] = d2.y24.clip(lo, hi); fit(d2, x, "y24", None, f"{nm}: outcome winsorised 2%/98%")
    b = np.corrcoef(d[x], d.y24)[0, 1]; sims = np.array([np.corrcoef(rng.permutation(d[x].values), d.y24)[0, 1] for _ in range(5000)])
    rows.append({"check": f"{nm}: permutation test (5,000 shuffles)", "n": len(d), "beta_bp_per_sd": np.nan, "t": np.nan, "p": float((np.abs(sims) >= abs(b)).mean())})
R = pd.DataFrame(rows); R.to_csv(TAB / "layer4b_robustness_y24.csv", index=False); print(R.round(3).to_string())

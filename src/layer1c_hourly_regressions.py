"""Layer 1c: hourly regressions of USD-basket reaction on text scores (diagnostic; whole 2025-26 sample).
Primary spec = all events with a market-relevant post. The tariff-only cut is EXPLORATORY and labelled as such.
HC1-robust SEs; Benjamini-Hochberg adjustment across all tests reported."""
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from config import *

ev = pd.read_csv(PROC / "events_layer1.csv.gz")
rel = ev[[c for c in ev if c.startswith("tp_")]].sum(axis=1) > 0
sets = {"all relevant events": ev[rel], "tariff-topic events (exploratory)": ev[ev.tp_tariff > 0]}
rows = []
for sname, d0 in sets.items():
    for y in ["evt_hour", "y1", "y4", "y24"]:
        for sc in ["zs_esc", "fb_tone", "dict_esc"]:
            d = d0[[y, sc]].dropna()
            if len(d) < 30 or d[sc].std() == 0: continue
            X = sm.add_constant((d[sc] - d[sc].mean()) / d[sc].std()); m = sm.OLS(d[y], X).fit(cov_type="HC1")
            rows.append({"sample": sname, "outcome": y, "score": sc, "n": len(d), "beta_bps_per_sd": m.params.iloc[1], "t": m.tvalues.iloc[1], "p": m.pvalues.iloc[1]})
R = pd.DataFrame(rows); R["p_BH_adj"] = multipletests(R.p, method="fdr_bh")[1]
R.to_csv(TAB / "layer1c_hourly_regressions.csv", index=False); print(R.round(3).to_string())

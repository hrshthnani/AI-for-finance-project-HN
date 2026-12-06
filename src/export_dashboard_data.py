"""Exports small CSVs for the dashboard (results/tables/dash_*.csv). Uses the same functions as the main analysis."""
import numpy as np, pandas as pd
import layer1_events as L1
import layer2_centralbank as L2
from config import *


def hourly():
    B = L1.load_basket()
    ev = pd.read_csv(PROC / "events_layer1.csv.gz")
    for c in ("T0", "t_entry"): ev[c] = pd.to_datetime(ev[c], utc=True)
    out = {}
    for name, col in {"AI score (zero-shot)": "zs_esc", "FinBERT": "fb_tone", "Word list": "dict_esc"}.items():
        pnl, _ = L1.walk_forward(ev, col, L1.H_PRIMARY, 2.0)
        out[name] = pd.Series(pnl, index=ev.t_entry).dropna()
    pos = L1.walk_forward(ev, "zs_esc", L1.H_PRIMARY, 0.0)[1]
    out["No text at all (drift)"] = pd.Series(L1.drift_baseline(ev, pos, L1.H_PRIMARY, 2.0), index=ev.t_entry).dropna()
    d = pd.DataFrame({k: v.groupby(v.index.normalize()).sum() for k, v in out.items()}).fillna(0).sort_index()
    wk = d.resample("W").sum().cumsum().round(1)
    wk.index = wk.index.strftime("%Y-%m-%d"); wk.index.name = "week"
    wk.to_csv(TAB / "dash_cum_pnl_hourly.csv")


def monthly():
    Sz, ret, carry, mom = L2.build("zs_tone"); Sd, _, _, _ = L2.build("dict_tone")
    Zt, Zd, Zc, Zm = L2.zs(Sz), L2.zs(Sd), L2.zs(carry), L2.zs(mom)
    strat = {"Carry (classic strategy)": Zc, "Momentum": Zm, "AI reads central banks": Zt}
    cur = {n: L2.portfolio(Z, ret)[0] for n, Z in strat.items()}
    idx = cur["AI reads central banks"].index
    d = pd.DataFrame({n: (1 + c.reindex(idx).fillna(0)).cumprod() * 100 for n, c in cur.items()}).round(2)
    d.index = d.index.strftime("%Y-%m-%d"); d.index.name = "month"
    d.to_csv(TAB / "dash_growth_monthly.csv")


def luck():
    a = pd.read_csv(TAB / "placebo_permutation.csv").iloc[0]; b = pd.read_csv(TAB / "layer2_placebo.csv").iloc[0]
    r = pd.read_csv(TAB / "layer1b_regressions_5min.csv")
    pd.DataFrame([
        {"test": "Trump posts, hourly trades", "real_result": a.obs_mean_bps_net2, "random_typical": a.placebo_mean, "p_value": a.p_value},
        {"test": "Central bank speeches, monthly", "real_result": b.obs_sharpe, "random_typical": b.placebo_mean, "p_value": b.p_value},
        {"test": "5-minute check (best of 27 tests, adjusted)", "real_result": np.nan, "random_typical": np.nan, "p_value": r.p_BH_adj.min()},
    ]).round(3).to_csv(TAB / "dash_luck_tests.csv", index=False)


if __name__ == "__main__":
    hourly(); monthly(); luck(); print("ok")

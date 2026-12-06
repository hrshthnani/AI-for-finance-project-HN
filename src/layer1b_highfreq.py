"""Layer 1b: minute-scale check on the most recent ~60 days (the only free intraday window at 5-min resolution).

For each market-relevant post at time t:
  t5          = floor_5min(t) + 5min      first price mark at/after the post is public
  reaction    = P(t5 + k) - P(floor_5min(t))   k = 0, 5, 30, 60 min  (DIAGNOSTIC: includes the first reaction)
  tradable    = P(t5 + k) - P(t5)              k = 5, 30, 60 min      (what a trader entering at t5 could earn)
We regress both on the AI escalation score (HC1 robust SEs) and on the benchmark scores, and report a latency decay.
Small sample => this is evidence about the mechanism, not a trading backtest.
"""
import time
import numpy as np, pandas as pd
import yfinance as yf
import statsmodels.api as sm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *


def get5m():
    out = {}
    for p in BASKET:
        f = RAW / f"{p}_5m.csv.gz"
        if not f.exists():
            for _ in range(3):
                d = yf.download({"EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "JPY=X", "USDCHF": "CHF=X",
                                 "USDCAD": "CAD=X", "AUDUSD": "AUDUSD=X"}[p], period="60d", interval="5m", progress=False, auto_adjust=False)
                if len(d): break
                time.sleep(2)
            if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
            d.index.name = "ts"; d.to_csv(f)
        d = pd.read_csv(f, index_col=0); d.index = pd.to_datetime(d.index, utc=True)
        s = d["Close"].astype(float).dropna(); s = s[~s.index.duplicated()].sort_index(); s.index = s.index + pd.Timedelta(minutes=5)
        out[p] = (USD_QUOTE[p] * np.log(s) * 1e4).diff()
    R = pd.concat(out, axis=1).sort_index()
    return R.mean(axis=1)[R.notna().sum(axis=1) >= 4].cumsum()


def px(B, t):
    i = B.index.searchsorted(t, side="right") - 1
    return (B.iloc[i], B.index[i]) if i >= 0 else (np.nan, None)


def run():
    B = get5m(); print("5m basket", B.index.min(), B.index.max(), len(B))
    lab = pd.read_csv(LABELS / "truth_labels.csv.gz"); lab["ts"] = pd.to_datetime(lab.ts, utc=True, format="mixed")
    lab["fb_tone"] = lab.fb_neg - lab.fb_pos
    rel = lab[[c for c in lab if c.startswith("tp_")]].sum(axis=1) > 0
    lab = lab[rel & (lab.ts >= B.index[0]) & (lab.ts <= B.index[-1] - pd.Timedelta(hours=2))].copy()
    rows = []
    for r in lab.itertuples():
        f5 = r.ts.floor("5min"); t5 = f5 + pd.Timedelta(minutes=5)
        pre, tp = px(B, f5); e, te = px(B, t5)
        if tp is None or (f5 - tp) > pd.Timedelta(minutes=10) or (te is None) or (t5 - te) > pd.Timedelta(minutes=10): continue  # market closed
        o = {"ts": r.ts, "zs_esc": r.zs_esc, "fb_tone": r.fb_tone, "dict_esc": r.dict_esc}
        for k in (0, 5, 30, 60): o[f"react{k}"] = px(B, t5 + pd.Timedelta(minutes=k))[0] - pre
        for k in (5, 30, 60): o[f"trade{k}"] = px(B, t5 + pd.Timedelta(minutes=k))[0] - e
        for d in (5, 15):
            ed = px(B, t5 + pd.Timedelta(minutes=d))[0]; o[f"trade60_delay{d}"] = px(B, t5 + pd.Timedelta(minutes=60 + d))[0] - ed
        rows.append(o)
    E = pd.DataFrame(rows); E.to_csv(PROC / "events_layer1b_5min.csv.gz", index=False)
    print("5-min events (market open, relevant posts):", len(E), E.ts.min(), E.ts.max())
    res = []
    for y in ["react0", "react5", "react30", "react60", "trade5", "trade30", "trade60", "trade60_delay5", "trade60_delay15"]:
        for sc in ["zs_esc", "fb_tone", "dict_esc"]:
            d = E[[y, sc]].dropna(); d = d[d[sc] != 0] if sc == "dict_esc" else d
            if len(d) < 20: continue
            X = sm.add_constant((d[sc] - d[sc].mean()) / d[sc].std()); m = sm.OLS(d[y], X).fit(cov_type="HC1")
            res.append({"outcome": y, "score": sc, "n": len(d), "beta_bps_per_sd": m.params.iloc[1], "t": m.tvalues.iloc[1], "p": m.pvalues.iloc[1]})
    R = pd.DataFrame(res)
    from statsmodels.stats.multitest import multipletests
    R["p_BH_adj"] = multipletests(R.p, method="fdr_bh")[1]      # 27 tests -> control the false-discovery rate
    R.to_csv(TAB / "layer1b_regressions_5min.csv", index=False); print(R.round(3).to_string())
    # quintile-style figure: mean reaction path for top/bottom escalation terciles
    hi, lo = E[E.zs_esc >= E.zs_esc.quantile(.8)], E[E.zs_esc <= E.zs_esc.quantile(.2)]
    ks = [0, 5, 30, 60]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for sub, nm, c in ((hi, "Top-quintile escalation", "tab:red"), (lo, "Bottom-quintile (de-escalation)", "tab:blue")):
        m = [sub[f"react{k}"].mean() for k in ks]; se = [sub[f"react{k}"].std() / np.sqrt(len(sub)) for k in ks]
        ax.errorbar(ks, m, yerr=1.96 * np.array(se), color=c, marker="o", capsize=3, label=f"{nm} (n={len(sub)})")
    ax.axhline(0, color="k", lw=.5); ax.set_xlabel("Minutes after first price mark post-publication"); ax.set_ylabel("USD basket move (bps)")
    ax.legend(frameon=False, fontsize=8); ax.set_title("5-min reaction, last ~60 days"); fig.tight_layout(); fig.savefig(FIG / "layer1b_reaction_5min.png", dpi=160)


if __name__ == "__main__":
    run()

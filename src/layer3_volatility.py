"""Volatility tests (supervisor feedback: do posts, speeches and geopolitics predict VOLATILITY rather than direction?).

V1  Trump posts, hourly.  Outcome = realised USD-basket volatility over the 4 hours after entry (sum of |hourly moves|, bp).
    Regress log(RV_next4h) on [relevant-post dummy | AI alarm score] with controls: log(RV of previous 24h) and hour-of-day dummies.
    Panel = every hour in the sample (event hours are those with a relevant post). HC1 errors.
V2  Central bank speeches, daily.  Outcome = |return| of the speaking bank's currency pair on the speech day and the next day, divided by the pair's
    trailing 60-day mean |return| (1.0 = a normal day). Tested vs 1.0 and vs the AI hawk/dove "intensity" |tone surprise|.
V3  Geopolitical risk (GPR), daily.  Does yesterday's GPR predict next-5-day realised USD-basket volatility beyond trailing volatility (HAR-style)?
"""
import numpy as np, pandas as pd, statsmodels.api as sm
import layer1_events as L1
import layer2_centralbank as L2
from config import *


def v1_posts():
    B = L1.load_basket(); r = B.diff().abs().dropna()
    hr = r.copy(); hr.index = hr.index.floor("h")
    hr = hr.groupby(level=0).sum()                                    # |move| per hour stamped at end-hour
    full = hr.reindex(pd.date_range(hr.index.min(), hr.index.max(), freq="h", tz="UTC"))
    open_ = full.notna() & (full > 0)
    rv_next = full.shift(-1).rolling(4, min_periods=4).sum().shift(-3)  # hours T+1..T+4  (entry at T)
    rv_prev = full.rolling(24, min_periods=12).sum()
    lab = pd.read_csv(LABELS / "truth_labels.csv.gz"); lab["ts"] = pd.to_datetime(lab.ts, utc=True, format="mixed")
    rel = lab[lab[[c for c in lab if c.startswith("tp_")]].sum(axis=1) > 0].copy()
    rel["T0"] = rel.ts.dt.floor("h") + pd.Timedelta(hours=1)
    ev = rel.groupby("T0").agg(zs_esc=("zs_esc", "mean"), n=("id", "count"))
    D = pd.DataFrame({"rv_next": rv_next, "rv_prev": rv_prev}).join(ev)
    D = D[open_ & (D.rv_next > 0) & (D.rv_prev > 0)].dropna(subset=["rv_next", "rv_prev"])
    D["post"] = D.n.notna().astype(int); D["n"] = D.n.fillna(0); D["alarm"] = D.zs_esc.fillna(0).clip(lower=0)
    D["abs_esc"] = D.zs_esc.abs().fillna(0)
    D["ly"], D["lp"] = np.log(D.rv_next), np.log(D.rv_prev)
    hod = pd.get_dummies(D.index.hour, prefix="h", drop_first=True).set_index(D.index).astype(float)
    dow = pd.get_dummies(D.index.dayofweek, prefix="d", drop_first=True).set_index(D.index).astype(float)
    rows = []
    for name, cols in {"any relevant post in the hour": ["post"], "AI escalation intensity |score| (events only)": ["abs_esc"]}.items():
        d = D if cols == ["post"] else D[D.post == 1]
        X = sm.add_constant(pd.concat([d[cols + ["lp"]], hod.loc[d.index], dow.loc[d.index]], axis=1))
        m = sm.OLS(d.ly, X).fit(cov_type="HC1")
        rows.append({"test": "V1 posts -> next-4h USD volatility", "predictor": name, "n": int(len(d)), "effect_%": 100 * (np.exp(m.params[cols[0]]) - 1),
                     "t": m.tvalues[cols[0]], "p": m.pvalues[cols[0]]})
    # effect of a post: raw ratio too
    ratio = D[D.post == 1].rv_next.mean() / D[D.post == 0].rv_next.mean()
    print("raw mean RV next4h ratio, post hours / other hours:", round(ratio, 3))
    return rows


def v2_speeches():
    lab = pd.read_csv(LABELS / "bis_labels.csv.gz", parse_dates=["pub"])
    px = {}
    for ccy, pair in L2.CCY.items():
        d = pd.read_csv(RAW / f"{pair}_daily.csv.gz", index_col=0); d.index = pd.to_datetime(d.index, utc=True).tz_localize(None).normalize()
        s = d.Close.astype(float).dropna(); px[ccy] = s[~s.index.duplicated()]
    rows = []; recs = []
    lab["ccy"] = lab.cb.map(L2.CB2CCY)
    lab = lab[lab.ccy.isin(px)].copy()
    # surprise = tone minus the bank's own trailing mean of previous 10 speeches (known before the speech)
    lab = lab.sort_values("pub")
    lab["surprise"] = lab.zs_tone - lab.groupby("ccy").zs_tone.transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
    for r in lab.itertuples():
        s = px[r.ccy]; ret = np.log(s).diff().abs()
        base = ret.rolling(60, min_periods=40).mean().shift(1)
        i = s.index.searchsorted(r.pub)
        if i < 62 or i + 1 >= len(s): continue
        recs.append({"ccy": r.ccy, "pub": r.pub, "ratio_d0": ret.iloc[i] / base.iloc[i], "ratio_d01": ret.iloc[i:i + 2].mean() / base.iloc[i],
                     "abs_surprise": abs(r.surprise) if pd.notna(r.surprise) else np.nan})
    R = pd.DataFrame(recs)
    # control = EVERY day of the same pair, same definition (ratio of |move| to trailing 60-day mean |move|); a log ratio is not centred on 0,
    # so speech days are compared with all days, not with 0
    ctrl = {}
    for ccy, s in px.items():
        ret = np.log(s).diff().abs(); base = ret.rolling(60, min_periods=40).mean().shift(1)
        r0 = (ret / base); r01 = (ret.rolling(2).mean().shift(-1) / base)
        ctrl[ccy] = pd.DataFrame({"r0": r0, "r01": r01}).replace([np.inf, -np.inf], np.nan).dropna()
        ctrl[ccy] = ctrl[ccy][ctrl[ccy].index >= "2018-01-01"]
    C = pd.concat(ctrl.values())
    import scipy.stats as st
    for col, cc, lab_ in (("ratio_d0", "r0", "speech day"), ("ratio_d01", "r01", "speech day + next day")):
        x = np.log(R[col][R[col] > 0].dropna()); y = np.log(C[cc][C[cc] > 0])
        t, p = st.ttest_ind(x, y, equal_var=False)
        rows.append({"test": "V2 speeches -> pair |move| vs ordinary days", "predictor": f"any G10 speech ({lab_})", "n": int(len(x)),
                     "effect_%": 100 * (np.exp(x.mean() - y.mean()) - 1), "t": t, "p": p})
    d = R.dropna(subset=["abs_surprise", "ratio_d01"]); d = d[d.ratio_d01 > 0]
    m = sm.OLS(np.log(d.ratio_d01), sm.add_constant((d.abs_surprise - d.abs_surprise.mean()) / d.abs_surprise.std())).fit(cov_type="HC1")
    rows.append({"test": "V2 speeches -> pair |move| vs ordinary days", "predictor": "|tone surprise| (1 SD)", "n": int(len(d)),
                 "effect_%": 100 * (np.exp(m.params.iloc[1]) - 1), "t": m.tvalues.iloc[1], "p": m.pvalues.iloc[1]})
    return rows


def v3_gpr():
    px = {}
    for p in BASKET:
        d = pd.read_csv(RAW / f"{p}_daily.csv.gz", index_col=0); d.index = pd.to_datetime(d.index, utc=True).tz_localize(None).normalize()
        s = d.Close.astype(float).dropna(); px[p] = USD_QUOTE[p] * np.log(s[~s.index.duplicated()])
    ret = pd.DataFrame(px).diff().mean(axis=1).dropna() * 1e4                 # USD-basket daily return, bp
    a = ret.abs()
    g = pd.read_excel(RAW / "gpr_daily.xls"); g["date"] = pd.to_datetime(g["date"]); g = g.set_index("date")["GPRD"].dropna()
    D = pd.DataFrame({"rv_next5": a.shift(-1).rolling(5).sum().shift(-4), "rv_prev5": a.rolling(5).sum(), "rv_prev22": a.rolling(22).sum()})
    D["gpr"] = g.reindex(D.index, method="ffill").shift(1)                    # GPR known at end of previous day
    D["gpr_chg"] = np.log(D.gpr) - np.log(D.gpr.rolling(60).mean())           # surprise vs own recent level
    D = D.dropna(); D = D[D.index >= "2018-01-01"]
    rows = []
    for name, col in (("GPR level (yesterday)", "gpr"), ("GPR relative to own 60-day average", "gpr_chg")):
        z = (D[col] - D[col].mean()) / D[col].std()
        X = sm.add_constant(pd.DataFrame({"x": z, "lp5": np.log(D.rv_prev5), "lp22": np.log(D.rv_prev22)}))
        m = sm.OLS(np.log(D.rv_next5), X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        rows.append({"test": "V3 geopolitics -> next-5-day USD volatility", "predictor": name + " (1 SD)", "n": int(len(D)),
                     "effect_%": 100 * (np.exp(m.params["x"]) - 1), "t": m.tvalues["x"], "p": m.pvalues["x"]})
    return rows


if __name__ == "__main__":
    rows = v1_posts() + v2_speeches() + v3_gpr()
    R = pd.DataFrame(rows)
    from statsmodels.stats.multitest import multipletests
    R["p_BH_adj"] = multipletests(R.p, method="fdr_bh")[1]
    R.to_csv(TAB / "layer3_volatility.csv", index=False); print(R.round(3).to_string())

"""Surprise tests (supervisor feedback: raw tone may be the wrong thing; markets react to what is NEW relative to what was expected).

NOTE ON HONESTY: these specifications were added AFTER the first (raw-tone) results and after supervisor feedback, so they are labelled
post-hoc/exploratory in the paper. Direction is fixed ex ante (escalation -> USD up, hawkish surprise -> currency up); only 2 definitions of
'expected' are used (trailing average of the previous 100 relevant posts / previous 10 speeches of the same bank) and all p-values are reported.

S1  Trump posts: surprise = score - mean(previous 100 relevant posts' scores), divided by their std (all strictly BEFORE the post).
    Hourly regressions on USD-basket reaction + the same walk-forward strategy.
S2  Speeches: surprise = tone - mean(previous 10 speeches of the same bank). Daily event study: currency return (close before speech -> close
    next day), regressed on raw tone and on surprise.
"""
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import layer1_events as L1
import layer2_centralbank as L2
from config import *


def s1_posts():
    lab = pd.read_csv(LABELS / "truth_labels.csv.gz"); lab["ts"] = pd.to_datetime(lab.ts, utc=True, format="mixed")
    lab["fb_tone"] = lab.fb_neg - lab.fb_pos
    rel = lab[lab[[c for c in lab if c.startswith("tp_")]].sum(axis=1) > 0].sort_values("ts").copy()
    for c, nm in (("zs_esc", "sur_zs"), ("fb_tone", "sur_fb"), ("dict_esc", "sur_dict")):
        prev = rel[c].shift(1)
        mu, sd = prev.rolling(100, min_periods=30).mean(), prev.rolling(100, min_periods=30).std()
        rel[nm] = (rel[c] - mu) / sd
    rel["T0"] = rel.ts.dt.floor("h") + pd.Timedelta(hours=1)
    sur = rel.groupby("T0")[["sur_zs", "sur_fb", "sur_dict"]].mean()
    ev = pd.read_csv(PROC / "events_layer1.csv.gz")
    for c in ("T0", "t_entry"): ev[c] = pd.to_datetime(ev[c], utc=True)
    ev = ev.merge(sur.reset_index(), on="T0", how="left")
    rows = []
    for y in ["evt_hour", "y1", "y4", "y24"]:
        for sc, nm in (("sur_zs", "AI surprise"), ("sur_fb", "FinBERT surprise"), ("sur_dict", "word-list surprise")):
            d = ev[[y, sc]].dropna()
            X = sm.add_constant((d[sc] - d[sc].mean()) / d[sc].std()); m = sm.OLS(d[y], X).fit(cov_type="HC1")
            rows.append({"test": "S1 posts: surprise -> USD move", "predictor": nm, "outcome": y, "n": len(d), "beta_bp_per_sd": m.params.iloc[1], "t": m.tvalues.iloc[1], "p": m.pvalues.iloc[1]})
    # walk-forward trading on surprise (4h hold)
    wf = []
    for sc, nm in (("sur_zs", "AI surprise"), ("sur_fb", "FinBERT surprise"), ("sur_dict", "word-list surprise")):
        e = ev.dropna(subset=[sc]).reset_index(drop=True)
        for cost in (0.0, 2.0):
            r = L1.stats(e, L1.walk_forward(e, sc, L1.H_PRIMARY, cost)[0], nm); r["cost_bps"] = cost; wf.append(r)
    pd.DataFrame(wf).to_csv(TAB / "layer4_surprise_walkforward.csv", index=False)
    print(pd.DataFrame(wf)[["model", "cost_bps", "n_trades", "mean_bps", "t_stat", "sharpe_ann"]].round(2).to_string())
    return rows


def s2_speeches():
    lab = pd.read_csv(LABELS / "bis_labels.csv.gz", parse_dates=["pub"]).sort_values("pub")
    lab["ccy"] = lab.cb.map(L2.CB2CCY)
    lab["surprise"] = lab.zs_tone - lab.groupby("ccy").zs_tone.transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
    lab["surprise_dict"] = lab.dict_tone - lab.groupby("ccy").dict_tone.transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
    px = {}
    for ccy, pair in L2.CCY.items():
        d = pd.read_csv(RAW / f"{pair}_daily.csv.gz", index_col=0); d.index = pd.to_datetime(d.index, utc=True).tz_localize(None).normalize()
        s = d.Close.astype(float).dropna(); s = s[~s.index.duplicated()]
        px[ccy] = -USD_QUOTE[pair] * np.log(s) * 1e4                         # currency value in USD (bp, log): up = currency stronger
    P = pd.DataFrame(px)
    P["USD"] = -P.mean(axis=1)                                               # USD vs the 9 others (equal weight): up = USD stronger
    recs = []
    for r in lab.itertuples():
        if r.ccy not in P: continue
        s = P[r.ccy].dropna(); i = s.index.searchsorted(r.pub)
        if i < 1 or i + 1 >= len(s): continue
        recs.append({"ccy": r.ccy, "pub": r.pub, "ret": s.iloc[i + 1] - s.iloc[i - 1], "tone": r.zs_tone, "surprise": r.surprise,
                     "tone_dict": r.dict_tone, "surprise_dict": r.surprise_dict})
    R = pd.DataFrame(recs)
    rows = []
    for col, nm in (("tone", "AI raw tone"), ("surprise", "AI tone surprise"), ("tone_dict", "word-list raw tone"), ("surprise_dict", "word-list tone surprise")):
        d = R.dropna(subset=[col])
        X = sm.add_constant((d[col] - d[col].mean()) / d[col].std()); m = sm.OLS(d.ret, X).fit(cov_type="HC1")
        rows.append({"test": "S2 speeches: hawkish -> currency up, 2-day move", "predictor": nm, "outcome": "ret_2day_bp", "n": len(d),
                     "beta_bp_per_sd": m.params.iloc[1], "t": m.tvalues.iloc[1], "p": m.pvalues.iloc[1]})
    return rows


if __name__ == "__main__":
    rows = s1_posts() + s2_speeches()
    R = pd.DataFrame(rows); R["p_BH_adj"] = multipletests(R.p, method="fdr_bh")[1]
    R.to_csv(TAB / "layer4_surprise.csv", index=False)
    pd.set_option("display.width", 200); print(R.round(3).to_string())

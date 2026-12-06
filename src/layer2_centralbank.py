"""Layer 2 (slow signal): hawkish/dovish tone of G10 central bank speeches as a monthly cross-sectional currency signal.

Design (no fitted parameters => no look-ahead through estimation; the economic sign is fixed ex ante: hawkish => currency up)
- Speech date = date parsed from the BIS URL (the CSV 'date' column was found unreliable).
- Signal at month-end M for currency c = mean tone of c's central-bank speeches in the previous 180 days (>=1 speech needed).
  The Fed provides the USD signal. Cross-sectional z-score each month.
- Portfolio: long top-3 / short bottom-3 currencies (equal weight), rebalanced monthly, entered at the close of the first
  business day AFTER month-end (1-day lag), held one month. Total return = spot return + interest differential (3m rates, FRED/OECD).
- Benchmarks: carry (rate differential), 12-1 momentum, carry+momentum, and the same portfolio with a dictionary tone.
- Costs: 2 bps per unit of turnover. Placebo: 1,000 random cross-sectional shuffles of the tone signal.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *

rng = np.random.default_rng(SEED)
CCY = {"EUR": "EURUSD", "GBP": "GBPUSD", "JPY": "USDJPY", "CHF": "USDCHF", "CAD": "USDCAD", "AUD": "AUDUSD",
       "NZD": "NZDUSD", "NOK": "USDNOK", "SEK": "USDSEK"}
CB2CCY = {"Federal Reserve": "USD", "European Central Bank": "EUR", "Bank of England": "GBP", "Bank of Japan": "JPY",
          "Swiss National Bank": "CHF", "Bank of Canada": "CAD", "Reserve Bank of Australia": "AUD",
          "Reserve Bank of New Zealand": "NZD", "Norges Bank": "NOK", "Sveriges Riksbank": "SEK"}
RATE_CODE = {"USD": "US", "EUR": "EZ", "GBP": "GB", "JPY": "JP", "CHF": "CH", "CAD": "CA", "AUD": "AU", "NZD": "NZ", "NOK": "NO", "SEK": "SE"}
COST_BP = 2.0


def load_px():
    out = {}
    for c, p in CCY.items():
        d = pd.read_csv(RAW / f"{p}_daily.csv.gz", index_col=0); d.index = pd.to_datetime(d.index, utc=True).tz_localize(None).normalize()
        s = d["Close"].astype(float).dropna(); s = s[~s.index.duplicated()]
        out[c] = -USD_QUOTE[p] * np.log(s)            # log value of 1 unit of currency in USD
    out["USD"] = pd.Series(0.0, index=out["EUR"].index)
    return pd.DataFrame(out).ffill()


def load_rates(idx):
    r = {}
    for c, k in RATE_CODE.items():
        d = pd.read_csv(RAW / f"rate_{k}.csv")
        s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(d.iloc[:, 0])).dropna()
        r[c] = s
    R = pd.DataFrame(r).sort_index()
    R = R.reindex(R.index.union(idx)).ffill().reindex(idx)     # NOTE: EUR/GBP series end Jan-2026 -> forward-filled (limitation)
    return R.shift(31)                                         # value of month t only used ~1 month later (publication lag)


def zs(x):
    return (x - x.mean(axis=1).values[:, None]) / x.std(axis=1).values[:, None]


def build(tone_col):
    lab = pd.read_csv(LABELS / "bis_labels.csv.gz", parse_dates=["pub"])
    lab["ccy"] = lab.cb.map(CB2CCY)
    P = load_px(); R = load_rates(P.index)
    # month-end signal dates (last business day) and execution dates (next business day)
    me = P.groupby([P.index.year, P.index.month]).tail(1).index
    sig = {}
    for m in me:
        w = lab[(lab.pub <= m) & (lab.pub > m - pd.Timedelta(days=180))]
        sig[m] = w.groupby("ccy")[tone_col].mean()
    S = pd.DataFrame(sig).T.reindex(columns=list(RATE_CODE))
    # execution: close of first business day after month-end
    ex = [P.index[P.index.searchsorted(m, side="right")] if P.index.searchsorted(m, side="right") < len(P) else None for m in me]
    ex = pd.DatetimeIndex([e for e in ex if e is not None]); S = S.iloc[:len(ex)]; S.index = ex
    # one-month holding return, total return incl. interest differential
    spot = P.loc[ex].diff().shift(-1)                          # return from ex[i] to ex[i+1]
    rd = (R.loc[ex].sub(R.loc[ex, "USD"], axis=0)) / 100 / 12
    ret = spot + rd.fillna(0)
    carry = R.loc[ex].sub(R.loc[ex, "USD"], axis=0)
    mom = (P.shift(21).loc[ex] - P.shift(252).loc[ex])         # 12-1 momentum (log spot)
    return S, ret, carry, mom


def portfolio(Z, ret, k=3, cost=COST_BP):
    W = pd.DataFrame(0.0, index=Z.index, columns=Z.columns)
    for t in Z.index:
        z = Z.loc[t].dropna()
        if len(z) < 7: continue
        top, bot = z.nlargest(k).index, z.nsmallest(k).index
        W.loc[t, top] = 1 / k; W.loc[t, bot] = -1 / k
    gross = (W * ret).sum(axis=1, min_count=1)
    turn = W.diff().abs().sum(axis=1); turn.iloc[0] = W.iloc[0].abs().sum()
    net = gross - turn * cost / 1e4
    ok = (W.abs().sum(axis=1) > 0) & ret.notna().any(axis=1)
    return net[ok].dropna(), W


def perf(r, name):
    ann = r.mean() * 12; vol = r.std() * np.sqrt(12)
    cum = (1 + r).cumprod(); dd = (cum / cum.cummax() - 1).min()
    return {"strategy": name, "n_months": len(r), "ann_return_%": 100 * ann, "ann_vol_%": 100 * vol, "sharpe": ann / vol,
            "t_stat": r.mean() / (r.std() / np.sqrt(len(r))), "max_dd_%": 100 * dd, "hit_rate": (r > 0).mean()}


def run():
    res, curves = [], {}
    Sz, ret, carry, mom = build("zs_tone"); Sd, _, _, _ = build("dict_tone")
    Zt, Zd, Zc, Zm = zs(Sz), zs(Sd), zs(carry), zs(mom)
    # POST-HOC robustness (added after seeing the null on levels): remove each bank's own long-run tone level
    # (e.g. Norges Bank always sounds hawkish) -> tone relative to the bank's trailing 24-month mean, past data only.
    Zt_dm = zs(Sz - Sz.rolling(24, min_periods=12).mean().shift(1))
    strat = {"Carry": Zc, "Momentum (12-1)": Zm, "Carry + Momentum": (Zc + Zm) / 2,
             "Dictionary tone": Zd, "AI tone (zero-shot NLI)": Zt, "AI tone, bank-demeaned (post-hoc)": Zt_dm,
             "Carry + Mom + AI tone": (Zc + Zm + Zt) / 3}
    for n, Z in strat.items():
        r, _ = portfolio(Z, ret); curves[n] = r; res.append(perf(r, n))
    # common sample for fair comparison
    idx = curves["AI tone (zero-shot NLI)"].index
    res_c = [perf(c.reindex(idx).dropna(), n + " [common sample]") for n, c in curves.items()]
    R = pd.DataFrame(res); R.to_csv(TAB / "layer2_performance.csv", index=False)
    pd.DataFrame(res_c).to_csv(TAB / "layer2_performance_common_sample.csv", index=False)
    print(R.round(2).to_string()); print(pd.DataFrame(res_c).round(2).to_string())
    # placebo for the AI tone strategy
    obs = perf(curves["AI tone (zero-shot NLI)"], "x")["sharpe"]; sims = []
    for _ in range(1000):
        Zp = Zt.copy()
        for t in Zp.index:
            v = Zp.loc[t].values.copy(); m = ~np.isnan(v); v[m] = rng.permutation(v[m]); Zp.loc[t] = v
        r, _ = portfolio(Zp, ret); sims.append(perf(r, "p")["sharpe"])
    sims = np.array(sims)
    pd.DataFrame({"obs_sharpe": [obs], "placebo_mean": [sims.mean()], "placebo_p95": [np.quantile(sims, .95)], "p_value": [(sims >= obs).mean()]}).to_csv(TAB / "layer2_placebo.csv", index=False)
    print("placebo p", (sims >= obs).mean(), "obs", obs)
    fig, ax = plt.subplots(figsize=(7, 4))
    for n, c in curves.items():
        c = c.loc[idx[0]:]; ax.plot(c.index, (1 + c).cumprod(), label=n, lw=2 if "AI" in n else 1.1)
    ax.set_ylabel("Growth of 1 (net of 2bp turnover cost)"); ax.legend(frameon=False, fontsize=7); ax.set_title("G10 monthly cross-section: central bank tone vs carry & momentum")
    fig.tight_layout(); fig.savefig(FIG / "layer2_cum_returns.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    run()

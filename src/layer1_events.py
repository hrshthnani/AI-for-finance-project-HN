"""Layer 1 (fast signal): FX reaction to Trump Truth Social posts - event study + walk-forward backtest.

Timing convention (the leakage-critical part)
- Hourly price series P(T) = close of the bar that ENDS at hour mark T (known at T, not before).
- A post at time t is only tradable from T0 = floor_hour(t) + 1h. Entry price = P(T0), exit price = P(T0 + h).
  Returns are therefore never measured over any interval that starts before the post is public.
- The 'event-hour response' P(T0) - P(floor_hour(t)) is DIAGNOSTIC ONLY (it contains the market's first reaction
  but also pre-post noise) and is never used for trading.
- Posts when the FX market is closed (entry price > 2h after T0) are excluded from the tradable sample.
- Walk-forward: the sign of the text->return relation is estimated only on events whose EXIT time <= current entry time.
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *

rng = np.random.default_rng(SEED)
H_PRIMARY = 4                      # pre-specified primary holding horizon (hours); others are robustness
HORIZONS = [1, 2, 4, 8, 24]
MIN_TRAIN = 40
COSTS = [0.0, 2.0, 5.0]            # round-trip bps


# ------------------------------------------------------------------ data
def load_basket():
    """Broad-USD index (bps, log). Built from per-pair hourly RETURNS (each diffed against that pair's own previous
    observation, so weekend gaps are kept and a pair missing for an hour cannot create a level jump), then cumulated."""
    rets = {}
    for p in BASKET:
        d = pd.read_csv(RAW / f"{p}_hourly.csv.gz", index_col=0)
        d.index = pd.to_datetime(d.index, utc=True)
        s = d["Close"].astype(float).dropna()
        s = s[~s.index.duplicated()].sort_index()
        s.index = s.index + pd.Timedelta(hours=1)               # price known at END of bar
        rets[p] = (USD_QUOTE[p] * np.log(s) * 1e4).diff()       # USD-strength return in bps
    R = pd.concat(rets, axis=1).sort_index()
    r = R.mean(axis=1, skipna=True)[R.notna().sum(axis=1) >= 4]  # require >=4 of 6 pairs
    return r.cumsum()


def load_gpr():
    g = pd.read_excel(RAW / "gpr_daily.xls")
    g["date"] = pd.to_datetime(g["date"]); g = g.set_index("date")["GPRD_MA7"].dropna()
    # value known at end of day d -> usable from d+1
    g.index = g.index.tz_localize("UTC") + pd.Timedelta(days=1)
    return g


def px(B, t):
    """last available price at/before t, and its timestamp"""
    i = B.index.searchsorted(t, side="right") - 1
    return (B.iloc[i], B.index[i]) if i >= 0 else (np.nan, None)


def build_events(B, lab):
    lab = lab.copy()
    lab["fb_tone"] = lab.fb_neg - lab.fb_pos                    # FinBERT 'negativity' as escalation proxy
    lab["T0"] = lab.ts.dt.floor("h") + pd.Timedelta(hours=1)
    sc = ["zs_esc", "fb_tone", "dict_esc", "zs_fed_attack"] + [c for c in lab if c.startswith("tp_")]
    ev = lab.groupby("T0").agg({**{c: "mean" for c in sc}, "id": "count", "ts": "min"}).rename(columns={"id": "n_posts"}).reset_index()
    ev = ev[(ev.T0 >= B.index[0]) & (ev.T0 <= B.index[-1] - pd.Timedelta(hours=max(HORIZONS) + 2))]
    rows = []
    for _, r in ev.iterrows():
        p0, t0 = px(B, r.T0)
        gap = (r.T0 - t0).total_seconds() / 3600
        # entry must be the first price at/after T0 -> require market open (price exists within 0h of T0)
        i1 = B.index.searchsorted(r.T0, side="left")
        t_entry = B.index[i1] if i1 < len(B) else None
        if t_entry is None: continue
        open_ = (t_entry - r.T0).total_seconds() / 3600 <= 2
        entry = B.iloc[i1]
        out = {"T0": r.T0, "t_entry": t_entry, "open": open_}
        for h in HORIZONS:
            pe, te = px(B, t_entry + pd.Timedelta(hours=h))
            out[f"y{h}"] = pe - entry
        pre, tpre = px(B, r.ts.floor("h"))
        out["evt_hour"] = entry - pre if (tpre is not None and open_) else np.nan
        rows.append(out)
    ev = ev.merge(pd.DataFrame(rows), on="T0")
    ev["t_entry"] = pd.to_datetime(ev["t_entry"], utc=True); ev["T0"] = pd.to_datetime(ev["T0"], utc=True)
    return ev[ev.open].reset_index(drop=True)


# ------------------------------------------------------------------ walk-forward strategy
def _naive(s):
    return pd.to_datetime(s, utc=True).dt.tz_localize(None).to_numpy().astype("datetime64[ns]")


def walk_forward(ev, score_col, h, cost, sel_q=0.6, shuffle_idx=None):
    """returns per-event net PnL (bps) with NaN for no-trade. sign learned only from past, completed events."""
    y = ev[f"y{h}"].to_numpy(); s = ev[score_col].to_numpy().copy()
    if shuffle_idx is not None: s = s[shuffle_idx]
    t0 = _naive(ev.t_entry); exit_ = t0 + np.timedelta64(h, "h")
    pnl = np.full(len(ev), np.nan); pos = np.zeros(len(ev))
    for k in range(len(ev)):
        done = exit_ <= t0[k]
        done[k:] = False
        if done.sum() < MIN_TRAIN or np.isnan(s[k]): continue
        ss, yy = s[done], y[done]
        m = ~np.isnan(ss) & ~np.isnan(yy)
        if m.sum() < MIN_TRAIN or np.std(ss[m]) == 0: continue
        beta = np.cov(ss[m], yy[m])[0, 1] / np.var(ss[m], ddof=1)
        thr = np.nanquantile(np.abs(ss[m] - np.mean(ss[m])), sel_q)
        dev = s[k] - np.mean(ss[m])
        if abs(dev) < thr: continue
        pos[k] = np.sign(beta) * np.sign(dev)
        pnl[k] = pos[k] * y[k] - cost
    return pnl, pos


def drift_baseline(ev, ref_pos, h, cost):
    """no-text benchmark: trade the SAME events, direction = sign of past mean return (pure drift)."""
    y = ev[f"y{h}"].to_numpy(); t0 = _naive(ev.t_entry); exit_ = t0 + np.timedelta64(h, "h")
    pnl = np.full(len(ev), np.nan)
    for k in np.where(ref_pos != 0)[0]:
        done = exit_ <= t0[k]; done[k:] = False
        if done.sum() < MIN_TRAIN: continue
        pnl[k] = np.sign(np.nanmean(y[done])) * y[k] - cost
    return pnl


def stats(ev, pnl, label):
    m = ~np.isnan(pnl); x = pnl[m]
    if len(x) < 5: return {"model": label, "n_trades": len(x)}
    d = pd.Series(pnl[m], index=ev.t_entry[m]).groupby(lambda t: t.normalize()).sum()
    first = ev.t_entry[m].min().normalize(); last = ev.t_entry.max().normalize()
    days = pd.date_range(first, last, freq="B", tz="UTC")
    daily = d.reindex(days.union(d.index)).fillna(0.0)
    cum = daily.cumsum(); dd = (cum - cum.cummax()).min()
    sh = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else np.nan
    return {"model": label, "n_trades": len(x), "mean_bps": x.mean(), "t_stat": x.mean() / (x.std(ddof=1) / np.sqrt(len(x))),
            "hit_rate": (x > 0).mean(), "sharpe_ann": sh, "max_dd_bps": dd, "total_bps": x.sum()}


def run():
    B = load_basket()
    print("basket", B.index.min(), B.index.max(), len(B))
    lab = pd.read_csv(LABELS / "truth_labels.csv.gz"); lab["ts"] = pd.to_datetime(lab.ts, utc=True, format="mixed")
    ev = build_events(B, lab)
    gpr = load_gpr()
    ev["gpr"] = [gpr.asof(t) if t >= gpr.index[0] else np.nan for t in ev.T0]
    ev.to_csv(PROC / "events_layer1.csv.gz", index=False)
    print("events:", len(ev), ev.T0.min(), ev.T0.max())

    models = {"LLM zero-shot (NLI)": "zs_esc", "FinBERT": "fb_tone", "Dictionary": "dict_esc"}
    # ---- headline table (primary horizon)
    rows, store = [], {}
    for cost in COSTS:
        refpos = None
        for name, col in models.items():
            pnl, pos = walk_forward(ev, col, H_PRIMARY, cost)
            if name.startswith("LLM") and cost == COSTS[0]: refpos = pos
            r = stats(ev, pnl, name); r["cost_bps"] = cost; rows.append(r); store[(name, cost)] = pnl
        pnl_d = drift_baseline(ev, walk_forward(ev, "zs_esc", H_PRIMARY, 0)[1], H_PRIMARY, cost)
        r = stats(ev, pnl_d, "No-text drift baseline"); r["cost_bps"] = cost; rows.append(r); store[("No-text drift baseline", cost)] = pnl_d
    T = pd.DataFrame(rows); T.to_csv(TAB / "headline_h4.csv", index=False)
    print(T.round(2).to_string())

    # ---- permutation placebo (shuffle text scores across events; keeps return process and trade frequency)
    base = stats(ev, walk_forward(ev, "zs_esc", H_PRIMARY, 2.0)[0], "x")
    sims = []
    for _ in range(300):
        sims.append(np.nanmean(walk_forward(ev, "zs_esc", H_PRIMARY, 2.0, shuffle_idx=rng.permutation(len(ev)))[0]))
    sims = np.array(sims); p = float((sims >= base["mean_bps"]).mean())
    pd.DataFrame({"obs_mean_bps_net2": [base["mean_bps"]], "placebo_mean": [np.nanmean(sims)], "placebo_p95": [np.nanquantile(sims, .95)],
                  "p_value": [p]}).to_csv(TAB / "placebo_permutation.csv", index=False)
    print("placebo p-value", p, "obs", base["mean_bps"])

    # ---- horizons, latency, GPR regimes
    hr = []
    for h in HORIZONS:
        r = stats(ev, walk_forward(ev, "zs_esc", h, 2.0)[0], f"h={h}h"); hr.append(r)
    pd.DataFrame(hr).to_csv(TAB / "horizon_robustness.csv", index=False)
    lat = []
    for d in [0, 1, 2, 4]:   # entry delayed by d extra hours: shift y by recomputing through ev copy
        e2 = ev.copy()
        e2["t_entry"] = e2.t_entry + pd.Timedelta(hours=d)
        for h in [H_PRIMARY]:
            e2[f"y{h}"] = [px(B, t + pd.Timedelta(hours=h))[0] - px(B, t)[0] for t in e2.t_entry]
        lat.append(stats(e2, walk_forward(e2, "zs_esc", H_PRIMARY, 2.0)[0], f"delay={d}h"))
    pd.DataFrame(lat).to_csv(TAB / "latency_decay.csv", index=False)
    # regime split (expanding median of GPR known before event)
    pnl, pos = walk_forward(ev, "zs_esc", H_PRIMARY, 2.0)
    med = ev.gpr.expanding().median().shift(1)
    reg = pd.DataFrame({"pnl": pnl, "high_gpr": ev.gpr > med}).dropna()
    rt = reg.groupby("high_gpr").pnl.agg(["count", "mean", "std"]); rt["t"] = rt["mean"] / (rt["std"] / np.sqrt(rt["count"]))
    rt.to_csv(TAB / "gpr_regime.csv"); print(rt)

    # ---- figures
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in list(models) + ["No-text drift baseline"]:
        s = pd.Series(store[(name, 2.0)], index=ev.t_entry).dropna().cumsum()
        ax.plot(s.index, s.values, label=name, lw=2 if name.startswith("LLM") else 1.2)
    ax.axhline(0, color="k", lw=.5); ax.set_ylabel("Cumulative net PnL (bps of USD basket)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Walk-forward PnL, h={H_PRIMARY}h, 2bp round-trip cost"); fig.tight_layout(); fig.savefig(FIG / "cum_pnl_layer1.png", dpi=160); plt.close(fig)

    # event-study path: top/bottom quintile escalation posts
    ks = np.arange(-6, 25)
    def path(sub):
        out = []
        for _, r in sub.iterrows():
            base = px(B, r.t_entry)[0]
            out.append([px(B, r.t_entry + pd.Timedelta(hours=int(k)))[0] - base for k in ks])
        return np.array(out)
    q = ev.zs_esc.quantile([.2, .8]).values
    hi, lo = ev[ev.zs_esc >= q[1]], ev[ev.zs_esc <= q[0]]
    fig, ax = plt.subplots(figsize=(7, 4))
    for sub, lab_, c in ((hi, "Most escalatory posts (top quintile)", "tab:red"), (lo, "Most de-escalatory (bottom quintile)", "tab:blue")):
        P = path(sub); m = np.nanmean(P, 0); se = np.nanstd(P, 0) / np.sqrt(len(P))
        ax.plot(ks, m, color=c, label=f"{lab_} n={len(P)}"); ax.fill_between(ks, m - 1.96 * se, m + 1.96 * se, color=c, alpha=.15)
    ax.axvline(0, color="k", lw=.6, ls="--"); ax.axhline(0, color="k", lw=.5)
    ax.set_xlabel("Hours from first tradable price after post"); ax.set_ylabel("USD basket move (bps)")
    ax.legend(frameon=False, fontsize=8); ax.set_title("Average USD reaction around Trump posts (95% CI)")
    fig.tight_layout(); fig.savefig(FIG / "event_study_layer1.png", dpi=160); plt.close(fig)
    pd.DataFrame({"hours": ks, "esc_mean": np.nanmean(path(hi), 0), "deesc_mean": np.nanmean(path(lo), 0)}).to_csv(TAB / "event_study_paths.csv", index=False)


if __name__ == "__main__":
    run()

"""Pipeline diagnostics (supervisor feedback: "rule out timestamp or pipeline issues").

A. Timestamp checks
   A1. Do the hourly bars really "end" where we assume? We compare hourly closes with 5-minute closes in the overlap window.
   A2. Do the volatility and posting patterns sit at the right UTC hours (London/NY overlap; Trump posting hours)?
B. Planted-effect simulation ("fake market with a known answer")
   Real hourly returns are block-bootstrapped (keeps volatility, jumps, weekend gaps; destroys any real link to posts). We then PLANT an effect
   of known size tied to the real AI scores and run the SAME code path as the real analysis (build_events + walk_forward). If the pipeline finds
   planted effects, our null on real data is informative; if it finds an effect planted BEFORE the post, it has a timing leak.
   Scenarios: effect after entry (tradable), effect only in the first hour after the post (invisible to hourly trading by design),
   effect only BEFORE the post (must NOT be found).
"""
import numpy as np, pandas as pd, statsmodels.api as sm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import layer1_events as L1
from config import *

rng = np.random.default_rng(SEED)


# ------------------------------------------------------------------ A. timestamps
def alignment():
    rows = []
    for pair in ("EURUSD", "USDJPY"):
        h = pd.read_csv(RAW / f"{pair}_hourly.csv.gz", index_col=0); h.index = pd.to_datetime(h.index, utc=True)
        m = pd.read_csv(RAW / f"{pair}_5m.csv.gz", index_col=0); m.index = pd.to_datetime(m.index, utc=True)
        h, m = h.Close.astype(float).dropna(), m.Close.astype(float).dropna()
        h, m = h[~h.index.duplicated()], m[~m.index.duplicated()]
        h = h[h.index >= m.index[0]]
        for lag in range(-120, 125, 5):
            t = h.index + pd.Timedelta(minutes=lag)
            ok = t.isin(m.index)
            d = (np.log(m.reindex(t[ok]).values) - np.log(h[ok].values)) * 1e4
            rows.append({"pair": pair, "lag_min_of_5min_bar_start_vs_hour_start": lag, "n": int(ok.sum()), "median_abs_diff_bp": float(np.median(np.abs(d)))})
    A = pd.DataFrame(rows); A.to_csv(TAB / "diag_timestamp_alignment.csv", index=False)
    best = A.loc[A.groupby("pair").median_abs_diff_bp.idxmin()]
    print(best.to_string(index=False)); return best


def hour_profile():
    B = L1.load_basket(); r = B.diff().abs().dropna()
    start_hour = (r.index - pd.Timedelta(hours=1)).hour          # bar start (UTC)
    vol = r.groupby(start_hour).mean()
    lab = pd.read_csv(LABELS / "truth_labels.csv.gz"); lab["ts"] = pd.to_datetime(lab.ts, utc=True, format="mixed")
    lab = lab[lab[[c for c in lab if c.startswith("tp_")]].sum(axis=1) > 0]
    posts = lab.groupby(lab.ts.dt.hour).size().reindex(range(24), fill_value=0)
    P = pd.DataFrame({"utc_hour": range(24), "mean_abs_hourly_move_bp": vol.reindex(range(24)).values, "relevant_posts": posts.values})
    P.to_csv(TAB / "diag_hour_profile.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].bar(P.utc_hour, P.mean_abs_hourly_move_bp, color="tab:blue"); ax[0].set_title("USD basket: avg |hourly move| by UTC hour"); ax[0].set_xlabel("UTC hour of bar start"); ax[0].set_ylabel("bp")
    ax[1].bar(P.utc_hour, P.relevant_posts, color="tab:red"); ax[1].set_title("Relevant Trump posts by UTC hour"); ax[1].set_xlabel("UTC hour")
    fig.tight_layout(); fig.savefig(FIG / "diag_hour_profile.png", dpi=160); plt.close(fig)
    print(P.sort_values("mean_abs_hourly_move_bp", ascending=False).head(4)[["utc_hour", "mean_abs_hourly_move_bp"]].to_string(index=False))
    print("posting peak hours UTC:", P.sort_values("relevant_posts", ascending=False).utc_hour.head(4).tolist())
    return P


# ------------------------------------------------------------------ B. simulation
def simulate(n_reps=60):
    B = L1.load_basket(); r = B.diff().fillna(0.0)
    lab = pd.read_csv(LABELS / "truth_labels.csv.gz"); lab["ts"] = pd.to_datetime(lab.ts, utc=True, format="mixed")
    ev0 = L1.build_events(B, lab)                                 # real event times and real AI scores
    z = (ev0.zs_esc - ev0.zs_esc.mean()) / ev0.zs_esc.std()
    pos_entry = B.index.searchsorted(ev0.t_entry)                # index position of the entry price
    n = len(r); block = 120
    scen = [("none (null)", "post", 0.0)] + [(f"after post, {b} bp per SD", "post", b) for b in (0.5, 1, 2, 5)] + \
           [("first hour only, 5 bp per SD", "first_hour", 5.0), ("BEFORE the post, 5 bp per SD", "pre", 5.0)]
    out = []
    for name, mode, beta in scen:
        det_wf = det_reg = 0; ts_wf = []; ts_reg = []
        for rep in range(n_reps):
            starts = rng.integers(0, n, size=n // block + 2)
            rs = np.concatenate([np.take(r.values, np.arange(s, s + block), mode="wrap") for s in starts])[:n].copy()
            # demean so the fake market has no drift
            rs -= rs.mean()
            for k, e in enumerate(ev0.itertuples()):
                eff = beta * z.iloc[k]
                if eff == 0: continue
                p = pos_entry[k]
                if mode == "post":          # spread over the 4 bars AFTER entry
                    rs[p + 1:p + 5] += eff / 4
                elif mode == "first_hour":  # the bar that contains the post (ends at entry); entry price already includes it
                    rs[p] += eff
                elif mode == "pre":         # the bar BEFORE the post's hour
                    rs[p - 2] += eff
            Bs = pd.Series(np.cumsum(rs), index=B.index)
            ev = L1.build_events(Bs, lab)
            zz = (ev.zs_esc - ev.zs_esc.mean()) / ev.zs_esc.std()
            m = sm.OLS(ev.y4, sm.add_constant(zz)).fit(cov_type="HC1")
            pnl, _ = L1.walk_forward(ev, "zs_esc", L1.H_PRIMARY, 0.0)
            x = pnl[~np.isnan(pnl)]; t_wf = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 20 else np.nan
            ts_reg.append(m.tvalues.iloc[1]); ts_wf.append(t_wf)
            det_reg += m.tvalues.iloc[1] > 1.96; det_wf += (t_wf > 1.96)
        out.append({"scenario": name, "mode": mode, "beta_bp_per_sd": beta, "reps": n_reps,
                    "power_regression_%": 100 * det_reg / n_reps, "power_walkforward_%": 100 * det_wf / n_reps,
                    "mean_t_regression": float(np.nanmean(ts_reg)), "mean_t_walkforward": float(np.nanmean(ts_wf))})
        print(out[-1], flush=True)
    S = pd.DataFrame(out); S.to_csv(TAB / "diag_power_simulation.csv", index=False)
    d = S[S["mode"] == "post"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(d.beta_bp_per_sd, d["power_regression_%"], marker="o", label="regression test")
    ax.plot(d.beta_bp_per_sd, d["power_walkforward_%"], marker="s", label="walk-forward strategy test")
    ax.axhline(80, color="grey", ls="--", lw=.8); ax.axhline(5, color="grey", ls=":", lw=.8)
    ax.set_xlabel("Planted effect (bp of USD move per 1 SD of AI score, over 4h)"); ax.set_ylabel("% of simulations that detect it"); ax.legend(frameon=False)
    ax.set_title("Can our pipeline find a planted effect?"); fig.tight_layout(); fig.savefig(FIG / "diag_power_curve.png", dpi=160)
    return S


if __name__ == "__main__":
    import sys
    alignment(); hour_profile()
    simulate(int(sys.argv[1]) if len(sys.argv) > 1 else 60)

# Trading FX on Political and Central Bank Text (AI for Finance capstone)

**Question:** can free, open-source AI models turn (i) Trump's Truth Social posts and (ii) G10 central bank speeches into
FX returns that survive transaction costs, over and above carry and momentum?

**Answer (honest, pre-specified evaluation):** no. The AI scores are sensible but earn nothing tradable.

| Layer | Test | Headline result |
|---|---|---|
| 1. Posts, hourly (2025-26, 2,525 post-hours) | walk-forward, 4h hold, 2bp cost | AI score: -0.5 bp/trade gross (t=-1.2), -2.5 bp net; placebo p=0.89 |
| 1b. Posts, 5-min (last 60 days, 374 posts) | regressions at 5/30/60 min | ~0.5 bp per SD in raw stats; none significant after FDR (min q=0.115) |
| 2. Central bank speeches (2,915, 2018-26) | monthly G10 long/short | Sharpe 0.01 vs carry 0.35; placebo p=0.34 |
| 3. Geopolitical risk (GPR) | high/low regime split | no difference (-2.56 vs -2.47 bp) |
| Diagnostics | timestamps; planted-effect simulation | clocks exact; finds 1 bp effects 89% of the time, no timing leak |
| Volatility | posts, speeches, GPR vs realised vol | nothing significant (smallest adjusted p 0.29) |
| Surprise | tone vs what came before | null, except one exploratory lead (FinBERT surprise, 24h; not robust to every check) |

## How to run (Google Colab, no installation)
1. Click **[Open in Colab](https://colab.research.google.com/github/hrshthnani/AI-for-finance-project-HN/blob/main/notebooks/run_in_colab.ipynb)** (or Colab > File > Open notebook > GitHub > `hrshthnani/AI-for-finance-project-HN` > `notebooks/run_in_colab.ipynb`).
2. Choose **Runtime > Restart session and run all**. The notebook clones this repo, installs the packages, re-runs every analysis in the manuscript (about 25 minutes, CPU is enough) and shows the plain-English dashboard in its last cell.
3. Tables and figures are written to `results/tables` and `results/figures`. AI text labels are cached in `data/labels/`, so no model has to be re-run.

**Dashboard (plain-English results):** open `dashboard/index.html` in a browser (rebuild with `python src/build_dashboard.py`), or enable GitHub Pages (Settings, Pages, branch `main`, folder `/docs`).

Manuscript: `paper/Pappu_Harshith_Capstone_Manuscript.pdf` (source `paper/manuscript.md`) | Defense guide: `DEFENSE_GUIDE.md` | AI-use log: `docs/AI_planning_chat_log.md`

## Reproduce everything
```bash
./run_all.sh
```
Or step by step (see `run_all.sh`). LLM/NLI labels are cached in `data/labels/`, so results do not depend on re-running models.
Yahoo only serves the last ~730 days of hourly and ~60 days of 5-minute FX, so the **raw FX files are committed** for exact reproduction.
Everything is free: no API keys, no GPU (CPU labelling takes ~45 minutes on 2 cores).

## Structure
```
src/download_data.py             all raw data (free sources)
src/label_text.py                zero-shot NLI + FinBERT + dictionary labels (cached)
src/layer1_events.py             hourly event study + walk-forward backtest + placebo + latency + GPR split
src/layer1b_highfreq.py          5-minute reaction regressions (FDR-adjusted)
src/layer1c_hourly_regressions.py
src/layer2_centralbank.py        monthly G10 portfolios vs carry/momentum
src/diagnostics.py               timestamp checks + planted-effect simulation
src/layer3_volatility.py         volatility tests
src/layer4_surprise.py (+4b)     surprise tests + robustness of the one lead
src/config.py                    labels, dictionaries, FX conventions
results/{tables,figures}         every number and chart in the paper
```

## Leakage controls (the part graders care about)
- Prices used for trading start only after the post is public (entry = first hourly mark after the post).
- Walk-forward sign estimation uses only events whose exit time precedes the current entry.
- Models only classify text; they never see prices. Benchmarks: FinBERT, dictionary, no-text drift, permutation placebo.
- Layer 2 has no fitted parameters (sign fixed ex ante); 1-day lag between month-end signal and execution.
- Multiple testing: Benjamini-Hochberg across all reported regressions; post-hoc specifications are labelled as such.

## Known limitations
Hourly bars hide the first minutes after a post; small CPU models instead of a frontier LLM; EUR/GBP rate series end Jan-2026
(forward-filled); BIS bank assignment by keyword; Dukascopy tick data were not reachable from the build environment.

## AI-use statement
Built with Claude (Anthropic) for planning, code, analysis and drafting; text classification is done by open-source models
(DeBERTa zero-shot NLI, FinBERT). The student reviewed and takes responsibility for all content. See `docs/`.

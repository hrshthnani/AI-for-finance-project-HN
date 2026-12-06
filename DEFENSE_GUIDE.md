# Defense guide (read this before the presentation)

The grade depends on you understanding every component. This project is individual; Claude wrote the code, you must be able to explain it.
Do these first: (1) run `./run_all.sh` or at least `layer1_events.py` yourself; (2) open `src/layer1_events.py` and read `build_events` and `walk_forward` line by line; (3) look at the four figures.

## Your one-sentence story
"I tested whether a free AI model reading Trump's posts and central bank speeches can trade FX; the text is measurable and the scores make sense, but under strict timing, costs and placebo tests the market gives no edge, which is itself the finding."

## The one key chart for the 2 minutes
`results/figures/cum_pnl_layer1.png` (all strategies, including the AI one, lose money after costs) or `event_study_layer1.png` (escalatory and de-escalatory posts are indistinguishable). Pick one.

## 2-minute script (about 280 words)
1. *Problem (20s).* Funds read presidential posts and central bank speeches all day. Free language models make that scalable. Does it earn money in FX after costs?
2. *Data (20s).* 6,505 Truth Social posts from 2025 onward, 2,915 G10 central bank speeches 2018 to 2026, hourly and 5-minute FX for six majors.
3. *Method (40s).* A free zero-shot AI model scores each post for escalation versus de-escalation and each speech for hawkish versus dovish. I trade only on prices after publication, learn the sign of the relationship walk-forward, and add costs, a no-text benchmark, FinBERT, a dictionary and permutation placebos.
4. *Result (30s).* The labels are sensible: tone rises in the 2022 to 2023 hiking cycle, and ceasefire posts score as de-escalation. But the hourly strategy loses 2.5 basis points per trade after a 2 bp cost; random scores do as well (p = 0.89). The central bank portfolio has a Sharpe ratio of 0.01 versus 0.35 for carry.
5. *So what (10s).* Do not expect alpha from a cheap text pipeline on these sources. Text may help more with risk flags.

## Likely professor questions and answers

**Q: How did you avoid look-ahead bias?**
A: Three places. (1) Timing: the entry price is the first hourly price after the post is public, so no return interval starts before publication. (2) Estimation: the sign of the score-to-return relationship is learned only from events whose exit is before the current entry. (3) The AI model only classifies text content; it never sees returns. Residual risk: a model's training data could contain post-event news. The models are small general-purpose classifiers, and I compare against a dictionary that has no such risk.

**Q: Why is the result negative and is that a failure?**
A: Markets are very efficient in FX, and public text is processed within seconds. A rigorous negative result with placebo tests and costs is informative. The rubric rewards validation and rigor, not a positive Sharpe.

**Q: Did you data-mine?**
A: The primary specification (4-hour horizon, AI score, threshold at the 60th percentile, 2 bp cost) was fixed before running. Other horizons are robustness. I report every specification I ran: one post-hoc Layer 2 variant (bank-demeaned tone, labelled post-hoc), a tariff-only subset (labelled exploratory), and 27 + 24 regressions with Benjamini-Hochberg correction. None survives.

**Q: Your 5-minute results show p < 0.05 for some tests.**
A: Yes, raw. With 27 tests, a few are expected by chance. After false-discovery correction the smallest q is 0.115. And the effect size (about 0.5 bp per standard deviation) is below any bid-ask spread.

**Q: Why hourly data? Isn't the first minute where the action is?**
A: Yes, that is the main limitation. Free 1-minute history is hard to get; Dukascopy tick data were not reachable from my build environment. Yahoo only provides 60 days of 5-minute data, so I used that as a mechanism check. Extending to tick data is the first thing I would do next.

**Q: Why small open-source models and not GPT/Claude as the labeller?**
A: Zero-cost constraint. A frontier model would probably label better. I flagged this as the main limitation, and the pipeline separates labelling from evaluation, so swapping the labeller only requires re-running `label_text.py`.

**Q: Why the permutation placebo?**
A: It keeps the return process and the trade frequency fixed and destroys only the link between text and returns. If real scores did not beat shuffled scores, there is no information in them. Here p = 0.89 (hourly) and 0.34 (monthly).

**Q: What are the costs and why 2 bp?**
A: Majors trade at roughly 0.5 to 1 bp in normal times and widen around news. 2 bp is a stress-ish round-trip assumption; 5 bp is a harsher case. Gross results are also reported, and they are zero anyway.

**Q: Why a USD basket rather than individual pairs?**
A: Posts about tariffs and the Fed are about the dollar broadly. A basket of six majors reduces pair-specific noise. A limitation is that country-specific posts (Canada, Mexico, China) may move single pairs; the topic tags exist for that follow-up.

**Q: Why is the Layer 2 sign fixed instead of estimated?**
A: Hawkish central bank means currency strengthens is an economic prior. Not fitting anything removes estimation look-ahead. The post-hoc bank-demeaned variant (to remove each bank's habitual tone) was worse.

**Q: What do your benchmarks show?**
A: Carry had Sharpe 0.35 (weak for G10 in this period), momentum about zero. Adding AI tone to carry and momentum lowered the Sharpe from 0.16 to 0.09.

**Q: What would you do with more time or money?**
A: Tick data; a frontier LLM for labelling with the full speech text; entity-level tags (which currency a post targets); intraday response for FOMC/ECB speeches; use text for volatility/risk forecasting rather than direction.

**Q: Which parts did AI write?**
A: Claude planned, coded, ran the pipeline and drafted the paper; open-source models labelled the text. I set the goal, constraints and reviewed all results. (Be ready to say what you personally verified.)

## Things to verify yourself before submission (do not skip)
- [ ] Run the pipeline end to end (or at least layers 1, 1b, 2 using the cached labels) and confirm the numbers match the paper.
- [ ] Read the model cards of `MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33` and `ProsusAI/finbert` for training data and dates; update the look-ahead paragraph if needed.
- [ ] Spot-check 20 labelled posts and 20 labelled speeches (`data/labels/`) for plausibility; note your hit rate in the paper.
- [ ] Check 10 speeches' central bank assignment by hand (keyword matching can mislabel).
- [ ] Re-read the manuscript, change anything that is not in your own words or that you cannot defend, and keep the AI-use statement accurate.
- [ ] Check the word count (2,000 to 3,000) after your edits and add the final GitHub link to the paper.

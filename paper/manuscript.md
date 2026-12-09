<div class="cover">

<p class="ctitle">Do Markets Pay for Reading the President?<br>AI-Scored Political and Central Bank Text and G10 FX Returns</p>

<table class="covertable">
<tr><td>Author</td><td>Harshith Pappu</td></tr>
<tr><td>Project type</td><td>Type A (free application)</td></tr>
<tr><td>Course and class</td><td>AI for Finance, MiF AG-1 (IE University)</td></tr>
<tr><td>Word count (main text)</td><td>@@WORDS@@ words</td></tr>
<tr><td>Code</td><td>https://github.com/hrshthnani/AI-for-finance-project-HN</td></tr>
</table>

</div>

<div class="pb"></div>

## Abstract

Can freely available AI models turn political and central bank text into profitable currency trades? We score Donald Trump's Truth Social posts (2025–26) and 2,915 G10 central bank speeches (2018–26) with open-source language models and test them against G10 FX at hourly, 5-minute, daily and monthly frequency. Evaluation is walk-forward, uses only prices that follow publication, includes costs, permutation placebos and false-discovery control, and benchmarks against FinBERT, a word list, a no-text model, carry and momentum. The AI scores are sensible but earn nothing: the hourly strategy returns −0.5 bp per trade before costs (t = −1.2) and −2.5 bp after a 2 bp cost, and the central bank portfolio has a Sharpe ratio of 0.01 against 0.35 for carry. To check that the null is not a pipeline artefact we verify timestamps against 5-minute data and run a planted-effect simulation: the pipeline finds a 1 bp effect 89% of the time and never finds an effect planted before the post. Text does not predict volatility either (smallest adjusted p = 0.29). One exploratory lead (FinBERT "surprise" and the next-24-hour dollar move) is not robust to every check. For a practitioner, public political and central bank text carries no exploitable FX signal at these frequencies with these tools.

## 1. Introduction and Business Problem

Currency desks read political and central bank communication all day, and language models make doing so nearly free. The business question is concrete: *if a fund scores every presidential post and central bank speech with a free AI model, does the signal earn a return after costs, beyond carry and momentum?* The answer decides whether building such a pipeline for FX is worthwhile.

The setting is attractive. Trump's posts on tariffs, sanctions and the Federal Reserve are widely believed to move currencies, and central bank language has been linked to later policy decisions. Against this, FX is the most liquid market in the world and plausibly absorbs public text within seconds. We therefore take a deliberately skeptical, "show me the net profit and loss" approach, and we report a rigorous negative result together with every specification we tried.

The project has three layers. The first is a fast signal: posts and the currency reaction in the hours after publication. The second is a slow signal: central bank speeches and monthly currency returns. The third uses the Caldara–Iacoviello Geopolitical Risk index (GPR) as a regime variable. The contribution is practical rather than theoretical: a fully reproducible, zero-cost test that a student or a small fund could rerun, with the evidence needed to judge whether a null result reflects the market or a flaw in the method. We deliberately report every specification, including those that failed, because the main danger in this literature is selective reporting of the one lucky combination of model, horizon and currency. We therefore fixed the primary horizon, the trade rule and the cost assumptions before looking at results, and we mark anything added afterwards as exploratory.

After the first results, we added diagnostics to answer three questions: could timestamp or pipeline errors hide a real effect, does text predict volatility rather than direction, and does "surprise" matter more than raw tone?

## 2. Data and Methodology

### 2.1 Data

All data are free and downloaded automatically by `src/download_data.py`.

| Source | Content | Use |
|---|---|---|
| CNN public archive of Truth Social | 38,313 posts since Feb 2022 (UTC); 13,932 since 1 Jan 2025 | Layer 1 |
| Yahoo Finance | Hourly and 5-minute FX for six majors vs USD; daily G10 FX | Layers 1–2 |
| BIS central bankers' speeches | 6,889 speeches 2018–26, 2,915 from ten G10 banks | Layer 2 |
| FRED / OECD | 3-month interest rates | Carry |
| Caldara–Iacoviello | Daily GPR index | Layer 3 |

Posts are restricted to 2025 onward. Reposts, media-only posts (under 40 characters) and duplicates are dropped, leaving 6,505 posts, of which 2,861 are tagged market-relevant by topic keywords; only these are scored. BIS speech dates are parsed from the URLs because the CSV date column proved unreliable, and banks are assigned by keyword matching.

### 2.2 AI labelling

Two free open-source models run on an ordinary CPU: a zero-shot natural-language-inference classifier (`deberta-v3-xsmall-zeroshot`) and FinBERT. Each post receives probabilities for six statements, and the *escalation score* is P(trade threat) + P(military threat) − P(deal) − P(peace). Speeches are scored on two 600-character chunks for hawkish versus dovish statements. The models only classify content and never see prices. All labels are cached in `data/labels/`. Small models were chosen under a zero-cost constraint and are the main limitation of the study.

### 2.3 Layer 1: posts and hourly trading

The hourly price P(T) is the close of the bar ending at T. A post published at time t is tradable from T0 = floor(t) + 1 hour: we enter at P(T0) and exit at P(T0 + h), and posts made while the market is closed are excluded. The target is a broad-USD index built from the returns of six majors, measured in basis points (bp). The sign of the relation between score and return is learned in a walk-forward fashion, using only events whose exit precedes the current entry, with a minimum of 40 events. The primary horizon (4 hours), the trade threshold and the costs (0, 2 and 5 bp) were fixed in advance.

Benchmarks are FinBERT, a word list and a no-text drift model. We add a permutation placebo (300 shuffles of the labels) and a latency analysis. Two design choices deserve a short justification. Entering at the first hourly price after publication, rather than at the price when the post appears, is deliberately conservative: it guarantees that no information from the post is already in the entry price, at the cost of missing any reaction that is finished within the first hour. Learning the sign of the relation from past events only means the strategy never uses the future to decide whether a "threat" post should be bought or sold against the dollar, which is the most common source of accidental look-ahead in event studies. A separate 5-minute regression design covers the last 60 days, with robust (HC1) standard errors and Benjamini–Hochberg false-discovery correction across tests.

### 2.4 Layer 2: central bank speeches

A currency's month-end signal is the mean tone of its central bank's speeches over the previous 180 days (the Fed for USD), standardised across currencies. The sign is fixed ex ante: hawkish means a stronger currency. The portfolio is long the top three and short the bottom three currencies, entered one business day after month-end and held for one month. Returns are total returns including the interest differential, with a 2 bp turnover cost. Benchmarks are carry, 12-1 momentum and a word-list tone, and the placebo uses 1,000 cross-sectional shuffles.

### 2.5 Diagnostics added after supervisor feedback

We ran three further checks. First, we compared hourly closes with 5-minute closes to verify the timestamps. Second, we built a "fake market with a known answer": real hourly returns were block-bootstrapped, which keeps volatility, jumps and weekend gaps but destroys any link to the posts, and an effect of known size tied to the real AI scores was planted and the unchanged pipeline was run 80 times per scenario. Third, we tested volatility instead of direction, and re-scored each post relative to the previous 100 relevant posts and each speech relative to the bank's previous 10 speeches ("surprise"). The volatility and surprise tests came after the first results and are therefore labelled exploratory.

## 3. Empirical Results

### 3.1 The labels pass sanity checks

The highest-escalation posts concern sanctions, shipping-lane mines and tariff threats, while the lowest are ceasefire and peace announcements. The AI scores correlate only weakly with the word list (Spearman 0.15). Mean speech tone rises from −0.07 in 2020 to 0.11 in 2022–23, matching the tightening cycle. The models therefore read the text sensibly.

### 3.2 Layer 1: no tradable edge at hourly frequency

**Table 1. Walk-forward results, 4-hour hold (USD basket, bp per trade)**

| Model | Trades | Gross mean (t) | Net at 2 bp (t) | Net Sharpe |
|---|---|---|---|---|
| AI zero-shot (NLI) | 1,137 | −0.50 (−1.21) | −2.50 (−5.99) | −4.64 |
| FinBERT | 1,160 | 0.04 (0.09) | −1.96 (−4.84) | −3.13 |
| Word list | 2,186 | 0.37 (1.18) | −1.63 (−5.29) | −3.39 |
| No-text drift | 1,137 | 0.10 (0.25) | −1.90 (−4.54) | −2.67 |

Gross returns are indistinguishable from zero, the AI model is no better than the no-text model, and every strategy loses after costs. The permutation placebo gives p = 0.89, results hold at every horizon from 1 to 24 hours, and high- and low-GPR regimes show the same loss (−2.56 versus −2.47 bp). Hourly regressions (24 tests) show no relation, and the smallest adjusted p-value is 0.58.

It is worth reading the table in two steps. Before costs, the question is whether the text contains information about the next move, and the answer is no: the AI model's gross mean is slightly negative and statistically indistinguishable from zero. After costs, the question is whether a trader could keep any of it, and the answer is also no, because the strategy trades often and pays the spread each time. Even the word list, which has a small positive gross mean, loses money once a 2 bp cost is charged. A more accurate classifier would not change this unless it also changed the gross return, which the no-text benchmark suggests it would not.

![Figure 1. Average USD move around relevant posts](results/figures/event_study_layer1.png){width=82%}

![Figure 2. Cumulative profit of the hourly strategies](results/figures/cum_pnl_layer1.png){width=82%}

### 3.3 The 5-minute check

For 374 relevant posts (15 September to 4 December 2026) the AI score's coefficient on the 60-minute reaction is +0.24 bp per standard deviation (p = 0.33). FinBERT and the word list reach +0.58 bp per standard deviation (raw p = 0.008), but across 27 tests the smallest adjusted p is 0.115, and half a basis point is below any realistic spread.

### 3.4 Layer 2: tone does not beat carry

**Table 2. Monthly G10 portfolios, 105 common months, net of 2 bp turnover cost**

| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown |
|---|---|---|---|---|
| Carry | 1.9% | 5.4% | 0.35 | −7.1% |
| Momentum (12-1) | −0.2% | 7.1% | −0.03 | −16.6% |
| Carry + Momentum | 0.9% | 5.6% | 0.16 | −12.0% |
| Word-list tone | −0.5% | 4.8% | −0.10 | −10.9% |
| **AI tone** | **0.1%** | **4.8%** | **0.01** | **−8.9%** |
| Carry + Mom + AI tone | 0.5% | 5.1% | 0.09 | −11.3% |

Carry, the simple strategy of holding high-interest currencies against low-interest ones, is the only strategy with a respectable Sharpe ratio, and it uses no text at all. The AI tone portfolio earns almost nothing with the same volatility as the word-list version, so any information in speech tone is either already priced or too noisy for monthly rebalancing. The placebo gives p = 0.34, and adding AI tone to carry and momentum lowers the Sharpe ratio from 0.16 to 0.09. A post-hoc bank-demeaned tone variant performs worse (Sharpe −0.42).

![Figure 3. Cumulative returns of the central bank portfolios](results/figures/layer2_cum_returns.png){width=82%}

### 3.5 Why did it not work? Diagnosing the null

A null result is informative only if the pipeline could have found something. **Timestamps.** Hourly closes were compared with 5-minute closes over 1,391 overlapping hours. The match is exact (median difference 0.0 bp) when the hourly bar is aligned to the 5-minute bar starting 55 minutes later, meaning the hourly close is the price at the end of the hour, as assumed. Any other alignment differs by at least 1.1 bp. Volatility peaks at 12–15 UTC (London–New York overlap) and relevant posts peak at 19–23 UTC (US evening), as expected for correctly stamped UTC data.

**Planted effects.** Table 3 shows how often the unchanged pipeline detects a planted effect.

**Table 3. Share of simulations in which the planted effect is detected (t > 1.96)**

| Planted effect (4-hour USD move per 1 SD of score) | Regression test | Walk-forward strategy |
|---|---|---|
| None | 2.5% | 0% |
| After the post, 0.5 bp | 41% | 25% |
| After the post, 1 bp | 89% | 55% |
| After the post, 2 bp | 100% | 100% |
| Only before the post, 5 bp | 4% | 6% |
| Only in the first hour after the post, 5 bp | 10% | 5% |

The pipeline has the right false-positive rate, finds effects of about 1 bp reliably, and does not pick up an effect that exists only before the post, so there is no timing leak. On real data the 4-hour coefficient is −0.05 ± 0.38 bp per standard deviation, which makes effects of 1 bp or more unlikely. The last row shows the conservative side of the design: a reaction contained entirely within the first hour is invisible to hourly trading, which is why minute data matter.

![Figure 4. Chance of detecting a planted effect, by effect size](results/figures/diag_power_curve.png){width=70%}

### 3.6 Volatility instead of direction

**Table 4. Volatility tests (effect on realised volatility)**

| Test | Effect | t | Adjusted p |
|---|---|---|---|
| Hour with a relevant post, next-4h USD volatility (n = 15,013 hours) | +1.6% | 1.03 | 0.53 |
| AI escalation intensity, same outcome | +2.4% per SD | 0.28 | 0.78 |
| G10 speech day, speaking bank's pair (n = 2,082) | +4.4% | 1.70 | 0.29 |
| Speech day plus next day | +0.7% | 0.41 | 0.78 |
| Absolute tone surprise, pair volatility | −3.2% per SD | −2.00 | 0.29 |
| GPR level (yesterday), next-5-day USD volatility | +2.2% per SD | 1.54 | 0.29 |
| GPR relative to own 60-day average | +1.0% per SD | 0.84 | 0.56 |

Controls are trailing volatility and hour or weekday effects. Nothing is significant after correction, so the text does not predict volatility either.

### 3.7 Surprise instead of raw tone

Markets react to what is new, so each post was re-scored relative to the previous 100 relevant posts and each speech relative to the bank's previous 10 speeches, all strictly earlier. For posts, the nine hourly regressions at the event hour, 1 hour and 4 hours are null (|t| < 0.8), and walk-forward trading on AI surprise loses (−0.59 bp gross, −2.59 bp net). The word-list surprise earns +1.43 bp gross (t = 2.5) but −0.57 bp after costs. For speeches (n = 2,915), the two-day currency move shows no relation to raw tone (−0.11 bp per standard deviation) or to tone surprise (+0.59 bp per standard deviation, t = 0.44).

One result stands out: FinBERT surprise and the dollar's move over the next 24 hours (+3.1 bp per standard deviation, t = 3.16, adjusted p = 0.025 within its 16-test family). Stress tests are mixed. It survives day-clustered errors (t = 2.81), a permutation test (p = 0.002) and winsorising (t = 2.91), but not a one-event-per-day sample (n = 446, t = 1.05) or the first half of the data (t = 1.39). We ran about 90 tests in total, so one p-value near 0.002 is not decisive. It is an exploratory lead that needs fresh data, and it was not a pre-specified horizon.

## 4. Conclusion and Implementation Risks

**What we learn.** Free small models classify this text sensibly, but this does not translate into FX returns. The pipeline passes timing and power checks, so the null is informative: effects of about 1 bp per standard deviation or more at hourly horizons are unlikely, and text does not predict volatility. The one exploratory lead (FinBERT surprise at 24 hours) deserves an out-of-sample test before anyone trades on it. For a practitioner, the lesson is that a cheap text pipeline is not a source of FX alpha, and that the money is better spent on faster data than on bigger models until that is shown otherwise.

Several explanations for the null are plausible, although our data cannot separate them. FX is extremely liquid and posts and speeches are public, so the reaction may be complete within seconds or minutes, before any hourly price. Many posts may be noise that traders ignore, while the few that matter are hard to identify from tone alone. Finally, the sign of the effect may vary with context, for instance a tariff threat that is bullish for the dollar in one episode and bearish in another, which a single score cannot capture. The most useful next steps are therefore minute-level or tick data around each post, richer text features than a tone score, and using text as a risk or volatility flag rather than a directional signal.

**Limitations.**

1. Hourly bars cannot resolve the first minutes after a post. Tick data were not reachable from our environment, so minute data are the main extension, and the simulation shows why they matter.
2. We use small open-source classifiers, two chunks per speech and keyword-selected posts. A frontier model could change the result.
3. The sample covers one political regime (2025–26), 1,294 relevant post-hours and 60 days of 5-minute data, so power is low below 1 bp.
4. Banks are assigned by keyword, and EUR and GBP interest rates end in January 2026 and are forward-filled.
5. Look-ahead in the models' training data cannot be fully ruled out.
6. Multiple testing: about 90 tests were run, some added after seeing results.

**Implementation risks.** A live strategy would face latency, spread widening around announcements (our 2 and 5 bp costs are stress tests), deleted posts, changes to the archive format, and model drift.

**Deviations from the original plan.** We used the CNN archive instead of UCSB, had no 2017–21 tweet training sample (free intraday FX was unavailable), used hourly plus 5-minute data instead of 1-minute, and used free classifiers instead of a paid API. Volatility, surprise and simulation tests were added after supervisor feedback.

## Annex A. Use of generative AI

Claude (Anthropic) was used throughout: to interpret the guidelines, shape the topic, design the methodology, write and debug all code, run the pipeline and draft this text. The author set the objective and constraints, reviewed the outputs and takes responsibility for all claims. Planning prompts are in `docs/AI_planning_chat_log.md` in the repository. Open-source models (zero-shot NLI and FinBERT) performed the text classification.

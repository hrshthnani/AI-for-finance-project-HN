# Do Markets Pay for Reading the President? AI-Scored Political and Central Bank Text and G10 FX Returns

**Harshith Pappu**, MIF, IE University. AI for Finance capstone (Type A). *Draft v2, generated with Claude's help; every number comes from the code in this repository. The student must verify, adapt and take responsibility for the final text (see Section 6).*

---

## Abstract

Can freely available AI models turn political and central bank text into profitable currency trades? We score Donald Trump's Truth Social posts (2025–26) and 2,915 G10 central bank speeches (2018–26) with open-source language models and test them against G10 FX at hourly, 5-minute, daily and monthly frequency. Evaluation is walk-forward, uses only prices that follow publication, includes costs, permutation placebos and false-discovery control, and benchmarks against FinBERT, a word list, a no-text model, carry and momentum. The AI scores are sensible but earn nothing: the hourly strategy returns −0.5 bp per trade before costs (t = −1.2) and −2.5 bp after a 2 bp cost; the central bank portfolio has a Sharpe ratio of 0.01 against 0.35 for carry. To check that the null is not a pipeline artefact we verify timestamps against 5-minute data and run a planted-effect simulation: the pipeline finds a 1 bp effect 89% of the time and never finds an effect planted before the post. Text does not predict volatility either (smallest adjusted p = 0.29), and "surprise" measures change little, with one exploratory lead (FinBERT surprise and the next-24-hour dollar move) that is not robust to every check. For a practitioner, public political and central bank text carries no exploitable FX signal at these frequencies with these tools.

---

## 1. Introduction and business problem

Currency desks read political and central bank communication all day, and language models make doing so nearly free. The business question is concrete: *if a fund scores every presidential post and central bank speech with a free AI model, does the signal earn a return after costs, beyond carry and momentum?* The answer decides whether building such a pipeline for FX is worthwhile.

The setting is attractive. Trump's posts on tariffs, sanctions and the Fed are widely believed to move currencies, and central bank language has been linked to later policy. Against this, FX is the most liquid market in the world and plausibly absorbs public text within seconds. We take a deliberately skeptical, "show me the net PnL" approach and report a rigorous negative result together with every specification we tried. The project has three layers: posts (fast signal), speeches (slow signal) and the Caldara–Iacoviello Geopolitical Risk index (GPR) as a regime variable.

## 2. Data and methodology

### 2.1 Data (free; downloaded by `src/download_data.py`)

| Source | Content | Use |
|---|---|---|
| CNN public archive of Truth Social | 38,313 posts since Feb 2022 (UTC); 13,932 since 1 Jan 2025 | Layer 1 |
| Yahoo Finance | Hourly and 5-minute FX for six majors vs USD; daily G10 FX | Layers 1–2 |
| BIS central bankers' speeches | 6,889 speeches 2018–26, 2,915 from ten G10 banks | Layer 2 |
| FRED / OECD | 3-month rates | Carry |
| Caldara–Iacoviello | Daily GPR | Layer 3 |

Posts are restricted to 2025 onward; reposts, media-only posts (under 40 characters) and duplicates are dropped (6,505 posts), and 2,861 are tagged market-relevant by topic keywords; only these are scored. BIS dates are parsed from URLs because the CSV date column proved unreliable. Banks are assigned by keyword matching.

### 2.2 AI labelling

Two free open-source models run on CPU: a zero-shot NLI classifier (`deberta-v3-xsmall-zeroshot`) and FinBERT. Posts get probabilities for six statements; the *escalation score* is P(trade threat) + P(military threat) − P(deal) − P(peace). Speeches are scored on two 600-character chunks for hawkish versus dovish statements. The models only classify content and never see prices; all labels are cached in `data/labels/`. Small models were chosen under a zero-cost constraint and are the main limitation.

### 2.3 Layer 1 design

Hourly price P(T) is the close of the bar *ending* at T. A post at t is tradable from T0 = floor(t) + 1 hour: entry at P(T0), exit at P(T0 + h), with closed-market posts excluded. The target is a broad-USD index of six majors (bp). The walk-forward sign of the score-to-return relation uses only events whose exit precedes the current entry (minimum 40). The primary horizon (4 hours), the trade threshold and costs (0, 2, 5 bp) were fixed in advance. Benchmarks are FinBERT, a word list and a no-text drift model; we add a permutation placebo (300 shuffles) and latency decay. A 5-minute regression design covers the last 60 days (HC1 errors, Benjamini–Hochberg correction).

### 2.4 Layer 2 design

A currency's month-end signal is the mean tone of its bank's speeches over the previous 180 days (Fed for USD), standardised across currencies, with the sign fixed ex ante (hawkish means stronger currency). The portfolio is long the top three and short the bottom three, entered one business day after month-end, held one month, total return including the interest differential, 2 bp turnover cost. Benchmarks: carry, 12-1 momentum and a word-list tone; placebo of 1,000 cross-sectional shuffles.

## 3. Results

### 3.1 The labels pass sanity checks

The highest-escalation posts concern sanctions, shipping-lane mines and tariff threats; the lowest are ceasefire and peace announcements. AI scores correlate weakly with the word list (Spearman 0.15). Mean speech tone rises from −0.07 in 2020 to 0.11 in 2022–23, matching the tightening cycle.

### 3.2 Layer 1: no tradable edge at hourly frequency

**Table 1. Walk-forward results, 4-hour hold (USD basket, bp per trade)**

| Model | Trades | Gross mean (t) | Net at 2 bp (t) | Net Sharpe |
|---|---|---|---|---|
| AI zero-shot (NLI) | 1,137 | −0.50 (−1.21) | −2.50 (−5.99) | −4.64 |
| FinBERT | 1,160 | 0.04 (0.09) | −1.96 (−4.84) | −3.13 |
| Word list | 2,186 | 0.37 (1.18) | −1.63 (−5.29) | −3.39 |
| No-text drift | 1,137 | 0.10 (0.25) | −1.90 (−4.54) | −2.67 |

Gross returns are indistinguishable from zero, the AI model is no better than the no-text model, and everything loses after costs. The placebo gives p = 0.89, results hold at every horizon from 1 to 24 hours, and high- and low-GPR regimes show the same loss (−2.56 versus −2.47 bp). Hourly regressions (24 tests) show no relation; the smallest adjusted p is 0.58.

### 3.3 Layer 1b: the 5-minute check

For 374 relevant posts (15 September to 4 December 2026) the AI score's coefficient on the 60-minute reaction is +0.24 bp per SD (p = 0.33). FinBERT and the word list reach +0.58 bp per SD (raw p = 0.008), but across 27 tests the smallest adjusted p is 0.115, and half a basis point is below any spread.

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

The placebo gives p = 0.34, and adding AI tone to carry and momentum lowers the Sharpe from 0.16 to 0.09. A post-hoc bank-demeaned tone variant performs worse (Sharpe −0.42).

## 4. Why did it not work? Diagnosing the null

A null is only informative if the pipeline could have found something. Following supervisor feedback we ran three diagnostics; the volatility and surprise tests below were added **after** the first results and are labelled exploratory.

### 4.1 Timestamps and timing

Hourly closes were compared with 5-minute closes over 1,391 overlapping hours. The match is exact (median difference 0.0 bp) when the hourly bar is aligned to the 5-minute bar starting 55 minutes later, i.e. the hourly close is the price at the end of the hour, as assumed; any other alignment differs by at least 1.1 bp. Volatility peaks at 12–15 UTC (London–New York overlap) and relevant posts peak at 19–23 UTC (US evening), as expected for correctly stamped UTC data.

### 4.2 Planted-effect simulation (fake market with a known answer)

Real hourly returns were block-bootstrapped (keeping volatility, jumps and weekend gaps but destroying any link to posts), and an effect of known size tied to the real AI scores was planted. The unchanged pipeline then ran 80 times per scenario.

**Table 3. Share of simulations in which the planted effect is detected (t > 1.96)**

| Planted effect (4-hour USD move per 1 SD of score) | Regression test | Walk-forward strategy |
|---|---|---|
| None | 2.5% | 0% |
| After the post, 0.5 bp | 41% | 25% |
| After the post, 1 bp | 89% | 55% |
| After the post, 2 bp | 100% | 100% |
| Only before the post, 5 bp | 4% | 6% |
| Only in the first hour after the post, 5 bp | 10% | 5% |

The pipeline has the right false-positive rate, finds effects of about 1 bp reliably, and does not pick up an effect that exists only before the post, so there is no timing leak. On real data the 4-hour coefficient is −0.05 ± 0.38 bp per SD, which makes effects of 1 bp or more unlikely. The last row shows the conservative side of our design: a reaction contained entirely within the first hour is invisible to hourly trading, which is why the first-hour diagnostic regression (+0.17 ± 0.29 bp per SD, n = 1,294) and minute data matter.

### 4.3 Do the texts predict volatility instead of direction?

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

Controls are trailing volatility and hour or weekday effects. Nothing is significant after correction.

### 4.4 Surprise instead of raw tone

Markets react to what is new, so we re-scored each post relative to the previous 100 relevant posts, and each speech relative to the bank's previous 10 speeches (all strictly earlier). For posts, the nine hourly regressions at the event hour, 1h and 4h are null (|t| < 0.8), and walk-forward trading on AI surprise loses (−0.59 bp gross, −2.59 net); the word-list surprise earns +1.43 bp gross (t = 2.5) but −0.57 bp after costs. For speeches (n = 2,915), the two-day currency move shows no relation to raw tone (−0.11 bp per SD) or to tone surprise (+0.59 bp per SD, t = 0.44).

One result stands out: FinBERT surprise and the dollar's move over the next 24 hours (+3.1 bp per SD, t = 3.16, adjusted p = 0.025 within its 16-test family). Stress tests are mixed: it survives day-clustered errors (t = 2.81), a permutation test (p = 0.002) and winsorising (t = 2.91), but not a one-event-per-day sample (n = 446, t = 1.05) or the first half of the data (t = 1.39). We ran about 90 tests in total, so one p-value near 0.002 is not decisive. It is an exploratory lead that needs fresh data, not a finding, and it was not a pre-specified horizon.

## 5. Conclusion and implementation risks

**What we learn.** Free small models classify this text sensibly, but this does not translate into FX returns. The pipeline passes timing and power checks, so the null is informative: effects of about 1 bp per SD or more at hourly horizons are unlikely, and text does not predict volatility. The one exploratory lead (FinBERT surprise at 24 hours) deserves an out-of-sample test before anyone trades on it.

**Limitations.**
1. Hourly bars cannot resolve the first minutes after a post. Tick data were not reachable from our environment; this is the main extension, and the simulation shows why it matters.
2. Small open-source classifiers, two chunks per speech and keyword-selected posts; a frontier model could change the result.
3. One political regime (2025–26), 1,294 relevant post-hours and 60 days of 5-minute data; low power below 1 bp.
4. Keyword assignment of banks; EUR and GBP rates end in January 2026 and are forward-filled.
5. Look-ahead in the models' training cannot be fully ruled out; model cards should be checked.
6. Multiple testing: about 90 tests, with post-hoc additions after seeing results.

**Implementation risks.** Latency, spread widening around announcements (our 2 and 5 bp are stress tests), post deletions, archive format changes and model drift.

**Deviations from the plan, disclosed.** CNN archive instead of UCSB; no 2017–21 tweet training sample (free intraday FX unavailable); hourly plus 5-minute data instead of 1-minute; free classifiers instead of a paid API; volatility, surprise and simulation tests added after supervisor feedback.

## 6. Use of generative AI

Claude (Anthropic) was used throughout: interpreting the guidelines, shaping the topic, designing the methodology, writing and debugging all code, running the pipeline and drafting this text. The student set the objective and constraints, reviewed outputs and takes responsibility for all claims. Planning prompts are in `docs/AI_planning_chat_log.md`. Open-source models (zero-shot NLI, FinBERT) performed the text classification.

## Figures

Figure 1 `results/figures/event_study_layer1.png`; Figure 2 `cum_pnl_layer1.png`; Figure 3 `layer1b_reaction_5min.png`; Figure 4 `layer2_cum_returns.png`; Figure 5 `diag_power_curve.png`; Figure 6 `diag_hour_profile.png`.

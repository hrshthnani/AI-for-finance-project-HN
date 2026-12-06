# Do Markets Pay for Reading the President? AI-Scored Political and Central Bank Text and G10 FX Returns

**Harshith Pappu**, MIF, IE University. AI for Finance capstone (Type A). *Draft v1: generated with Claude's help; every number below is produced by the code in this repository. The student must verify, adapt and take responsibility for the final text (see AI-use statement).*

---

## Abstract

Can freely available AI models turn political and central bank text into profitable currency trades? We test two text sources on G10 FX: (i) Donald Trump's Truth Social posts, scored by an open-source zero-shot language model for trade/military escalation versus de-escalation and evaluated at hourly (2025–26, 2,525 post-hours) and 5-minute (last 60 days, 374 posts) frequency; and (ii) 2,915 speeches by ten G10 central banks (BIS archive, 2018–26), scored for hawkishness and used in a monthly cross-sectional currency portfolio. Benchmarks are a no-text drift model, a FinBERT sentiment score, a hand-built dictionary, carry and momentum. Evaluation is walk-forward, uses only prices that follow publication, includes transaction costs and permutation placebos, and controls the false-discovery rate. The AI scores are sensible (central bank tone rises in the 2022–23 tightening cycle; post scores flag sanctions and ceasefires correctly), but they do not earn money. The hourly strategy has a gross return of −0.5 bp per trade (t = −1.2) and loses 2.5 bp per trade after a 2 bp cost (placebo p = 0.89). The central bank portfolio has a Sharpe ratio of 0.01 (placebo p = 0.34) against 0.35 for carry. A few 5-minute effects of about 0.5 bp per standard deviation of tone do not survive multiple-testing correction (smallest adjusted p = 0.115) and are smaller than any realistic spread. For a practitioner, the conclusion is that, at these frequencies and with these tools, the FX market leaves no exploitable text signal in public political or central bank communication.

---

## 1. Introduction and business problem

Currency desks and macro funds read political and central bank communication continuously, and the cost of doing so with language models has fallen to almost zero. This raises a concrete business question: *if a fund automatically scores every presidential post and every central bank speech with a free AI model, does the resulting signal earn a return after costs, over and above carry and momentum?*

The question matters because the answer decides whether to build a text pipeline for FX. Two features make the setting attractive. First, Trump's posts on tariffs, sanctions and the Federal Reserve are widely believed to move currencies. Second, central banks communicate in language that academic work has linked to future policy. Against this, FX is the most liquid market in the world and is likely to absorb public text within seconds.

We take a deliberately skeptical, "show me the net PnL" approach. The contribution is not a new model but a careful measurement under strict timing and cost discipline, including a clean negative result and a full disclosure of how many specifications were tried. Our project is structured in three layers: a fast layer (posts), a slow layer (central bank speeches) and a regime variable (the Caldara–Iacoviello Geopolitical Risk index, GPR) used for conditioning.

## 2. Data and methodology

### 2.1 Data (all free and downloadable by `src/download_data.py`)

| Source | Content | Use |
|---|---|---|
| CNN public archive of Truth Social | 38,313 posts since Feb 2022, UTC timestamps; 13,932 since 1 Jan 2025 | Layer 1 |
| Yahoo Finance (yfinance) | Hourly and 5-minute FX for six majors (EUR, GBP, JPY, CHF, CAD, AUD vs USD); daily G10 FX | Layers 1–2 |
| BIS central bankers' speeches | 6,889 speeches 2018–26, of which 2,915 are from ten G10 central banks | Layer 2 |
| FRED / OECD 3-month rates | G10 short rates | Carry benchmark |
| Caldara–Iacoviello GPR (daily) | Geopolitical risk, 7-day average | Layer 3 |

**Cleaning.** Posts are restricted to 2025 onward (hourly FX is available for this period), reposts and posts with fewer than 40 characters (mostly media-only) are removed and duplicates dropped, leaving 6,505 posts. A dictionary of topic tags (tariffs, China, Fed, war, dollar, etc.) marks 2,861 posts as market-relevant; only these are scored by the models. The BIS CSV's date column proved unreliable (it disagrees with the publication date embedded in the URL), so dates were parsed from the URL. The central bank of each speech is assigned by keyword matching on the speech description and title.

### 2.2 AI labelling

We use only free, open-source models run on CPU: a zero-shot natural-language-inference classifier (`deberta-v3-xsmall-zeroshot-v1.1-all-33`) and FinBERT (`ProsusAI/finbert`). Posts receive probabilities for six statements (threatens tariffs or escalates trade conflict; announces a deal or reduces tariffs; threatens military action or sanctions; announces peace or a ceasefire; criticizes the Fed; other). The *escalation score* is P(trade threat) + P(military threat) − P(trade deal) − P(peace). Speeches are scored on two chunks of 600 characters each for "hawkish" versus "dovish" statements, averaged to a tone score. A paid frontier model would be a stronger labeller; we use small models because the project had a zero-cost constraint, and we flag this as the main limitation. The models only classify the content of text and never see prices.

All labels are cached in `data/labels/`, so no downstream result depends on re-running a model.

### 2.3 Layer 1 design: avoiding timing leakage

Hourly price P(T) is the close of the bar *ending* at hour mark T. A post at time t is tradable from T0 = floor(t) + 1 hour; entry at P(T0), exit at P(T0 + h). Posts when the FX market is closed are excluded. The "event-hour response" P(T0) − P(floor(t)) is used for diagnostics only. The target is the return of an equal-weighted broad-USD index (six majors, in basis points).

The strategy is walk-forward: at each event, the sign of the score-to-return relationship is estimated only on earlier events whose *exit* time is before the current entry (no overlap leakage), after a minimum of 40 completed events. A trade is taken if the score deviates from its past mean by more than the past 60th percentile of absolute deviations. The holding period of 4 hours was fixed in advance; other horizons are robustness checks. Costs are 0, 2 and 5 bp round trip.

Benchmarks: FinBERT (negative minus positive probability), a dictionary count of escalation versus de-escalation words, and a no-text model that trades the same events in the direction of past drift. We add a permutation placebo (300 shuffles of scores across events) and a latency-decay test (delaying entry by 1, 2, 4 hours). Because Yahoo offers 5-minute data only for the last 60 days, we also run a regression design at 5/30/60 minutes (HC1-robust errors) with a Benjamini–Hochberg false-discovery correction across all 27 tests.

### 2.4 Layer 2 design

For each month-end, a currency's signal is the mean tone of its central bank's speeches over the previous 180 days (Fed for USD), standardized across currencies. The sign is fixed ex ante (hawkish means currency up), so there are no fitted parameters. The portfolio goes long the top three and short the bottom three currencies, equal-weighted, entered one business day after month-end, held one month, with total return including the interest differential and a 2 bp turnover cost. Benchmarks are carry, 12-1 momentum, their combination and the dictionary tone. A placebo shuffles the signal across currencies 1,000 times.

### 2.5 Layer 3 (regime)

GPR (7-day average, lagged one day) is used to split events into high and low geopolitical-risk regimes relative to the expanding median.

## 3. Results

### 3.1 The labels pass sanity checks

The highest-escalation posts are about sanctions on Russia, mines in the Strait of Hormuz and tariff threats; the lowest are ceasefire and peace-plan announcements. The AI score is only weakly correlated with the dictionary score (Spearman 0.15 at post level), so the two methods are not interchangeable. For speeches, mean AI tone rises from −0.07 in 2020 to 0.11 in 2022 and 2023, consistent with the global tightening cycle, and correlates 0.44 (Spearman) with the dictionary tone.

### 3.2 Layer 1: no tradable edge at hourly frequency

**Table 1. Walk-forward results, 4-hour holding period (USD basket, bp per trade)**

| Model | Trades | Gross mean (t) | Net mean at 2 bp (t) | Net Sharpe at 2 bp |
|---|---|---|---|---|
| AI zero-shot (NLI) | 1,137 | −0.50 (−1.21) | −2.50 (−5.99) | −4.64 |
| FinBERT | 1,160 | 0.04 (0.09) | −1.96 (−4.84) | −3.13 |
| Dictionary | 2,186 | 0.37 (1.18) | −1.63 (−5.29) | −3.39 |
| No-text drift | 1,137 | 0.10 (0.25) | −1.90 (−4.54) | −2.67 |

Gross returns are statistically indistinguishable from zero for every model, and the AI score is not better than the no-text drift model. After costs all strategies lose money. The permutation placebo gives p = 0.89 for the AI model net of 2 bp, i.e. random scores do as well. Results are the same at every horizon from 1 to 24 hours (net means between −2.2 and −2.7 bp), and delaying entry changes nothing, because there is no gross return to decay. High- and low-GPR regimes show the same net loss (−2.56 versus −2.47 bp).

Hourly regressions of the response on the standardized score (24 tests, including an exploratory tariff-only subset) show no relation; the smallest FDR-adjusted p-value is 0.58. The event-study figure (Figure 1) shows overlapping confidence bands for escalatory and de-escalatory posts over the 24 hours after a post.

### 3.3 Layer 1b: the 5-minute check

For 374 market-relevant posts from 15 September to 4 December 2026, the AI score's coefficient on the 60-minute reaction is +0.24 bp per standard deviation (p = 0.33). FinBERT and the dictionary show larger raw estimates (up to +0.58 bp per SD, raw p = 0.008), but out of 27 tests the smallest Benjamini–Hochberg adjusted p-value is 0.115, so none is significant at a 10% false-discovery rate. Even if they were, a move of about half a basis point per standard deviation is below the bid-ask spread of any G10 pair. The sample is too small to say more about the timing of any such effect.

### 3.4 Layer 2: central bank tone does not beat carry

**Table 2. Monthly G10 portfolios, 105 common months, net of 2 bp turnover cost**

| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown |
|---|---|---|---|---|
| Carry | 1.9% | 5.4% | 0.35 | −7.1% |
| Momentum (12-1) | −0.2% | 7.1% | −0.03 | −16.6% |
| Carry + Momentum | 0.9% | 5.6% | 0.16 | −12.0% |
| Dictionary tone | −0.5% | 4.8% | −0.10 | −10.9% |
| **AI tone (zero-shot)** | **0.1%** | **4.8%** | **0.01** | **−8.9%** |
| Carry + Momentum + AI tone | 0.5% | 5.1% | 0.09 | −11.3% |

The AI-tone portfolio has a Sharpe ratio of 0.01 (placebo p = 0.34). Adding it to carry and momentum lowers the Sharpe ratio from 0.16 to 0.09. A **post-hoc** variant that removes each bank's own long-run tone (added after seeing the first result, so it should be read as exploratory) performs worse (Sharpe −0.42, 93 months). We report this because it counts as a second specification: in total we evaluated one primary and one post-hoc specification for Layer 2 and three models at five horizons for Layer 1.

## 4. Conclusion and implementation risks

**What we learn.** Free, small language models can classify political and central bank text sensibly, but this does not translate into FX returns. At hourly and monthly frequency there is no gross edge, and costs make any naive implementation lose money. At the 5-minute level, tiny effects exist in raw statistics but do not survive multiple-testing correction. The economically relevant answer for a fund is therefore "do not expect alpha from a cheap text pipeline on these sources"; the value of text is more plausibly in risk management, for example flagging periods of elevated event risk, which we do not test here.

**Limitations.**
1. Hourly bars cannot resolve the first minutes after a post, where information is most likely to be priced. Tick data (Dukascopy) were not reachable from our environment; this is the most important extension.
2. We use small open-source classifiers rather than a frontier model, and score only two 600-character chunks per speech and only posts with topic keywords. A stronger labeller could change the conclusion.
3. The hourly sample (2025–26) is a single political regime with 1,294 relevant post-hours; 5-minute data cover only 60 days. Power against effects below 1 bp is low.
4. Central bank assignment relies on keyword matching; euro-area and UK interest-rate series end in January 2026 and are forward-filled for carry.
5. Look-ahead in the models' own training cannot be fully ruled out. The classifiers are small general-purpose models that were not trained to forecast prices and are used only to label content; the model card should be checked for the training cutoff.

**Implementation risks.** Even with an edge, live use would face latency, spread widening around announcements (our 2 and 5 bp costs are a stress test of this), post deletions or edits, API/format changes in the post archive, and model drift.

**Deviations from the original plan, disclosed.** We used the CNN archive rather than the UCSB archive (UTC timestamps), dropped the 2017–21 tweet training sample because free intraday FX before 2024 was not available, used hourly plus 5-minute rather than 1-minute data, and used free open-source classifiers rather than a paid API.

## 5. Use of generative AI

Claude (Anthropic) was used throughout: interpreting the guidelines, proposing and refining the topic, designing the methodology, writing and debugging all code, running the pipeline, and drafting this manuscript. The student's role was to set the objective and constraints (zero cost, deadline), review the outputs, and take responsibility for all claims. Planning prompts are in `docs/AI_planning_chat_log.md`. AI models also performed the text classification itself (zero-shot NLI, FinBERT), as described in Section 2.2.

## Figures

- Figure 1: `results/figures/event_study_layer1.png`: USD reaction around posts.
- Figure 2: `results/figures/cum_pnl_layer1.png`: walk-forward PnL by model.
- Figure 3: `results/figures/layer1b_reaction_5min.png`: 5-minute reaction.
- Figure 4: `results/figures/layer2_cum_returns.png`: monthly G10 portfolios.

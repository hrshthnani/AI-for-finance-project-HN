# AI for Finance Capstone: Planning Chat Log

**Student:** Harshith Pappu (MIF, IE University)
**Course:** AI for Finance, Prof. Josep Gisbert
**AI tool used:** Claude (Anthropic), model Claude Opus 5.5, via claude.ai
**Date of conversation:** 6 December 2026
**Purpose of this document:** a transparent record of how generative AI was used to scope and plan the individual capstone project, as the course AI policy requires.

---

## 1. Materials given to the AI

- `AI_for_Finance_Capstone_Guidelines.pdf` (course guidelines)
- `AI_for_Finance_Capstone_Rubric.pdf` (grading rubric)
- `AI_Finance_Papers_120_Real_Estate.pdf` (list of 120 approved AI-in-finance papers)
- `Cool_Datasets_Final.pdf` (suggested datasets list)
- Course syllabus (attached to the Claude project)

---

## 2. Conversation

### Prompt 1 (student)
> i need a super cool, impressive project for this. very important. explain me what the project is and what are the deliverables first. then give me ideas. check the syllabus in context.

### Response 1 (Claude), summary

**What the capstone is**
- An individual project worth 50% of the course grade, due at the start of Session 13.
- Type A (free application): solve a current financial problem with AI on real data, and measure the economic value against benchmarks.
- Type B (replication): replicate a model from an approved paper and apply it to a new context.

**Deliverables**
1. A manuscript of 2,000–3,000 words: abstract (at most 250 words), introduction and business problem, data and methodology, empirical results, conclusion and implementation risks, plus a statement of how GenAI was used.
2. A reproducible GitHub repo or Colab notebook that regenerates every table and figure.
3. A presentation and defense: 2 minutes of presentation, then 1 question from the professor.

**Rubric breakdown:** problem formulation 15, data engineering and rigor 25, results and financial validation 25, code and reproducibility 20, communication 15.

**Takeaways from the rubric:**
- Half the grade is rigor and financial validation: leakage, look-ahead bias, time-series cross-validation, Sharpe, drawdowns, costs, robustness.
- Data must be freely downloadable so the code can be reproduced.
- The 2-minute presentation needs a one-sentence story and one key chart.

**Ideas proposed, ranked:**
1. LLM-scored hawkish/dovish tone of central bank speeches (BIS dataset) as a G10 FX/rates trading signal, with LLM look-ahead bias as the main rigor point. (Recommended.)
2. Volatility forecasting, ML vs HAR, measured through vol-targeting and VIX strategies.
3. A "Lazy Prices" (Cohen et al. 2020) replication using LLM embeddings on SEC 10-K filings.
4. A "Predictably Unequal?" (Fuster et al. 2022) replication on Freddie Mac mortgage data.
5. Deep RL optimal execution vs TWAP and Almgren–Chriss.

---

### Prompt 2 (student)
> can we make something like predicting fx based on president and central bank speeches? like all the presidents speeches(especially trump), geopolitics and central bank speeches

### Response 2 (Claude), summary

Claude agreed the idea is viable. It warned that "all presidents + geopolitics + central banks" is too broad, and proposed giving each source its own role.

**Proposed project:** "Tariffs, Tweets & Hawks: Trading FX on Political and Central Bank Text"

- **Layer 1, Trump posts (fast signal):** Truth Social posts (American Presidency Project, UCSB) plus 2017–2021 tweets (Trump Twitter Archive). An LLM tags each post with topic, direction (escalation or de-escalation) and target currency. Intraday FX reaction is measured 5, 30 and 60 minutes after each post. Out-of-sample design: train on the 2018–19 trade war, test on the 2025–26 tariff period.
- **Layer 2, central bank speeches (slow signal):** BIS speeches dataset, with an LLM hawkish/dovish score per currency, used as a monthly G10 cross-sectional signal alongside carry and momentum.
- **Layer 3, geopolitics (regime variable):** the existing Caldara–Iacoviello Geopolitical Risk index (daily) and the new LLM-based AI-GPR index, used as conditioning features rather than built from scratch.

**Rigor points raised:**
- High-frequency event windows give causal identification.
- Intraday timing leakage: using daily close-to-close returns would include moves that happened before the post.
- LLM look-ahead bias: the LLM only classifies content and never predicts outcomes; it is benchmarked against FinBERT and a dictionary method, and ideally a model whose training cutoff precedes the test period.
- Metrics: Sharpe, hit rate, drawdown, costs modelled as wider spreads around events, and latency decay (reacting 1, 5 or 15 minutes late).
- Benchmarks: a model without text, a dictionary sentiment model, and a placebo test with random timestamps.

**Risks flagged:** access to free 1-minute FX data (HistData/Dukascopy), whether posts have timestamps, a small event sample (so keep the models simple), dropping "all presidents" to avoid noise, and keeping the framing about market impact rather than politics.

**Sources found by web search:** the UCSB American Presidency Project Truth Social archive; Caldara & Iacoviello GPR data page (matteoiacoviello.com/gpr.htm); the AI-GPR index (matteoiacoviello.com/ai_gpr.html).

---

### Prompt 3 (student)
> can u build it? we obviously gotta use AI for this project end to end. what do u need to build this project? and can u build it on github?

### Response 3 (Claude), summary

Claude said it can build the code, pipeline, backtests, figures and a manuscript draft as a GitHub repo, provided AI use is acknowledged. It checked its environment and found two blockers:

1. **GitHub was not connected** to the student's Claude account. The options are to connect GitHub or to receive a zip and push it manually.
2. **Claude's workspace could not reach the data sources** (UCSB, BIS, FRED, HistData, Dukascopy, the GPR site, Hugging Face). The plan is for Claude to write a download notebook that the student runs in Google Colab, after which the student shares the outputs back. This also meets the reproducibility requirement.

**Decisions requested from the student:**
- The date of Session 13, which sets the scope.
- The choice of LLM for labelling: a paid API (Claude or OpenAI, roughly $5–20, with the key stored in Colab Secrets and never shared in chat) or an open-source model on Colab GPU. Either way, LLM outputs are cached in the repo for reproducibility.
- Whether the repo is public or private.

**Planned repo structure:**
```
fx-political-text/
├── README.md              (reproduction steps, data sources, AI-use statement)
├── notebooks/
│   ├── 01_download_data
│   ├── 02_llm_labeling
│   ├── 03_event_study
│   ├── 04_models         (baselines vs LLM features, walk-forward CV)
│   └── 05_backtest       (Sharpe, costs, latency decay, robustness)
├── src/
├── data/labels/          (cached LLM outputs)
└── paper/
```

**Individual accountability:** Claude noted that the project is individual and that the grade depends on the student understanding every component. It committed to writing a defense guide that explains each design choice, how leakage is avoided, and likely professor questions with answers. The student remains responsible for understanding and verifying all the work.

---

### Prompt 4 (student)
> make a document of this chat and send me, ill paste it on my university claude account to make everything transparent

### Response 4 (Claude)
This document.

---

## 3. Status at the end of this conversation

- **Topic chosen (tentative):** FX reactions to Trump posts, central bank speeches and geopolitical risk, using LLM text classification, intraday event studies and backtests that include costs.
- **No code has been written yet.**
- **Pending:** the Session 13 date, the LLM choice, the GitHub connection, and the student running the data-download notebook in Colab.

## 4. Draft AI-use acknowledgment (course format)

> I acknowledge the use of Claude (Anthropic, https://claude.ai) to interpret the capstone guidelines and rubric, generate and compare project ideas, design the methodology (data sources, leakage controls, benchmarks, evaluation metrics), and [to be completed: write/debug code, label text data, draft sections of the manuscript]. The prompts used include those listed in this chat log. The outputs were reviewed, verified and adapted by me, and I take full responsibility for all code, results and interpretation.

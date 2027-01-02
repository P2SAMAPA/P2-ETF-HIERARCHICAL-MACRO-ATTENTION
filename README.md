# P2-ETF-HIERARCHICAL-MACRO-ATTENTION v2 — regime retrieval on a release-dated macro layer

Predicts the **top 3 ETFs for the next US trading day** (the primary output), and for 5- and 21-day holds (secondary, research), from a two-level model: a daily ETF layer and a slow macro layer joined by **regime retrieval**.

## Why v2 (what v1 showed on real data)
v1 (a learned hierarchical attention network, evaluated on the last 5 years) never passed its held-out gate in 15 refit blocks, and the attention added nothing over the same macro summary; the network was also a less efficient learner than LightGBM. Its macro layer had only VIX, T10Y2Y and DXY.
v2 changes four things, **all fixed before any real-data run** (the results file stores a fingerprint of these settings; the dashboard prints it, so a changed setting is visible):
1. **Evaluation from 2013-01-02** with annual refits (about 14 blocks, ~3,400 days) instead of the last 5 years.
2. **Three horizons**: 1 day (primary) and 5 / 21 days. The secondary horizons are six extra tests, so they need IC t >= 2.5 (paired t >= 2.5 against the best competitor) to count; they are evaluated on NON-OVERLAPPING periods (every h-th day) with costs charged per rebalance.
3. **Release-dated FRED macro data** (below) in addition to VIX / T10Y2Y / DXY from the master data.
4. **A simpler model**: the attention network is replaced by **regime retrieval** (a nearest-neighbour attention over months) feeding a **LightGBM LambdaRank** ranker, averaged over 2 seeds; after the held-out gate passes it is **refit on ALL data up to the refit date, including the held-out year** (v1's live model never saw the most recent year).

## The cited paper
Oliveira, Wood, Zohren, Cucuringu & Fujita, "Macro-aware time series forecasting via hierarchical mixed-frequency attention models", arXiv:2606.00624 (2026): monthly macro keys/queries, daily values, weights projected onto the daily grid; studied on 55 futures (momentum and carry), not ETF next-day ranking; walk-forward re-estimation and cost-aware evaluation are listed there as future work.

## Macro layer (needs the `FRED_API_KEY` secret)
Series (`config.FRED_SERIES`): initial claims (4-week average, weekly), NFCI (weekly), unemployment, payrolls (12-month change), CPI (12-month change) (monthly), Baa spread, 10-year breakeven, 10-year real yield, 2-year yield, WTI (daily), plus VIX, T10Y2Y, DXY from the master data.
**Every value is dated by the day it was first published.** FRED is asked for the initial release of each observation (`output_type=4` over the full real-time period, verified in the FRED API documentation); each row's `realtime_start` is its first-publication day and is used when plausible (observation date <= release <= observation date + `max_lag`).
Otherwise (archive artefacts: observations that pre-date ALFRED's vintage archive show the archive's first day) the value is assumed public `fixed_lag` calendar days after its observation date (conservative: e.g. 45 days for CPI, 38 for payrolls and unemployment). A day's feature row only ever contains values public on or before that day (tested).
Initial-release values are used, so later revisions never leak backwards. If the key is missing or a series fails, the series is skipped and reported (dashboard tab "Macro data"); the rest of the run continues.
Features per series: the trailing 5-year z-score of the level and the 21- and 63-day changes (standardized with expanding statistics), plus two market-wide features from the ETFs (month-to-date equal-weight return, dispersion).

## Regime retrieval
For day t, take the completed months before the current month whose h-day outcomes are already realized (last day of the month + h <= t), measure the distance between today's macro state and each month's end-of-month state, keep the K=24 nearest with weights exp(-d / median d), and give each ETF the
weighted average of its mean relative outcome in those months. Only months whose outcomes are already known are used (tested: rewriting the future leaves every earlier retrieval value unchanged).

## Ranker, gate, controls
* Features per (day, ETF): 13 daily features, the macro state, the retrieval features, ETF id. LightGBM LambdaRank (relevance = the quintile of the relative outcome within the day), labels enter training only once realized (rows s <= refit date - h).
* **Gate**: the last 252 labelled days before each refit are held out: the first half chooses the number of trees, the second half (never used for selection) must give a held-out IC with t >= 1.65 or the model **abstains** for that block (IC counted as 0, no trade). For h > 1 the daily ICs of overlapping outcomes are strongly autocorrelated, so the t-statistic uses n/h effective observations
  (the raw statistic had a spread of 1.5 at 5 days and 4.8 at 21 days in the null world and would have let 14% and 36% of null fits pass; the adjusted one gave 7% and 0% in 14 fits each).
* **Competitors on identical rows** (the verdict compares with the best): the same model without retrieval (`macro_rank`), without macro (`lgbm_rank`), LightGBM regression (the earlier competitor), rolling and fixed ridge, per-ETF ridge + macro, momentum.
  **Controls** (not competitors): the engine with a regression loss, and with macro/retrieval taken from a random earlier day (the paper's shuffled-macro control).
* **Verdict** (per horizon): Supported = IC t >= 1.65 (2.5 for 5/21 days) AND beats the best competitor (paired t at the same level) AND the top 3 pays after 15 bps round trip; Suggestive = IC t >= 1.0 (2.0) and beats it at that level; otherwise Not supported.

## Validation (synthetic markets with a known predictable component; 2 seeds per world; 2,600 days, the last 1,000 evaluated in 4 annual blocks; the SAME code path as real data)
| world (predictable share) | macro figure dated by | horizon | verdicts | engine IC (active) | no-retrieval IC | no-macro IC | shuffled-macro IC | engine - no-macro (t) | engine - shuffled (t) |
|---|---|---|---|---|---|---|---|---|---|
| null (3%) | proper | 1d | Not supported x2 | +0.001 (13%) | +0.000 | +0.000 | +0.000 | +0.2 | +0.2 |
| null (3%) | proper | 5d | Not supported x2 | +0.000 (0%) | +0.000 | +0.000 | n/a | +0.0 | n/a |
| null (3%) | proper | 21d | Not supported x2 | -0.007 (12%) | +0.000 | +0.003 | n/a | -0.9 | n/a |
| fast (4%) | proper | 1d | Not supported x2 | +0.172 (100%) | +0.172 | +0.170 | +0.172 | +0.9 | +0.2 |
| regime_fast (4%) | proper | 1d | Supported x1, Suggestive x1 | +0.127 (100%) | +0.122 | +0.113 | +0.111 | +3.8 | +4.1 |
| regime_fast (4%) | proper | 21d | Not supported x2 | +0.396 (100%) | +0.377 | +0.284 | n/a | +4.3 | n/a |
| macro_leak (3%) | proper | 1d | Not supported x2 | +0.007 (13%) | +0.020 | +0.025 | +0.016 | -3.8 | -2.2 |
| macro_leak (3%) | leaky | 1d | Not supported x2 | +0.067 (75%) | +0.060 | +0.025 | +0.019 | +6.6 | +7.6 |
| macro_leak (3%) | no_fred | 1d | Not supported x2 | +0.017 (37%) | +0.024 | +0.025 | +0.012 | -2.0 | +1.2 |

How to read it:
* **Quiet when nothing is there** (null): every verdict is Not supported; a ranker was allowed to speak in 5 of 88 gated null fits (5.7%; nominal 5%).
* **The release dating matters** (macro_leak): a monthly activity figure that drives returns during the month is published after it ends. Dated by release, the engine's IC is about zero (the figure cannot help before it is public); dated by the period it describes it jumps from +0.007 to +0.067 (no figure at all: +0.017), an illusion. The pipeline dates by release.
* **Macro and retrieval help where macro is informative** (regime_fast): the engine beats the no-macro ranker and the shuffled-macro control significantly at 1 day and even more at 21 days; retrieval adds only a little beyond the macro state itself.
* **Where it is not informative** (fast) the engine matches the no-macro ranker and the classical models do as well or better, so "Not supported" is the verdict whenever the best competitor is at least as good.
* Honest limit of the synthetic worlds: persistent effects are also visible in the ETFs' own recent returns, so it is hard to make macro strictly necessary; the controls therefore show a small edge, not a large one.

## Runtime
Measured on synthetic data at production scale (43 ETFs, 4,900 days, 13 macro series): about 65 s per refit block for every variant at every horizon at the largest training size, so about 10 minutes for a large universe (14 blocks) and about 25 minutes for the whole daily run (3 universes + live fits) against the 60-minute workflow limit.

## NOT verified
* **Not run on real data; the real FRED responses were not seen.** The FRED requests were tested against mock responses in the documented JSON layout (including the `realtime_start` field and "." for missing values), not against the live API. The first-release-date handling relies on ALFRED's `output_type=4`; if a series fails to load, the run says which and continues.
* The availability fallback (fixed lags) is a judgement call; release times within a day are not modelled (values are treated as known from the release day's close).
* Hyper-parameters (K = 24, trees grid, gate level, lags) were set on the synthetic worlds and the documentation only, never on the real data.
* Six engines before this one found no tradeable daily edge; the most likely real-data outcome here is also "Not supported".

## Setup
Add the repository secret **FRED_API_KEY** (GitHub -> Settings -> Secrets and variables -> Actions) next to `HF_TOKEN`. Run `python trainer.py`; results go to `P2SAMAPA/p2-etf-hier-macro-attn-results`.
Every module carries a literal `CODE_VERSION`; `trainer.py` refuses a mixed set and names the stale file - **replace all files together**.

## Files
`config.py` (pre-registered settings) · `fred.py` · `macro.py` · `retrieval.py` · `targets.py` · `evaluate.py` · `simworld.py` · `validation.py` · `trainer.py` · `streamlit_app.py` · `features.py` · `push_results.py` · `data_manager.py` · `us_calendar.py` · `validation_results.json` · `.github/workflows/daily_run.yml`. Not financial advice.

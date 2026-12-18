# P2-ETF-HIERARCHICAL-MACRO-ATTENTION — Hierarchical Mixed-Frequency Financial Learning

Predicts the **top 3 ETFs for the next US trading day** (highest expected next-day return, ranked cross-sectionally) with a two-level model: a **daily ETF layer** and a **slower macro layer** joined by hierarchical cross-attention.

## The cited paper (verified)
Oliveira, Wood, Zohren, Cucuringu & Fujita, **"Macro-aware time series forecasting via hierarchical mixed-frequency attention models"**, arXiv:2606.00624 (30 May 2026; Kieran Wood is the second author). Its mechanism: attention queries and keys on a **monthly macro grid**, values that keep the
**daily** market information, and the monthly weights **projected onto the daily grid**. It studies **55 futures** (time-series momentum and carry), not ETF next-day ranking, and itself lists walk-forward re-estimation and transaction-cost-aware evaluation as future work.
Its ablations (an LSTM with the same macro features does worse; shuffling the macro contexts hurts) are replicated here as the `flat` and `hier_shuffled` controls.

## What the macro layer is built from (a limit you should know)
The shared dataset has only **VIX, T10Y2Y and DXY** (daily, market-based) for the full history; the credit spreads start around 2022 and are not used. There is **no weekly claims, CPI or employment data**. The "slow layer" is therefore built from
**weekly and monthly aggregates of those three series plus market-wide state derived from the ETFs themselves** (monthly sum of the equal-weight vol-scaled return, mean cross-sectional dispersion). That is a weaker test of the paper's idea than real macro releases would be.
Genuine low-frequency series can be added later; they would need publication lags to avoid look-ahead.

## Method
* **Macro tokens** (`macro.py`): for each day, 13 monthly tokens = the current month-to-date plus the 12 previous completed months; per series a trailing 5-year level z-score, the change since the previous month-end and the within-month variability, plus the two market-wide features; expanding (causal) standardization. A completed month's token never contains anything after its own month end (tested).
* **Network** (`model.py`, JAX, ~4k parameters): daily embeddings of the last 252 days (every second day, plus the last 5 days at full resolution) -> **query = current month's token, keys = all monthly tokens** -> monthly weights, **projected onto the daily grid** and used to re-weight the daily embeddings;
  head = [regime-weighted history, recent days, ETF embedding, macro summary] plus a low-rank ETF x macro bilinear term. Modes: `hier`, `flat` (same macro summary, no attention), `fast` (no macro), `hier_shuffled` (each day's macro replaced by that of a random EARLIER day).
* **Training**: MSE on the vol-scaled relative next-day return, AdamW-style decay, cosine learning rate; before every refit the last 252 days are held out: the **first half selects the checkpoint, the second half (never used for selection) decides whether the model speaks** (held-out IC t >= 1.65), otherwise it **abstains**.
* **Competitors on identical rows** (the verdict compares with the best): `flat`, `fast`, rolling ridge, fixed ridge, LightGBM, **LightGBM + macro + ETF id**, **per-ETF ridge + macro**, momentum. `hier_shuffled` is a control, not a competitor.
* **Verdict**: Supported = IC t >= 1.65 AND beats the best competitor (paired t >= 1.65) AND the daily top-3 pays after 15 bps round trip; Suggestive = IC t >= 1 and beats it with t >= 1; otherwise Not supported. The reason also reports whether the macro layer contributes (hier vs fast and vs shuffled).

## Validation (synthetic mixed-frequency markets with a KNOWN predictable component; 2 seeds each, 1500 days, 400 evaluated, same code path as real data)
| world (predictable share) | verdicts | hier IC (active) | flat IC | fast IC | shuffled IC | best feature model | hier minus fast / shuffled / flat (mean paired t) |
|---|---|---|---|---|---|---|---|
| null (2%) | Not supported x2 | -0.006 (32%) | -0.006 | +0.000 | -0.004 | ridge_macro +0.025 | -0.67 / -0.15 / -0.21 |
| fast (5%) | Not supported x2 | +0.113 (100%) | +0.110 | +0.109 | +0.106 | fixed_ridge +0.189 | +0.86 / +1.41 / +1.26 |
| macro_event (10%) | Not supported x2 | +0.035 (82%) | +0.036 | +0.000 | -0.010 | ridge_macro +0.052 | +2.73 / +3.16 / -0.90 |
| macro_interaction (6%) | Not supported x2 | +0.000 (0%) | +0.000 | +0.000 | +0.000 | lgbm_macro +0.141 | +0.00 / +0.00 / +0.00 |

How to read it:
* **It stays quiet when there is nothing** (null): measured separately, the gate's false-positive rate on 20 null fits was 5% (1 of 20; gate t mean -0.06, sd 1.2). A per-ETF macro ridge that showed +0.025 in the 2-seed null was chance (24 seeds: mean IC -0.004).
* **It uses macro information when macro is necessary** (macro_event): hier beats fast-only and the shuffled-macro control clearly, exactly as the paper's ablations predict.
* **The attention adds nothing over the same macro summary**: hier vs flat is not positive in any world.
* **The network is a less efficient learner than the classical alternatives at this sample size**: in the one-day-reversal world and in the macro_event world the ridge / LightGBM models reach a higher IC, and in macro_interaction the network abstains while LightGBM-with-macro finds the effect. So "Not supported" is the expected verdict whenever the best competitor is stronger.
* The seed-to-seed spread of IC is about 1.25x what independent days would imply, so the t-statistics are mildly liberal.

## Runtime
Measured on synthetic prices at production scale (43 ETFs, 4,900 days): about 91 s per refit block with all four network variants and the competitors; a full run (3 universes, 5 blocks each, plus final fits) is estimated at about 20 minutes against the 60-minute workflow limit.

## NOT done / not verified
* **Not run on real data.** The most likely real-data outcome, given every earlier engine and these validation results, is "Not supported".
* A single-seed-per-world validation of 2 seeds is small; the gate calibration (20 null fits) and the competitor null check (24 seeds) are separate.
* The macro layer uses only three daily market series (see above); the paper's setting uses genuine macro data.
* Hyper-parameters (lookback 252, 13 monthly tokens, 300 steps, gate 1.65) were set on the synthetic worlds only.

## Files
`config.py` · `features.py` (panel) · `macro.py` (tokens, month grid) · `model.py` (network, training, gate) · `evaluate.py` (walk-forward, competitors, verdict) · `simworld.py` · `validation.py` · `trainer.py` · `streamlit_app.py` · `push_results.py` · `data_manager.py` · `us_calendar.py` · `validation_results.json` · `.github/workflows/daily_run.yml`.
Every module carries a literal `CODE_VERSION`; `trainer.py` refuses a mixed set and names the stale file - **replace all files together**.

Run: `python trainer.py` (needs `HF_TOKEN`; results go to `P2SAMAPA/p2-etf-hier-macro-attn-results`; the dashboard reads them). Not financial advice.

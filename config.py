"""
config.py  —  P2 HIERARCHICAL-MACRO-ATTENTION (predict the top-3 ETFs for the next US trading day)

A two-level mixed-frequency model:
  fast layer   each ETF's daily dynamics over the last LOOKBACK days (vol-scaled returns), embedded day by day
  slow layer   MACRO TOKENS on a monthly grid (the current month-to-date plus the previous N_MONTHS-1 completed months), each token describing the macro / market state of that month
A hierarchical cross-attention takes the CURRENT macro token as the query and all monthly tokens as keys, giving an attention weight per month; those monthly weights are PROJECTED ONTO THE DAILY GRID
(every day inherits its month's weight) and re-weight the daily embeddings, so the model draws on the history of periods whose macro state resembles today's. Weekly changes and the latest tokens also enter the head as a summary.

Foundation: Oliveira, Wood, Zohren, Cucuringu & Fujita, "Macro-aware time series forecasting via hierarchical mixed-frequency attention models", arXiv:2606.00624 (30 May 2026): monthly macro queries/keys,
daily values, weights projected to the daily grid. The paper studies 55 futures (time-series momentum and carry), not ETF next-day ranking, and lists walk-forward re-estimation and cost-aware evaluation as future work.

DATA LIMIT: the shared dataset has only VIX, T10Y2Y and DXY (daily, market-based) for the full history; the credit spreads start around 2022 and are not used. There is NO weekly claims / CPI / employment data in it:
the "slow layer" is built from weekly and monthly aggregates of those daily series plus market-wide state derived from the ETFs themselves. Genuine low-frequency macro releases can be added (with publication lags) later.
"""

import os

HF_TOKEN = os.environ.get("HF_TOKEN")
DATA_REPO = "P2SAMAPA/fi-etf-macro-signal-master-data"
RESULTS_REPO = "P2SAMAPA/p2-etf-hier-macro-attn-results"

UNIVERSES = {
    "FI_COMMODITIES": ["TLT", "VCIT", "LQD", "HYG", "VNQ", "GLD", "SLV"],
    "EQUITY_SECTORS": ["SPY", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLI", "VUG", "VTV", "SPYG", "QUAL", "IWR", "VO", "VB", "VIG", "VEA", "VGT", "VDE", "XLC", "IBB", "XLY", "XLP", "XLU", "GDX", "XME", "IWF", "XSD", "SOXX", "SMH", "URA", "XBI", "IWM", "IWD", "IWO", "XLB", "XLRE"],
    "COMBINED": ["TLT", "VCIT", "LQD", "HYG", "VNQ", "GLD", "SLV", "SPY", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLI", "VUG", "VTV", "SPYG", "QUAL", "IWR", "VO", "VB", "VIG", "VEA", "VGT", "VDE", "XLC", "IBB", "XLY", "XLP", "XLU", "GDX", "XME", "IWF", "XSD", "SOXX", "SMH", "URA", "XBI", "IWM", "IWD", "IWO", "XLB", "XLRE"],
}
MIN_UNIVERSE = 6
TOP_N = 3
TRADING_COST_BPS = 15

# panel construction (shared with the earlier engines)
F_MAX = 16
N_FEAT = 13
VOL_WINDOW = 63
BETA_WINDOW = 60
MACRO_Z_WINDOW = 60
MACRO_COLS = ["VIX", "T10Y2Y", "DXY"]
MIN_ETFS_PER_DAY = 6
U_DIM = 11
CORR_WINDOW = 20
E_MAX = 44
Z_CLIP = 6.0
MIN_UNIVERSE_DAYS = 756

# the slow (macro) layer
N_MONTHS = 13                # monthly tokens: the current month-to-date + the 12 previous completed months
LOOKBACK = 252               # daily lookback (about 12 months), the grid the monthly weights are projected onto
STRIDE = 2                   # the long lookback is embedded every STRIDE-th day (halves the cost); the last RECENCY_DAYS days are used at full daily resolution
MACRO_Z_DAYS = 1260          # trailing window (about 5 years) for the macro level z-scores
WEEKLY_STEPS = (5, 10, 15, 20)   # weekly-ish changes of each macro series, entering the head as a summary

# the network
D_MODEL = 16                 # width of the daily embeddings and the macro tokens
D_EMB = 4                    # ETF embedding (ETF-specific loadings); small on purpose
HIDDEN = 32
DROPOUT = 0.1
WEIGHT_DECAY = 1e-3
BATCH_DAYS = 32
STEPS = 300                  # maximum steps per refit (early-stopped on held-out IC)
EVAL_EVERY = 50
VAL_LEN = 252                # days before each refit held out: the FIRST half selects the checkpoint, the SECOND half (never used for selection) decides whether the model speaks
LR = 3e-3
GRAD_CLIP = 1.0
Y_CLIP = 4.0
GATE_T = 1.65                # the IC of the selected checkpoint on the second half of the held-out window must have t >= GATE_T or the model abstains for that block (forecast = 0, no trade)
RECENCY_DAYS = 5             # the direct "recent days" path (full daily resolution)

# walk-forward evaluation
EVAL_YEARS = 5.0
REFIT_DAYS = 252
MIN_HISTORY_DAYS = 756
ROLL_WINDOW = 60
ROLL_RIDGE_ALPHA = 100.0
RIDGE_ALPHA = 100.0
LGBM_PARAMS = dict(n_estimators=150, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=200,
                   subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=2)

# verdict: Supported = IC t >= 1.65 AND beats the BEST competitor (paired t >= 1.65) AND the daily top-3 pays after costs;
# Suggestive = IC t >= 1 and beats the best competitor with t >= 1; otherwise Not supported. Blocks in which the gate abstains count as IC 0, no trade.
IC_T_SUPPORTED = 1.65
IC_T_SUGGESTIVE = 1.0
SERIES_STEP = 3

CODE_VERSION = "2026-12-09.2"      # a LITERAL in every module: a file from another release is named by trainer.py

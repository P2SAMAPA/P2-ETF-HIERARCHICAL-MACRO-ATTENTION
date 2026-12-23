"""
config.py  —  P2 HIERARCHICAL-MACRO-ATTENTION v2: regime retrieval on a release-dated macro layer, multi-horizon, evaluated 2013-2026.

PRE-REGISTERED (fixed before any real-data run; the results file stores a fingerprint of these settings so a re-run with different settings is visible):
  * evaluation 2013-01-02 -> last day, annual refits, three horizons (1, 5, 21 trading days); the 1-day horizon is the PRIMARY (the product is the next-day top 3), 5 and 21 are secondary and need IC t >= IC_T_SECONDARY
  * macro layer: VIX / T10Y2Y / DXY from the master data + the FRED series below, each value dated by the day it was FIRST PUBLISHED (ALFRED initial release; fixed conservative lags as a fallback)
  * model: regime RETRIEVAL (the historically most similar macro months, whose outcomes are already known) -> an ETF-specific feature -> a LightGBM LambdaRank ranker, averaged over seeds; the held-out gate decides whether it speaks;
    after the gate passes the model is refit on ALL data up to the refit date (including the held-out year)
  * controls: same model without retrieval ("macro"), without macro ("lgbm_rank"), regression loss instead of ranking ("hier_reg"), shuffled macro ("hier_shuffled"), plus the earlier competitors

Foundation: Oliveira, Wood, Zohren, Cucuringu & Fujita, "Macro-aware time series forecasting via hierarchical mixed-frequency attention models", arXiv:2606.00624 (2026): monthly macro keys/queries, daily values.
Here the attention is replaced by hard retrieval (a nearest-neighbour attention over months): in v1 the learned attention added nothing over the plain macro summary and the network was a less efficient learner than LightGBM.
"""

import os

HF_TOKEN = os.environ.get("HF_TOKEN")
FRED_API_KEY = os.environ.get("FRED_API_KEY")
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
Y_CLIP = 4.0

# the macro layer: FRED series dated by their FIRST-PUBLICATION day.  transform: level | log | yoy (12-month log change) | ma4log (log of the 4-week average)
#   fixed_lag: calendar days after the observation date when the value is assumed public if FRED gives no usable first-release date;  max_lag: a first-release date later than obs + max_lag is treated as an archive artefact (-> fixed_lag)
FRED_SERIES = {
    "ICSA": {"name": "initial_claims", "transform": "ma4log", "fixed_lag": 6, "max_lag": 21},
    "NFCI": {"name": "fin_conditions", "transform": "level", "fixed_lag": 6, "max_lag": 21},
    "UNRATE": {"name": "unemployment", "transform": "level", "fixed_lag": 38, "max_lag": 75},
    "PAYEMS": {"name": "payrolls_yoy", "transform": "yoy", "fixed_lag": 38, "max_lag": 75},
    "CPIAUCSL": {"name": "cpi_yoy", "transform": "yoy", "fixed_lag": 45, "max_lag": 80},
    "BAA10Y": {"name": "baa_spread", "transform": "level", "fixed_lag": 1, "max_lag": 10},
    "T10YIE": {"name": "breakeven_10y", "transform": "level", "fixed_lag": 1, "max_lag": 10},
    "DFII10": {"name": "real_yield_10y", "transform": "level", "fixed_lag": 1, "max_lag": 10},
    "DGS2": {"name": "yield_2y", "transform": "level", "fixed_lag": 1, "max_lag": 10},
    "DCOILWTICO": {"name": "wti_oil", "transform": "log", "fixed_lag": 2, "max_lag": 12},
}
FRED_START = "2003-01-01"
MACRO_Z_DAYS = 1260          # trailing window (about 5 years) for level z-scores
CHG_DAYS = (21, 63)          # changes of every macro series over about 1 and 3 months

# regime retrieval
K_RETRIEVE = 24              # the nearest months retrieved
MIN_RETRIEVE_MONTHS = 24     # fewer completed months than this: the retrieval feature is 0

# horizons
HORIZONS = (1, 5, 21)
PRIMARY_H = 1
SECONDARY_HORIZONS = (5, 21)

# the ranker
LGBM_PARAMS = dict(n_estimators=100, learning_rate=0.08, num_leaves=15, max_depth=4, min_child_samples=200, subsample=0.6, subsample_freq=1,
                   colsample_bytree=0.7, reg_lambda=10.0, max_bin=63, verbose=-1, n_jobs=2)
TREES_GRID = (30, 60, 100)   # the number of trees is chosen on the first half of the held-out year
N_SEEDS = 2                  # predictions are averaged over seeds
HOLDOUT_DAYS = 252           # held-out year before each refit: first half selects the number of trees, second half (never used for selection) decides whether the model speaks
GATE_T = 1.65
LABEL_QUANTILES = 5          # LambdaRank relevance = the quintile of the relative return within the day

# walk-forward evaluation
EVAL_START = "2013-01-02"
REFIT_DAYS = 252
MIN_HISTORY_DAYS = 756
ROLL_WINDOW = 60
ROLL_RIDGE_ALPHA = 100.0
RIDGE_ALPHA = 100.0
LGBM_REG_PARAMS = dict(n_estimators=150, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=200, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=2)

# verdict: primary horizon: Supported = IC t >= 1.65 AND beats the BEST competitor (paired t >= 1.65) AND the top-3 pays after costs; Suggestive = IC t >= 1 and beats it with t >= 1.
# secondary horizons (5 and 21 days) are six extra tests: IC t >= IC_T_SECONDARY_SUPPORTED / _SUGGESTIVE and the same paired-t level.
IC_T_SUPPORTED = 1.65
IC_T_SUGGESTIVE = 1.0
IC_T_SECONDARY_SUPPORTED = 2.5
IC_T_SECONDARY_SUGGESTIVE = 2.0
SERIES_STEP = 3

CODE_VERSION = "2026-12-19.1"      # a LITERAL in every module: a file from another release is named by trainer.py

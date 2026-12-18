"""
macro.py  —  the slow (macro) layer: monthly tokens, a weekly/latest summary, and the map from days to months.

For every day t (using ONLY information through the close of t):
  tokens[t]   (N_MONTHS, Fm)  the macro/market state of the current month-to-date (last token) and of the previous N_MONTHS-1 COMPLETED months
  mask[t]     (N_MONTHS,)     1 where the token exists (history long enough)
  summary[t]  (Fs,)           [current token, previous-month token, weekly-ish changes of each macro series]
Token features, per macro series s (VIX and DXY in logs, T10Y2Y as a level):  trailing 5-year z-score of the level, change since the previous month-end, and the standard deviation of daily changes within the month;
plus two market-wide features derived from the ETFs themselves (sum of the equal-weight vol-scaled return over the month, mean cross-sectional dispersion). All features are standardized with EXPANDING statistics (causal).
A completed month's token is its month-to-date token as it stood on the month's last day, so a token never contains anything after its own month end.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional

import config

LOG_COLS = ("VIX", "DXY")


def month_ids(dates: pd.DatetimeIndex) -> np.ndarray:
    return (np.asarray(dates.year) * 12 + np.asarray(dates.month) - 1).astype(np.int64)


def _expanding_z(F: np.ndarray, min_rows: int = 60) -> np.ndarray:
    out = np.zeros_like(F)
    n = F.shape[0]
    csum = np.cumsum(F, axis=0); csq = np.cumsum(F ** 2, axis=0)
    for t in range(min_rows, n):
        k = t + 1
        mu = csum[t] / k; var = np.maximum(csq[t] / k - mu ** 2, 1e-12)
        out[t] = (F[t] - mu) / np.sqrt(var)
    return np.clip(out, -5, 5)


def build_macro(panel: Dict, macro_df: Optional[pd.DataFrame], cols=None) -> Optional[Dict]:
    """tokens / mask / summary for every day of the panel, or None if no macro series is available."""
    cols = list(config.MACRO_COLS if cols is None else cols)
    if macro_df is None:
        return None
    cols = [c for c in cols if c in macro_df.columns]
    if not cols:
        return None
    dates = panel["dates"]; n = len(dates); S = len(cols)
    M = macro_df[cols].reindex(dates).ffill().astype(float)
    if M.isna().all(axis=None):
        return None
    M = M.bfill().fillna(0.0)
    X = np.column_stack([np.log(np.maximum(M[c].values, 1e-6)) if c in LOG_COLS else M[c].values for c in cols])           # (n, S)
    D = np.vstack([np.zeros((1, S)), np.diff(X, axis=0)])                                                                    # daily changes
    # trailing 5-year z-score of each level (causal)
    LZ = np.zeros_like(X)
    for t in range(n):
        lo = max(0, t - config.MACRO_Z_DAYS + 1)
        if t - lo + 1 >= 250:
            w = X[lo:t + 1]; LZ[t] = (X[t] - w.mean(axis=0)) / np.maximum(w.std(axis=0), 1e-9)
    # market-wide daily state derived from the ETFs themselves
    Z = panel["Z"]; ok = panel["zmask"] & panel["valid"]
    cnt = np.maximum(ok.sum(axis=1), 1)
    ew = (Z * ok).sum(axis=1) / cnt
    disp = np.sqrt(np.maximum(((Z - ew[:, None]) ** 2 * ok).sum(axis=1) / cnt, 0.0))
    mid = month_ids(dates)
    Fm = 3 * S + 2
    F = np.zeros((n, Fm))
    start = 0; prev_end_X = None
    cnt_m = 0; sd_sum = np.zeros(S); sd_sq = np.zeros(S); ew_sum = 0.0; disp_sum = 0.0
    month_last = {}                                                                                                              # month id -> row index of its last day
    for t in range(n):
        if t > 0 and mid[t] != mid[t - 1]:
            prev_end_X = X[t - 1].copy(); month_last[mid[t - 1]] = t - 1
            cnt_m = 0; sd_sum[:] = 0; sd_sq[:] = 0; ew_sum = 0.0; disp_sum = 0.0
        cnt_m += 1; sd_sum += D[t]; sd_sq += D[t] ** 2; ew_sum += ew[t]; disp_sum += disp[t]
        chg = (X[t] - prev_end_X) if prev_end_X is not None else np.zeros(S)
        var = np.sqrt(np.maximum(sd_sq / cnt_m - (sd_sum / cnt_m) ** 2, 0.0)) if cnt_m >= 3 else np.zeros(S)
        F[t] = np.concatenate([LZ[t], chg, var, [ew_sum, disp_sum / cnt_m]])
    month_last[mid[-1]] = n - 1
    Fz = _expanding_z(F)                                                                                                         # causal standardization (expanding statistics)
    K = config.N_MONTHS
    tokens = np.zeros((n, K, Fm), dtype=np.float32); mask = np.zeros((n, K), dtype=np.float32)
    first_ok = 60
    fin = {m: Fz[i] for m, i in month_last.items()}
    for t in range(n):
        if t < first_ok:
            continue
        tokens[t, K - 1] = Fz[t]; mask[t, K - 1] = 1.0
        for j in range(K - 1):
            mm = mid[t] - (K - 1) + j
            if mm in fin and month_last[mm] < t and month_last[mm] >= first_ok:        # a COMPLETED month (its last day is before t)
                tokens[t, j] = fin[mm]; mask[t, j] = 1.0
    # weekly-ish changes of each series, standardized with expanding statistics, and the summary vector
    W = np.zeros((n, S * len(config.WEEKLY_STEPS)))
    for a, w in enumerate(config.WEEKLY_STEPS):
        ch = np.zeros((n, S)); ch[w:] = X[w:] - X[:-w]
        W[:, a * S:(a + 1) * S] = _expanding_z(ch)
    prev = np.zeros((n, Fm))
    for t in range(n):
        mm = mid[t] - 1
        if mm in fin and month_last[mm] < t:
            prev[t] = fin[mm]
    summary = np.concatenate([Fz, prev, W], axis=1).astype(np.float32)
    summary[:first_ok] = 0.0
    return {"tokens": tokens, "mask": mask, "summary": summary, "month_id": mid, "first_ok": first_ok, "n_features": Fm, "n_summary": summary.shape[1], "cols": cols}


def lookback_idx(t: int, L: int, stride: int) -> np.ndarray:
    """day indices of the long lookback ending at t, every `stride`-th day, always including t itself (oldest first)."""
    return t - np.arange(0, L, stride)[::-1]


def membership(mid: np.ndarray, t: int, L: int, K: int, stride: int = 1) -> np.ndarray:
    """(L/stride, K) matrix: row l = one-hot of the token that the l-th sampled day of the lookback window ending at t belongs to (token K-1 = the current month, K-2 = the previous one, ...),
    normalized per token so each token's days carry weight 1/(sampled days of that month in the window): month-level attention weights are projected onto the daily grid."""
    idx = lookback_idx(t, L, stride)
    valid = idx >= 0
    rel = np.where(valid, mid[t] - mid[np.maximum(idx, 0)], 0)
    tok = np.clip(K - 1 - rel, 0, K - 1)
    M = np.zeros((len(idx), K), dtype=np.float32)
    M[np.arange(len(idx))[valid], tok[valid]] = 1.0
    cnt = np.maximum(M.sum(axis=0, keepdims=True), 1.0)
    return M / cnt


CODE_VERSION = "2026-12-09.2"      # a LITERAL in every module: a file from another release is named by trainer.py

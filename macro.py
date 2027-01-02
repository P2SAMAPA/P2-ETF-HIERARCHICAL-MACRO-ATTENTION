"""
macro.py  —  the slow (macro) layer: one feature vector per day describing the macro / market state AS KNOWN ON THAT DAY.

Inputs: the master-data macro series (VIX, DXY in logs, T10Y2Y as a level) and the FRED table of as-known values (fred.known_table: each value carried forward from its first-publication day).
Per series: the trailing 5-year z-score of the level, and the 21- and 63-day changes standardized with expanding statistics; plus two market-wide features derived from the ETFs (month-to-date sum of the equal-weight
vol-scaled return, month-to-date mean cross-sectional dispersion). All statistics are trailing or expanding, so row t uses only information through day t (tested by rewriting the future).
The state of a COMPLETED month is its feature row on the month's last trading day; retrieval.py uses those.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional

import config

LOG_COLS = ("VIX", "DXY")


def month_ids(dates: pd.DatetimeIndex) -> np.ndarray:
    return (np.asarray(dates.year) * 12 + np.asarray(dates.month) - 1).astype(np.int64)


def expanding_z(F: np.ndarray, min_rows: int = 60) -> np.ndarray:
    n = F.shape[0]
    out = np.zeros_like(F, dtype=float)
    Fz = np.nan_to_num(F)
    ok = np.isfinite(F).astype(float)
    cs, cq, cn = np.cumsum(Fz, axis=0), np.cumsum(Fz ** 2, axis=0), np.cumsum(ok, axis=0)
    for t in range(n):
        k = cn[t]
        good = k >= min_rows
        mu = cs[t] / np.maximum(k, 1); var = np.maximum(cq[t] / np.maximum(k, 1) - mu ** 2, 1e-12)
        out[t] = np.where(good & np.isfinite(F[t]), (F[t] - mu) / np.sqrt(var), 0.0)
    return np.clip(out, -5, 5)


def build_macro(panel: Dict, macro_df: Optional[pd.DataFrame], fred_table: Optional[pd.DataFrame] = None) -> Optional[Dict]:
    dates = panel["dates"]; n = len(dates)
    cols, series = [], []
    if macro_df is not None:
        for c in config.MACRO_COLS:
            if c in macro_df.columns:
                v = macro_df[c].reindex(dates).ffill().bfill().astype(float).values
                series.append(np.log(np.maximum(v, 1e-6)) if c in LOG_COLS else v); cols.append(c)
    if fred_table is not None and len(fred_table.columns):
        ft = fred_table.reindex(dates)
        for c in ft.columns:
            series.append(ft[c].astype(float).values); cols.append(c)
    if not cols:
        return None
    X = pd.DataFrame(np.column_stack(series), index=dates, columns=cols)
    LZ = (X - X.rolling(config.MACRO_Z_DAYS, min_periods=250).mean()) / X.rolling(config.MACRO_Z_DAYS, min_periods=250).std()
    feats, names = [LZ], ["lz_" + c for c in cols]
    for k in config.CHG_DAYS:
        C = X.diff(k)
        feats.append(C / C.expanding(min_periods=60).std()); names += ["c%d_%s" % (k, c) for c in cols]
    A = np.column_stack([f.values for f in feats])
    # market-wide features derived from the ETFs themselves (month-to-date)
    Z = panel["Z"]; ok = panel["zmask"] & panel["valid"]
    cnt = np.maximum(ok.sum(axis=1), 1)
    ew = (Z * ok).sum(axis=1) / cnt
    disp = np.sqrt(np.maximum(((Z - ew[:, None]) ** 2 * ok).sum(axis=1) / cnt, 0.0))
    mid = month_ids(dates)
    ewm = np.zeros(n); dm = np.zeros(n); cum_e, cum_d, c_m = 0.0, 0.0, 0
    month_last = {}
    for t in range(n):
        if t > 0 and mid[t] != mid[t - 1]:
            month_last[int(mid[t - 1])] = t - 1; cum_e, cum_d, c_m = 0.0, 0.0, 0
        cum_e += ew[t]; cum_d += disp[t]; c_m += 1
        ewm[t], dm[t] = cum_e, cum_d / c_m
    month_last[int(mid[-1])] = n - 1                                                   # the last month is not complete: retrieval excludes the current month
    F = np.column_stack([A, ewm, dm]); names += ["mkt_ew_mtd", "mkt_disp_mtd"]
    Fz = expanding_z(np.where(np.isfinite(F), F, np.nan)).astype(np.float32)
    first_ok = 300
    Fz[:first_ok] = 0.0
    return {"Fz": Fz, "month_id": mid, "month_last": month_last, "names": names, "n_features": Fz.shape[1], "first_ok": first_ok, "cols": cols}


CODE_VERSION = "2026-12-19.1"      # a LITERAL in every module: a file from another release is named by trainer.py

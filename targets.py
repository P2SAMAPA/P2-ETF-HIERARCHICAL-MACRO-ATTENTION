"""
targets.py  —  forward targets for the three horizons.

For horizon h: fwd[t, i] = the sum of the next h daily returns of ETF i (days t+1 .. t+h); y_h[t, i] = fwd / (trailing 63-day volatility at t * sqrt(h)), clipped and demeaned across the ETFs valid that day.
For h = 1 the engine-wide target panel["y"] is used so every engine is judged on the same number. NaN where the outcome is not yet known.
"""
import numpy as np
import pandas as pd

import config


def forward_targets(panel, h: int):
    rn = panel["ret_next"]; valid = panel["valid"]
    if h == 1:
        fwd = np.where(valid, rn, np.nan)
        y = np.where(valid & np.isfinite(panel["y"]), panel["y"], np.nan)
        return y, fwd
    df = pd.DataFrame(np.where(valid, rn, np.nan))
    fwd = df.rolling(h, min_periods=h).sum().shift(-(h - 1)).values                       # days t+1 .. t+h
    R = np.vstack([np.full((1, rn.shape[1]), np.nan), rn[:-1]])                           # R[t] = the return OF day t
    sig = pd.DataFrame(R).rolling(config.VOL_WINDOW, min_periods=40).std().values
    y = fwd / (sig * np.sqrt(h))
    y = np.clip(y, -config.Y_CLIP * np.sqrt(h), config.Y_CLIP * np.sqrt(h))
    m = np.nanmean(np.where(np.isfinite(y), y, np.nan), axis=1, keepdims=True)
    y = np.where(np.isfinite(y), y - m, np.nan)
    y[~valid] = np.nan
    return y, fwd


CODE_VERSION = "2026-12-19.1"      # a LITERAL in every module: a file from another release is named by trainer.py

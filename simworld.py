"""
simworld.py  —  synthetic markets with a KNOWN predictable component, run through the real features.build_panel.

A hidden macro regime in {0, 1, 2} switches on a MONTHLY clock (stays with probability STAY) and RECURS over the years. Macro series (VIX, T10Y2Y, DXY) shift with the regime, so it is partly readable.
  null           nothing is predictable
  fast           a constant one-day cross-sectional reversal (macro irrelevant)
  regime_memory  every regime has its own ETF-specific mean return: pred_i = c * mu[regime, i]  (a slow effect that recurs: the case regime RETRIEVAL is built for; strongest at the 21-day horizon)
  regime_fast    the same, but regimes last only ~2 months (recent returns cannot identify the regime quickly; the macro state can)
  macro_leak     a month-level activity shock g_m drives the returns DURING month m; the official figure for month m is published on day 12 of month m+1. Offered as a proper (release-dated) and a
                 LEAKY (observation-dated) FRED-like table: a pipeline that dates values by the period instead of the release would "predict" strongly.
The amplitude is set so that the predictable part is about `share` of an ETF's daily variance.
"""

import numpy as np
import pandas as pd
from typing import Dict

import config
import features as FE
import fred as F

STAY = 0.85
STAY_FAST = 0.5          # regime_fast: regimes last about two months


def make_world(kind: str, n: int = 2600, E: int = 20, share: float = 0.03, seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2008-01-02", periods=n)
    mid = (dates.year * 12 + dates.month - 1).values
    months = np.unique(mid)
    reg_m, s = {}, int(rng.integers(0, 3))
    for m in months:
        if rng.random() > (STAY_FAST if kind == "regime_fast" else STAY):
            s = int(rng.choice([k for k in range(3) if k != s]))
        reg_m[m] = s
    reg = np.array([reg_m[m] for m in mid])
    g_m = {m: rng.normal() for m in months}
    g_t = np.array([g_m[m] for m in mid])
    tick = config.UNIVERSES["EQUITY_SECTORS"][:E]
    beta = rng.uniform(0.6, 1.4, E)
    mu = rng.normal(size=(3, E)); mu -= mu.mean(axis=1, keepdims=True)
    lam = rng.normal(size=E); lam -= lam.mean()
    f = rng.normal(size=n); u = rng.normal(size=(n, E))
    z = 0.6 * beta[None, :] * f[:, None] + u
    if kind == "fast":
        xs = z - z.mean(axis=1, keepdims=True); base = -xs
    elif kind in ("regime_memory", "regime_fast"):
        base = mu[reg]
    elif kind == "macro_leak":
        base = g_t[:, None] * lam[None, :]
    else:
        base = np.zeros((n, E))
    pred = np.zeros((n, E))
    if kind != "null":
        pred = np.sqrt(share / max(1e-9, np.var(base))) * base
    r = np.zeros((n, E)); r[0] = z[0]; r[1:] = z[1:] + pred[:-1]
    def ar(x, a_):
        out = np.zeros(len(x))
        for t in range(1, len(x)):
            out[t] = a_ * out[t - 1] + x[t]
        return out
    shift = np.array([[0.0, 0.0, 0.0], [0.16, -0.22, 0.02], [-0.12, 0.25, -0.02]])[reg]                  # regime-dependent macro levels (readable, but noisy)
    vix = np.exp(np.log(18) + shift[:, 0] + 0.14 * ar(rng.normal(0, 0.22, n), 0.96))
    t10 = 0.5 + shift[:, 1] + 0.28 * ar(rng.normal(0, 0.14, n), 0.97)
    dxy = 100 * np.exp(shift[:, 2] + 0.025 * ar(rng.normal(0, 0.14, n), 0.97))
    macro = pd.DataFrame({"VIX": vix, "T10Y2Y": t10, "DXY": dxy}, index=dates)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(0.01 * r, axis=0)), index=dates, columns=tick)
    out = {"prices": prices, "macro": macro, "tickers": tick, "regime": reg, "kind": kind, "pred": pred, "fred_table": None, "fred_leaky": None}
    if kind == "macro_leak":
        mon = pd.DatetimeIndex([pd.Timestamp(year=m // 12, month=m % 12 + 1, day=1) for m in months])
        val = np.array([g_m[m] for m in months]) + rng.normal(0, 0.3, len(months))                 # the published figure: the shock plus measurement noise
        rel = mon + pd.offsets.MonthBegin(1) + pd.Timedelta(days=11)                                  # published on day 12 of the NEXT month
        df = pd.DataFrame({"date": mon, "value": val, "release": rel})
        spec = {"transform": "level", "fixed_lag": 40, "max_lag": 75}
        s_ok, _ = F.to_known_series(df, spec)
        s_lk, _ = F.to_known_series(df.assign(release=df["date"]), {**spec, "fixed_lag": 0, "max_lag": 0})        # LEAKY: the figure dated by the period it describes
        out["fred_table"] = F.known_table({"activity": s_ok}, dates)
        out["fred_leaky"] = F.known_table({"activity": s_lk}, dates)
    return out


def make_panel(kind: str, n: int = 2600, E: int = 20, share: float = 0.03, seed: int = 0) -> Dict:
    w = make_world(kind, n, E, share, seed)
    p = FE.build_panel(w["prices"], w["macro"], w["tickers"], "SIM_" + kind)
    p["macro_df"] = w["macro"]; p["fred_table"] = w["fred_table"]; p["fred_leaky"] = w["fred_leaky"]; p["regime"] = w["regime"]; p["kind"] = kind
    return p


CODE_VERSION = "2026-12-19.1"      # a LITERAL in every module: a file from another release is named by trainer.py

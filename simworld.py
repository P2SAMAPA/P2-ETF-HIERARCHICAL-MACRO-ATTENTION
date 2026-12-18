"""
simworld.py  —  synthetic mixed-frequency ETF markets with a KNOWN slow macro regime and a KNOWN predictable component.

A hidden regime s in {+1, -1} switches on a MONTHLY clock (it stays for a month with probability STAY, so it lasts ~7 months on average). It is visible only through noisy daily macro series (VIX, T10Y2Y, DXY) whose
LEVELS shift with the regime. ETF daily returns (unit variance, market factor + idiosyncratic noise) carry a predictable next-day component that depends on the world:
  null               nothing is predictable
  fast               a constant one-day cross-sectional reversal (macro is irrelevant)
  macro_level        ETF-specific exposure to the regime:  pred_i = c * lambda_i * s
  macro_event        irregular announcements (~8% of days): a spike in the macro series on that day, the ETFs react the NEXT day:  pred_i = c * lambda_i * e
  macro_shock        a fresh macro shock g each MONTH (visible in the macro levels from day 1, only slowly in returns):  pred_i = c * lambda_i * g
  macro_interaction  momentum in regime +1 and REVERSAL in regime -1:  pred_i = c * s * z_i   (daily behaviour driven by the macro environment rather than ordinary momentum)
The amplitude c is set so that the predictable part is about `share` of an ETF's variance. Prices and the macro table are built from these series and passed through the REAL features.build_panel.
"""

import numpy as np
import pandas as pd
from typing import Dict

import config
import features as FE

STAY = 0.85


def make_world(kind: str, n: int = 1400, E: int = 20, share: float = 0.02, seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-02", periods=n)
    mid = (dates.year * 12 + dates.month - 1).values
    months = np.unique(mid)
    s_m = {}; s = 1.0
    for m in months:
        if rng.random() > STAY:
            s = -s
        s_m[m] = s
    s_t = np.array([s_m[m] for m in mid])
    g_m = {m: rng.normal() for m in months}                                   # a fresh macro SHOCK each month (not persistent): visible in the macro series from the first day, only slowly in returns
    g_t = np.array([g_m[m] for m in mid])
    ev = rng.random(n) < 0.08                                                     # irregular macro ANNOUNCEMENTS on ~8% of days, each with a surprise g_e
    e_t = np.where(ev, rng.normal(size=n), 0.0)
    tick = config.UNIVERSES["EQUITY_SECTORS"][:E]
    beta = rng.uniform(0.6, 1.4, E); lam = rng.normal(size=E); lam -= lam.mean()
    f = rng.normal(size=n)
    u = rng.normal(size=(n, E))
    z = beta[None, :] * f[:, None] * 0.6 + u
    pred = np.zeros((n, E))                                                   # the predictable part of the NEXT day's return, known at day t
    if kind == "macro_level":
        base = s_t[:, None] * lam[None, :]
    elif kind == "macro_event":
        base = e_t[:, None] * lam[None, :]                                        # the NEXT day's return reacts to today's announcement
    elif kind == "macro_shock":
        base = g_t[:, None] * lam[None, :]
    elif kind in ("fast", "macro_interaction"):
        xs = z - z.mean(axis=1, keepdims=True)
        base = (-xs) if kind == "fast" else (s_t[:, None] * xs)
    else:
        base = np.zeros((n, E))
    if kind != "null":
        c = np.sqrt(share / max(1e-9, np.var(base)))
        pred = c * base
    r = np.zeros((n, E)); r[0] = z[0]
    r[1:] = z[1:] + pred[:-1]                                                 # day t+1's return includes the component known at t
    # macro observables: LEVELS shift with the regime (month-by-month), plus daily noise
    def ar(x, a_):
        out = np.zeros(len(x))
        for t in range(1, len(x)):
            out[t] = a_ * out[t - 1] + x[t]
        return out
    drv = g_t if kind == "macro_shock" else s_t                                 # what the macro LEVELS reveal: the monthly shock in macro_shock, else the regime
    vix = np.exp(np.log(18) + 0.14 * drv + 0.14 * ar(rng.normal(0, 0.22, n), 0.96))              # a regime shift that is comparable to the noise: the regime is only PARTLY readable
    t10 = 0.5 - 0.25 * drv + 0.28 * ar(rng.normal(0, 0.14, n), 0.97)
    dxy = 100 * np.exp(0.02 * drv + 0.025 * ar(rng.normal(0, 0.14, n), 0.97))
    if kind == "macro_event":                                                     # the announcement shows up in the macro series on ITS DAY only (a spike), invisible in returns until the reaction
        vix = vix * np.exp(0.55 * e_t); t10 = t10 - 0.45 * e_t; dxy = dxy * np.exp(0.02 * e_t)
    macro = pd.DataFrame({"VIX": vix, "T10Y2Y": t10, "DXY": dxy}, index=dates)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(0.01 * r, axis=0)), index=dates, columns=tick)
    return {"prices": prices, "macro": macro, "tickers": tick, "regime": s_t, "kind": kind, "pred": pred, "lam": lam}


def make_panel(kind: str, n: int = 1400, E: int = 20, share: float = 0.02, seed: int = 0) -> Dict:
    w = make_world(kind, n, E, share, seed)
    p = FE.build_panel(w["prices"], w["macro"], w["tickers"], "SIM_" + kind)
    p["macro_df"] = w["macro"]; p["regime"] = w["regime"]; p["kind"] = kind
    return p


CODE_VERSION = "2026-12-09.2"      # a LITERAL in every module: a file from another release is named by trainer.py

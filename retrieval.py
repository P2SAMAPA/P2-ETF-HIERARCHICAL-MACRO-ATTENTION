"""
retrieval.py  —  regime retrieval: a hard (nearest-neighbour) attention over the historical months.

For day t the state is the macro feature row Fz[t]. Every COMPLETED month j before the current month, whose h-day outcomes are all already known (last day of j + h <= t), is a candidate; its state is the
feature row on its last trading day. The K nearest candidates (mean absolute distance) get weights exp(-d / median d of the K) and the retrieval feature of ETF i is the weighted average of that ETF's mean
relative outcome in those months:  R[t, i] = sum_j w_j * mean_{s in month j} y_h[s, i].  Because only months whose outcomes are already realized are used, R[t] contains nothing from the future (tested).
conc[t] = the effective number of retrieved months (1 / sum w^2). shuffled=True replaces day t's state by that of a random EARLIER day (the paper's shuffled-macro control).
"""

import numpy as np
from typing import Dict, Optional

import config


def shuffle_map(n: int, first: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([int(rng.integers(first, t + 1)) if t > first else t for t in range(n)])


def retrieve(mp: Dict, y: np.ndarray, h: int, state_src: Optional[np.ndarray] = None, chunk: int = 256):
    """-> R (n, E), conc (n,). y: (n, E) relative outcomes over the next h days (NaN where unknown)."""
    Fz = mp["Fz"] if state_src is None else state_src
    n, Fm = mp["Fz"].shape; E = y.shape[1]
    mid = mp["month_id"]
    ids = np.array(sorted(mp["month_last"])); last = np.array([mp["month_last"][i] for i in ids])
    states = mp["Fz"][last]                                                              # (J, Fm): the state of each month on its last day
    mmean = np.full((len(ids), E), np.nan)
    for j, i in enumerate(ids):
        sel = np.where(mid == i)[0]
        with np.errstate(all="ignore"):
            mmean[j] = np.nanmean(y[sel], axis=0) if np.isfinite(y[sel]).any() else np.nan
    R = np.zeros((n, E)); conc = np.zeros(n)
    K = config.K_RETRIEVE
    for c0 in range(mp["first_ok"], n, chunk):
        t = np.arange(c0, min(c0 + chunk, n))
        D = np.abs(Fz[t][:, None, :] - states[None, :, :]).mean(axis=2)                  # (c, J)
        cand = (ids[None, :] < mid[t][:, None]) & (last[None, :] + h <= t[:, None])      # completed months whose outcomes are all known by t
        D = np.where(cand, D, np.inf)
        for r, tt in enumerate(t):
            ok = np.isfinite(D[r])
            if ok.sum() < config.MIN_RETRIEVE_MONTHS:
                continue
            j = np.argsort(D[r])[:min(K, ok.sum())]
            d = D[r][j]; w = np.exp(-d / (np.median(d) + 1e-9)); w = w / w.sum()
            M = mmean[j]; fin = np.isfinite(M)
            num = (np.where(fin, M, 0.0) * w[:, None]).sum(axis=0); den = (fin * w[:, None]).sum(axis=0)
            R[tt] = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
            conc[tt] = 1.0 / (w ** 2).sum()
    return R, conc


def explain(mp: Dict, y: np.ndarray, h: int, t: int, top: int = 8):
    """The months retrieved for day t, with weights and the ETFs that did best / worst in them (for the dashboard)."""
    Fz = mp["Fz"]; mid = mp["month_id"]
    ids = np.array(sorted(mp["month_last"])); last = np.array([mp["month_last"][i] for i in ids])
    states = Fz[last]
    D = np.abs(Fz[t][None, :] - states).mean(axis=1)
    cand = (ids < mid[t]) & (last + h <= t)
    D = np.where(cand, D, np.inf)
    if np.isfinite(D).sum() < config.MIN_RETRIEVE_MONTHS:
        return []
    j = np.argsort(D)[:min(config.K_RETRIEVE, int(np.isfinite(D).sum()))]
    d = D[j]; w = np.exp(-d / (np.median(d) + 1e-9)); w = w / w.sum()
    out = []
    for jj, ww in sorted(zip(j, w), key=lambda a: -a[1])[:top]:
        sel = np.where(mid == ids[jj])[0]
        mm = np.nanmean(y[sel], axis=0)
        out.append({"month": "%04d-%02d" % (ids[jj] // 12, ids[jj] % 12 + 1), "weight": float(ww), "distance": float(D[jj]), "mean_outcome": mm})
    return out


CODE_VERSION = "2026-12-19.1"      # a LITERAL in every module: a file from another release is named by trainer.py

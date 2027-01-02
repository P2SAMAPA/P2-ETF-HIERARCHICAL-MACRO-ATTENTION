"""
evaluate.py  —  walk-forward evaluation of the regime-retrieval ranker against its ablations and the classical competitors, at three horizons.

Models (all use only information through the close of the forecast day; labels enter a training set only once their h-day outcome is realized: rows s <= b0 - h):
  hier            LightGBM LambdaRank on [13 daily features, macro state, REGIME-RETRIEVAL features, ETF id]   (the engine)
  macro_rank      the same without the retrieval features                      lgbm_rank   without macro and retrieval too (daily features + ETF id only)
  hier_reg        the engine with a regression loss instead of ranking (loss control)
  hier_shuffled   the engine with each day's macro state and retrieval replaced by those of a random EARLIER day (the paper's shuffled-macro control)
  lgbm_reg / roll_ridge / fixed_ridge / ridge_macro / momentum   the earlier competitors (regression LightGBM, rolling and fixed ridge, per-ETF ridge on daily features + macro state, momentum)
The ranker variants are GATED: before every refit the last HOLDOUT_DAYS labelled days are held out; the first half chooses the number of trees, the second half (never used for selection) must show a held-out IC with t >= GATE_T or the
model abstains for the block (IC counted as 0, no trade). If the gate passes, the model is REFIT ON ALL DATA up to the refit date (including the held-out year) with the chosen number of trees and the predictions are averaged over seeds.
Horizons > 1 are evaluated on NON-OVERLAPPING days (every h-th day), holding the top 3 for h days; costs are charged per rebalance.
"""

import numpy as np
from scipy.stats import rankdata
from typing import Dict, List

import config
import macro as MC
import retrieval as RT
import targets as TG

NF = config.N_FEAT
RANKERS = ("hier", "hier_reg", "hier_shuffled", "macro_rank", "lgbm_rank")
CONTROLS = ("hier_shuffled", "hier_reg")
COMPETITORS = ("macro_rank", "lgbm_rank", "lgbm_reg", "roll_ridge", "fixed_ridge", "ridge_macro", "momentum")
SPEC = {"hier": dict(macro=True, retr=True, obj="rank"), "hier_reg": dict(macro=True, retr=True, obj="reg"), "hier_shuffled": dict(macro=True, retr=True, obj="rank", shuf=True),
        "macro_rank": dict(macro=True, retr=False, obj="rank"), "lgbm_rank": dict(macro=False, retr=False, obj="rank"), "lgbm_reg": dict(macro=False, retr=False, obj="reg", gated=False)}


def variants_for(h):
    return ("hier", "hier_reg", "hier_shuffled", "macro_rank", "lgbm_rank", "lgbm_reg") if h == config.PRIMARY_H else ("hier", "macro_rank", "lgbm_rank", "lgbm_reg")


def tstat(x) -> float:
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return 0.0
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / np.sqrt(len(x)))) if sd > 0 else 0.0


def daily_ic(score, y, min_etfs=None):
    min_etfs = config.MIN_ETFS_PER_DAY if min_etfs is None else min_etfs
    out = np.full(score.shape[0], np.nan)
    ok = np.isfinite(score) & np.isfinite(y)
    for t in np.where(ok.sum(axis=1) >= min_etfs)[0]:
        m = ok[t]
        if np.ptp(score[t, m]) == 0:
            continue
        a, b = rankdata(score[t, m]), rankdata(y[t, m])
        a, b = a - a.mean(), b - b.mean()
        den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
        out[t] = (a * b).sum() / den if den > 0 else np.nan
    return out


def topn_series(score, fwd, top_n=None, cost_bps=None):
    """Rows are consecutive REBALANCES. Gross = mean forward return of the top-n minus the universe mean over the holding period; net charges the replaced fraction at cost_bps."""
    top_n = config.TOP_N if top_n is None else top_n
    cost_bps = config.TRADING_COST_BPS if cost_bps is None else cost_bps
    n = score.shape[0]
    gross, net = np.full(n, np.nan), np.full(n, np.nan)
    prev = None
    for t in range(n):
        m = np.isfinite(score[t]) & np.isfinite(fwd[t])
        if m.sum() < config.MIN_ETFS_PER_DAY or np.ptp(score[t, m]) == 0:
            prev = None
            continue
        idx = np.where(m)[0]
        order = idx[np.argsort(-score[t, idx])][:top_n]
        g = fwd[t, order].mean() - fwd[t, idx].mean()
        repl = (top_n - len(set(order.tolist()) & prev)) / top_n if prev is not None else 0.0
        gross[t], net[t] = g, g - repl * cost_bps / 1e4
        prev = set(order.tolist())
    return gross, net


def _ic_rows(score, y, t_of_row, h=1):
    """mean daily IC and its t. For h > 1 the outcomes of consecutive days OVERLAP (h-1 of h days shared), so the daily ICs are strongly autocorrelated: the t-statistic is computed with
    n/h effective observations (returns ic, t_adjusted, t_raw)."""
    out = []
    for t in np.unique(t_of_row):
        m = t_of_row == t
        if m.sum() >= config.MIN_ETFS_PER_DAY and np.ptp(score[m]) > 0:
            a, b = rankdata(score[m]), rankdata(y[m]); a = a - a.mean(); b = b - b.mean()
            out.append((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    out = np.array(out)
    if len(out) < 5 or out.std(ddof=1) == 0:
        return 0.0, 0.0, 0.0
    t_raw = float(out.mean() / (out.std(ddof=1) / np.sqrt(len(out))))
    n_eff = max(len(out) / float(h), 1.0)
    return float(out.mean()), float(out.mean() / (out.std(ddof=1) / np.sqrt(n_eff))), t_raw


class Ctx:
    """Everything shared by all fits: panel, macro state, targets, retrieval features for each horizon (true and shuffled)."""

    def __init__(self, panel, macro_df, fred_table=None, horizons=config.HORIZONS, seed=0):
        self.panel = panel
        self.n, self.E = panel["valid"].shape
        self.mp = MC.build_macro(panel, macro_df, fred_table)
        self.horizons = tuple(horizons)
        self.Y, self.FWD, self.R, self.RZ, self.CONC, self.Rs, self.RZs, self.CONCs = {}, {}, {}, {}, {}, {}, {}, {}
        self.first = (self.mp["first_ok"] + 5) if self.mp is not None else 60
        if self.mp is not None:
            self.shuf = RT.shuffle_map(self.n, self.mp["first_ok"], seed)
            self.Fz_s = self.mp["Fz"][self.shuf]
        for h in self.horizons:
            y, fwd = TG.forward_targets(panel, h)
            self.Y[h], self.FWD[h] = y, fwd
            if self.mp is not None:
                R, c = RT.retrieve(self.mp, y, h)
                self.R[h], self.CONC[h], self.RZ[h] = R, c, self._z(R, panel["valid"])
                Rs, cs = RT.retrieve(self.mp, y, h, state_src=self.Fz_s)
                self.Rs[h], self.CONCs[h], self.RZs[h] = Rs, cs, self._z(Rs, panel["valid"])

    @staticmethod
    def _z(R, valid):
        Rm = np.where(valid, R, np.nan)
        with np.errstate(all="ignore"):
            mu = np.nanmean(Rm, axis=1, keepdims=True); sd = np.nanstd(Rm, axis=1, keepdims=True)
        return np.nan_to_num((Rm - mu) / np.maximum(sd, 1e-9))

    def rows(self, variant, h, days, need_label=True):
        """design matrix for the (day, ETF) rows of `days`: [13 daily features, macro state?, retrieval?, ETF id]; returns X, t_of_row, e_of_row, y (NaN if the label is unknown)."""
        sp = SPEC[variant]; P = self.panel
        days = np.asarray(days)
        ti, ei = np.where(P["valid"][days]); t = days[ti]
        parts = [P["X"][t, ei, :NF].astype(np.float32)]
        if sp["macro"] and self.mp is not None:
            parts.append((self.Fz_s if sp.get("shuf") else self.mp["Fz"])[t])
        if sp["retr"] and self.mp is not None:
            R, RZ, C = (self.Rs, self.RZs, self.CONCs) if sp.get("shuf") else (self.R, self.RZ, self.CONC)
            parts += [R[h][t, ei][:, None], RZ[h][t, ei][:, None], C[h][t][:, None]]
        parts.append(ei[:, None].astype(np.float32))
        X = np.hstack(parts).astype(np.float32)
        y = self.Y[h][t, ei]
        if need_label:
            keep = np.isfinite(y)
            return X[keep], t[keep], ei[keep], y[keep]
        return X, t, ei, y


def _labels(y, t):
    """LambdaRank relevance: the quintile of the relative outcome within the day (0..4)."""
    lab = np.zeros(len(y), dtype=int)
    for tt in np.unique(t):
        m = t == tt
        r = rankdata(y[m]); lab[m] = np.minimum((r - 1) / m.sum() * config.LABEL_QUANTILES, config.LABEL_QUANTILES - 1).astype(int)
    return lab


def _fit(variant, X, t, y, seed, n_trees):
    import lightgbm as lgb
    sp = SPEC[variant]
    cat = [X.shape[1] - 1]
    if sp["obj"] == "rank":
        prm = {k: v for k, v in config.LGBM_PARAMS.items() if k != "n_estimators"}
        mdl = lgb.LGBMRanker(objective="lambdarank", n_estimators=n_trees, random_state=seed, lambdarank_truncation_level=10, **prm)
        _, counts = np.unique(t, return_counts=True)
        mdl.fit(X, _labels(y, t), group=counts, categorical_feature=cat)
    else:
        prm = dict(config.LGBM_REG_PARAMS if variant == "lgbm_reg" else config.LGBM_PARAMS); prm["n_estimators"] = n_trees; prm["random_state"] = seed
        mdl = lgb.LGBMRegressor(**prm)
        mdl.fit(X, np.clip(y, -config.Y_CLIP, config.Y_CLIP), categorical_feature=cat)
    return mdl


def _zday(score, t):
    out = np.zeros(len(score))
    for tt in np.unique(t):
        m = t == tt; s = score[m]; out[m] = (s - s.mean()) / (s.std() + 1e-9)
    return out


def fit_predict(ctx: Ctx, variant: str, h: int, b0: int, days, seed: int = 0, n_seeds=None):
    """Fit `variant` for the refit date b0 and score `days`. Returns (scores (len(days), E) or None if it abstains, info)."""
    n_seeds = config.N_SEEDS if n_seeds is None else n_seeds
    sp = SPEC[variant]; days = np.asarray(days)
    tr_hi = b0 - h                                                         # a row s has a known h-day outcome only if s + h <= b0
    info = {"variant": variant, "h": h}
    if sp.get("gated", True):
        hold_lo = tr_hi - config.HOLDOUT_DAYS + 1
        tr_days = np.arange(ctx.first, hold_lo)
        if len(tr_days) < 400:
            return None, dict(info, abstain=True, reason="too little history")
        half = hold_lo + config.HOLDOUT_DAYS // 2
        Xtr, ttr, _, ytr = ctx.rows(variant, h, tr_days)
        Xs, ts_, _, ys = ctx.rows(variant, h, np.arange(hold_lo, half))
        Xg, tg_, _, yg = ctx.rows(variant, h, np.arange(half, tr_hi + 1))
        mdl = _fit(variant, Xtr, ttr, ytr, seed, max(config.TREES_GRID))
        best_k, best_ic = config.TREES_GRID[0], -9.0
        for k in config.TREES_GRID:
            ic, _, _ = _ic_rows(mdl.predict(Xs, num_iteration=k), ys, ts_, h)
            if ic > best_ic:
                best_k, best_ic = k, ic
        g_ic, g_t, g_raw = _ic_rows(mdl.predict(Xg, num_iteration=best_k), yg, tg_, h)
        info.update({"trees": best_k, "sel_ic": best_ic, "gate_ic": g_ic, "gate_t": g_t, "gate_t_raw": g_raw, "abstain": not (g_ic > 0 and g_t >= config.GATE_T)})
        if info["abstain"]:
            return None, info
        k_final = best_k
    else:
        k_final = SPEC_TREES.get(variant, config.LGBM_REG_PARAMS["n_estimators"]); info.update({"abstain": False})
    Xa, ta, _, ya = ctx.rows(variant, h, np.arange(ctx.first, tr_hi + 1))                              # refit on ALL labelled data, including the held-out year
    Xp, tp, ep, _ = ctx.rows(variant, h, days, need_label=False)
    z = np.zeros(len(Xp))
    for s in range(n_seeds):
        mdl = _fit(variant, Xa, ta, ya, seed + 17 * s + 1, k_final)
        z += _zday(mdl.predict(Xp), tp)
    sc = np.full((len(days), ctx.E), np.nan)
    pos = {int(d): i for i, d in enumerate(days)}
    for r in range(len(Xp)):
        sc[pos[int(tp[r])], ep[r]] = z[r] / n_seeds
    return sc, info


SPEC_TREES = {}


# ---------------------------------------------------------------------------
# Classical competitors
# ---------------------------------------------------------------------------
def rolling_ridge(ctx, h, days):
    P = ctx.panel; n, E = ctx.n, ctx.E
    out = np.full((n, E), np.nan)
    for d in days:
        lo, hi = max(d - config.ROLL_WINDOW - h, 0), d - h + 1
        if hi - lo < 30:
            continue
        ti, ei = np.where(P["valid"][lo:hi] & np.isfinite(ctx.Y[h][lo:hi])); t = ti + lo
        X, y = P["X"][t, ei, :NF], ctx.Y[h][t, ei]
        if len(y) < 40:
            continue
        beta = np.linalg.solve(X.T @ X + config.ROLL_RIDGE_ALPHA * np.eye(NF), X.T @ y)
        qi = np.where(P["valid"][d])[0]
        out[d, qi] = P["X"][d, qi, :NF] @ beta
    return out


def fixed_and_macro_ridge(ctx, h, b0, days):
    P = ctx.panel; n, E = ctx.n, ctx.E
    fr = np.full((n, E), np.nan); rm = np.full((n, E), np.nan)
    Xa, ta, ea, ya = ctx.rows("lgbm_rank", h, np.arange(ctx.first, b0 - h + 1))
    X13 = Xa[:, :NF]
    if len(ya) < 500:
        return fr, rm
    beta = np.linalg.solve(X13.T @ X13 + config.RIDGE_ALPHA * np.eye(NF), X13.T @ ya)
    Fz = ctx.mp["Fz"] if ctx.mp is not None else np.zeros((n, 1), np.float32)
    rb = {}
    for i in range(E):
        sel = ea == i
        if sel.sum() < 300:
            continue
        A = np.column_stack([X13[sel], Fz[ta[sel]]]); mu_a, sd_a = A.mean(0), A.std(0) + 1e-6
        A = (A - mu_a) / sd_a; yy = ya[sel] - ya[sel].mean()
        rb[i] = (mu_a, sd_a, np.linalg.solve(A.T @ A + 30.0 * len(yy) / 1000 * np.eye(A.shape[1]), A.T @ yy))
    for d in days:
        qi = np.where(P["valid"][d])[0]
        Xq = P["X"][d, qi, :NF]
        fr[d, qi] = Xq @ beta
        for j, i in enumerate(qi):
            if i in rb:
                mu_a, sd_a, w = rb[i]
                rm[d, i] = float(((np.concatenate([Xq[j], Fz[d]]) - mu_a) / sd_a) @ w)
    return fr, rm


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def eval_window(ctx: Ctx, eval_days=None):
    n = ctx.n; dates = ctx.panel["dates"]
    need = ctx.first + config.HOLDOUT_DAYS + 400 + max(config.HORIZONS)
    if eval_days is not None:
        d0 = max(need, n - 1 - eval_days)
    else:
        d0 = max(need, int(np.searchsorted(dates.values, np.datetime64(config.EVAL_START))), config.MIN_HISTORY_DAYS)
    return d0, n - 1


def run_walk_forward(panel: Dict, macro_df, fred_table=None, eval_days=None, horizons=config.HORIZONS, fit_lgbm=True, log=None, seed=0, ctx=None) -> Dict:
    ctx = ctx or Ctx(panel, macro_df, fred_table, horizons, seed)
    d0, d1 = eval_window(ctx, eval_days)
    n, E = ctx.n, ctx.E
    starts = list(range(d0, d1, config.REFIT_DAYS))
    blocks = [list(range(b, min(b + config.REFIT_DAYS, d1))) for b in starts]
    scores = {h: {} for h in horizons}; active = {h: {} for h in horizons}; blk = []
    for h in horizons:
        for v in variants_for(h) + ("roll_ridge", "fixed_ridge", "ridge_macro", "momentum"):
            scores[h][v] = np.full((n, E), np.nan); active[h][v] = np.zeros(n, bool)
    allday = np.array([d for b in blocks for d in b])
    for bi, (b0, days) in enumerate(zip(starts, blocks)):
        info_b = {"b0": int(b0), "date": str(panel["dates"][b0].date())}
        for h in horizons:
            fr, rm = fixed_and_macro_ridge(ctx, h, b0, days)
            for v, arr in (("fixed_ridge", fr), ("ridge_macro", rm)):
                scores[h][v][days] = arr[days]; active[h][v][days] = True
            for v in variants_for(h):
                if v == "lgbm_reg" and not fit_lgbm:
                    continue
                sc, info = fit_predict(ctx, v, h, b0, days, seed=seed + b0)
                info_b["%s_h%d" % (v, h)] = {k: info.get(k) for k in ("trees", "sel_ic", "gate_ic", "gate_t", "abstain")}
                if sc is not None:
                    scores[h][v][days] = sc; active[h][v][days] = True
        blk.append(info_b)
        if log:
            log("  block %s: %s" % (info_b["date"], {k: ("abstain" if x["abstain"] else "speaks t=%.2f" % x["gate_t"]) for k, x in info_b.items() if k.startswith("hier_h")}))
    for h in horizons:
        rr = rolling_ridge(ctx, h, allday)
        scores[h]["roll_ridge"][allday] = rr[allday]; active[h]["roll_ridge"][allday] = True
        mom = np.where(panel["valid"], panel["X"][:, :, 2], np.nan)
        scores[h]["momentum"][allday] = mom[allday]; active[h]["momentum"][allday] = True
    return {"scores": scores, "active": active, "days": allday, "window": (d0, d1), "blocks": blk, "ctx": ctx}


def summarize(panel: Dict, r: Dict, horizons=config.HORIZONS) -> Dict:
    ctx = r["ctx"]; out = {}
    for h in horizons:
        days = r["days"][::h]                                              # non-overlapping rebalance days
        out[h] = {"methods": {}, "paired": {}, "n_periods": int(len(days))}
        ser = {}
        valid_day = np.isfinite(ctx.Y[h]).sum(axis=1) >= config.MIN_ETFS_PER_DAY
        for v, sc in r["scores"][h].items():
            if not r["active"][h][v][days].any() and v in RANKERS and not np.isfinite(sc[days]).any():
                pass
            ic = daily_ic(sc[days], ctx.Y[h][days])
            gr, nt = topn_series(sc[days], ctx.FWD[h][days])
            if v in RANKERS:                                                # abstention: no forecast = IC 0, no trade
                sil = valid_day[days] & ~r["active"][h][v][days]
                ic = np.where(sil, 0.0, ic); gr = np.where(sil, 0.0, gr); nt = np.where(sil, 0.0, nt)
            ser[v] = (ic, gr, nt)
            if not np.isfinite(ic).any():
                continue
            out[h]["methods"][v] = {"ic_mean": float(np.nanmean(ic)), "ic_t": tstat(ic), "gross_bps": float(np.nanmean(gr) * 1e4), "net_bps": float(np.nanmean(nt) * 1e4), "net_t": tstat(nt),
                                    "net_bps_per_day": float(np.nanmean(nt) * 1e4 / h), "n_periods": int(np.isfinite(ic).sum()), "active_share": float(r["active"][h][v][days].mean())}
        comp = [k for k in COMPETITORS if k in out[h]["methods"]]
        out[h]["best_competitor"] = max(comp, key=lambda k: out[h]["methods"][k]["ic_mean"]) if comp else None
        for base in list(COMPETITORS) + list(CONTROLS):
            if "hier" in ser and base in ser:
                d = ser["hier"][0] - ser[base][0]; dn = ser["hier"][2] - ser[base][2]
                out[h]["paired"][base] = {"d_ic": float(np.nanmean(d)), "t": tstat(d), "d_net_bps": float(np.nanmean(dn) * 1e4), "net_t": tstat(dn)}
    return out


def verdict(summary_h: Dict, h: int) -> Dict:
    m = summary_h["methods"].get("hier"); best = summary_h.get("best_competitor")
    pr = summary_h["paired"].get(best) if best else None
    if not m or not pr:
        return {"verdict": "Not enough data", "reason": "No walk-forward predictions."}
    sec = h != config.PRIMARY_H
    t_sup = config.IC_T_SECONDARY_SUPPORTED if sec else config.IC_T_SUPPORTED
    t_sug = config.IC_T_SECONDARY_SUGGESTIVE if sec else config.IC_T_SUGGESTIVE
    act = m.get("active_share", 1.0)
    notes = []
    for ctrl, label in (("macro_rank", "retrieval"), ("lgbm_rank", "macro+retrieval"), ("hier_shuffled", "shuffled-macro control")):
        p = summary_h["paired"].get(ctrl)
        if p is not None:
            notes.append("hier minus %s: dIC t = %.2f" % (label.replace("macro+retrieval", "no-macro model").replace("retrieval", "no-retrieval model"), p["t"]))
    note = " Ablations: " + "; ".join(notes) + "." if notes else ""
    if m["ic_t"] >= t_sup and pr["t"] >= t_sup and m["net_bps"] > 0:
        v, why = "Supported", "Significant IC, beats the best competitor (%s), and the top-3 pays after costs." % best
    elif m["ic_t"] >= t_sug and pr["t"] >= t_sug:
        v, why = "Suggestive", "Some ranking information beyond the best competitor (%s)" % best + ("" if m["net_bps"] > 0 else ", but the top-3 does not pay after costs (%.1f bps per period)." % m["net_bps"])
    else:
        v, why = "Not supported", "Does not rank ETFs better than the best competitor, %s (IC t = %.2f, paired dIC t = %.2f); it made a forecast in %.0f%% of periods." % (best, m["ic_t"], pr["t"], 100 * act)
    return {"verdict": v, "reason": why + note, "best_competitor": best, "ic_mean": m["ic_mean"], "ic_t": m["ic_t"], "net_bps": m["net_bps"], "active_share": act, "vs_best": pr, "threshold_t": t_sup}


CODE_VERSION = "2026-12-19.1"      # a LITERAL in every module: a file from another release is named by trainer.py

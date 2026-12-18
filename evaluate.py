"""
evaluate.py  —  does the hierarchical mixed-frequency model rank ETFs better than the alternatives, and does its MACRO layer contribute?

Models on identical (day, ETF) rows (walk-forward over the last EVAL_YEARS; refit every REFIT_DAYS; every forecast uses only information through its day's close):
  hier           the hierarchical model: monthly macro tokens attend, month weights projected onto the daily grid
  flat           the SAME macro summary in the head but no attention ("a model with the same macro representation")
  fast           no macro information at all
  hier_shuffled  CONTROL (the paper's own): hier with each day's macro replaced by that of a random earlier day; not a competitor
  roll_ridge / fixed_ridge / lgbm / momentum   the feature-based models of the earlier engines
  lgbm_macro     LightGBM on the 13 features + the macro summary + the ETF id
  ridge_macro    per-ETF ridge on the 13 features + the macro summary (ETF-specific macro loadings)
The network variants ABSTAIN for a block when the held-out gate (model.fit) does not confirm them (IC counted as 0, no trade); the share of active days is reported.
"""

import numpy as np
from scipy.stats import rankdata
from typing import Dict

import config
import macro as MC
import model as M

NF = config.N_FEAT
NN_MODES = ("hier", "flat", "fast", "hier_shuffled")
CONTROLS = ("hier_shuffled",)
COMPETITORS = ("flat", "fast", "roll_ridge", "fixed_ridge", "lgbm", "lgbm_macro", "ridge_macro", "momentum")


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


def topn_series(score, ret_next, top_n=None, cost_bps=None):
    top_n = config.TOP_N if top_n is None else top_n
    cost_bps = config.TRADING_COST_BPS if cost_bps is None else cost_bps
    n = score.shape[0]
    gross, net = np.full(n, np.nan), np.full(n, np.nan)
    prev = None
    for t in range(n):
        m = np.isfinite(score[t]) & np.isfinite(ret_next[t])
        if m.sum() < config.MIN_ETFS_PER_DAY or np.ptp(score[t, m]) == 0:
            prev = None
            continue
        idx = np.where(m)[0]
        order = idx[np.argsort(-score[t, idx])][:top_n]
        g = ret_next[t, order].mean() - ret_next[t, idx].mean()
        repl = (top_n - len(set(order.tolist()) & prev)) / top_n if prev is not None else 0.0
        gross[t], net[t] = g, g - repl * cost_bps / 1e4
        prev = set(order.tolist())
    return gross, net


# ---------------------------------------------------------------------------
# Competitors
# ---------------------------------------------------------------------------
def _rows(panel, lo, hi):
    ok = panel["valid"][lo:hi] & np.isfinite(panel["y"][lo:hi])
    t, e = np.where(ok)
    return t + lo, e, panel["X"][lo:hi][t, e][:, :NF], panel["y"][lo:hi][t, e]


def rolling_ridge(panel, days, K=config.ROLL_WINDOW, lam=config.ROLL_RIDGE_ALPHA):
    n, E = panel["valid"].shape
    mu = np.full((n, E), np.nan)
    for d in days:
        _, _, X, y = _rows(panel, max(d - K, 0), d)
        if len(y) < 40:
            continue
        beta = np.linalg.solve(X.T @ X + lam * np.eye(NF), X.T @ y)
        qi = np.where(panel["valid"][d])[0]
        mu[d, qi] = panel["X"][d, qi][:, :NF] @ beta
    return mu


def block_models(panel, mp, b0, days, fit_lgbm=True):
    """The fixed (per-block) competitors, fit on rows before b0 and applied to `days`: fixed ridge, LightGBM, LightGBM + macro + ETF id, per-ETF ridge + macro."""
    n, E = panel["valid"].shape
    out = {k: np.full((n, E), np.nan) for k in ("fixed_ridge", "lgbm", "lgbm_macro", "ridge_macro")}
    t_idx, e_idx, X, y = _rows(panel, 0, b0)
    if len(y) < 500:
        return out
    beta = np.linalg.solve(X.T @ X + config.RIDGE_ALPHA * np.eye(NF), X.T @ y)
    summ = mp["summary"] if mp is not None else np.zeros((n, 1), np.float32)
    gm = gmm = None
    if fit_lgbm:
        import lightgbm as lgb
        gm = lgb.LGBMRegressor(**config.LGBM_PARAMS).fit(X, y)
        Xm = np.column_stack([X, summ[t_idx], e_idx])
        gmm = lgb.LGBMRegressor(**config.LGBM_PARAMS).fit(Xm, y, categorical_feature=[Xm.shape[1] - 1])
    # per-ETF ridge on [the 13 features, the macro summary]
    rb = {}
    if mp is not None:
        for i in range(E):
            sel = e_idx == i
            if sel.sum() < 300:
                continue
            A = np.column_stack([X[sel], summ[t_idx[sel]]]); mu_a, sd_a = A.mean(0), A.std(0) + 1e-6
            A = (A - mu_a) / sd_a; yy = y[sel] - y[sel].mean()
            rb[i] = (mu_a, sd_a, np.linalg.solve(A.T @ A + 30.0 * len(yy) / 1000 * np.eye(A.shape[1]), A.T @ yy))
    for d in days:
        qi = np.where(panel["valid"][d])[0]
        Xq = panel["X"][d, qi][:, :NF]
        out["fixed_ridge"][d, qi] = Xq @ beta
        if gm is not None:
            out["lgbm"][d, qi] = gm.predict(Xq)
            out["lgbm_macro"][d, qi] = gmm.predict(np.column_stack([Xq, np.repeat(summ[d][None, :], len(qi), axis=0), qi]))
        for j, i in enumerate(qi):
            if i in rb:
                mu_a, sd_a, w = rb[i]
                a = (np.concatenate([Xq[j], summ[d]]) - mu_a) / sd_a
                out["ridge_macro"][d, i] = float(a @ w)
    return out


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def eval_window(panel, eval_days=None):
    n = len(panel["dates"])
    ed = int(config.EVAL_YEARS * 252) if eval_days is None else eval_days
    d1 = n - 1
    return max(config.MIN_HISTORY_DAYS, d1 - ed), d1


def run_walk_forward(panel: Dict, macro_df, eval_days: int = None, steps: int = None, modes=NN_MODES, fit_lgbm: bool = True, log=None, seed: int = 0) -> Dict:
    d0, d1 = eval_window(panel, eval_days)
    n, E = panel["valid"].shape
    mp = MC.build_macro(panel, macro_df)
    data = M.Data(panel, mp, seed=seed)
    starts = list(range(d0, d1, config.REFIT_DAYS))
    blocks = [list(range(b, min(b + config.REFIT_DAYS, d1))) for b in starts]
    modes = [m for m in modes if (mp is not None or m == "fast")]
    scores = {m: np.full((n, E), np.nan) for m in modes}
    active = {m: np.zeros(n, bool) for m in modes}
    attention = np.full((n, config.N_MONTHS), np.nan)
    blk_info = []
    comp = {k: np.full((n, E), np.nan) for k in ("fixed_ridge", "lgbm", "lgbm_macro", "ridge_macro")}
    for bi, (b0, days) in enumerate(zip(starts, blocks)):
        info_b = {"b0": int(b0), "date": str(panel["dates"][b0].date())}
        for mode in modes:
            p, info = M.fit(data, b0 - 1, mode, steps=steps, seed=seed + b0)
            info_b[mode] = {k: info.get(k) for k in ("sel_ic", "sel_t", "gate_ic", "gate_t", "abstain")}
            if p is not None:
                sc, a = M.predict(p, data, days, mode)
                scores[mode][days] = sc; active[mode][days] = True
                if mode == "hier":
                    attention[days] = a
        blk_info.append(info_b)
        bm = block_models(panel, mp, b0, days, fit_lgbm)
        for k in comp:
            comp[k][days] = bm[k][days]
        if log:
            log("  block %d-%d: %s" % (days[0], days[-1], {m: ("abstain" if info_b[m]["abstain"] else "speaks (gate t %.2f)" % info_b[m]["gate_t"]) for m in modes}))
    allday = np.array([d for b in blocks for d in b])
    scores.update({"roll_ridge": rolling_ridge(panel, allday), "fixed_ridge": comp["fixed_ridge"], "lgbm": comp["lgbm"], "lgbm_macro": comp["lgbm_macro"], "ridge_macro": comp["ridge_macro"],
                   "momentum": np.where(panel["valid"], panel["X"][:, :, 2], np.nan)})
    return {"scores": scores, "active": active, "days": allday, "window": (d0, d1), "blocks": blk_info, "attention": attention, "macro": mp, "data": data}


def summarize(panel: Dict, r: Dict) -> Dict:
    days = r["days"]
    mask = np.zeros(panel["valid"].shape[0], bool); mask[days] = True
    valid_day = np.isfinite(panel["y"]).sum(axis=1) >= config.MIN_ETFS_PER_DAY
    out = {"methods": {}, "paired": {}, "n_days": 0}
    ser = {}
    for k, sc in r["scores"].items():
        ic = daily_ic(sc, panel["y"]); gr, nt = topn_series(sc, panel["ret_next"])
        if k in NN_MODES:                                                       # abstention: no forecast = IC 0, no trade
            sil = mask & valid_day & ~r["active"][k]
            ic = np.where(sil, 0.0, ic); gr = np.where(sil, 0.0, gr); nt = np.where(sil, 0.0, nt)
        ser[k] = (ic, gr, nt)
        if not np.isfinite(ic[mask]).any():
            continue
        out["methods"][k] = {"ic_mean": float(np.nanmean(ic[mask])), "ic_t": tstat(ic[mask]), "gross_bps": float(np.nanmean(gr[mask]) * 1e4), "net_bps": float(np.nanmean(nt[mask]) * 1e4),
                             "net_t": tstat(nt[mask]), "n_days": int(np.isfinite(ic[mask]).sum()), "active_share": float(r["active"][k][mask].mean()) if k in r["active"] else 1.0}
    out["n_days"] = out["methods"].get("hier", {}).get("n_days", 0)
    comp = [k for k in COMPETITORS if k in out["methods"]]
    out["best_competitor"] = max(comp, key=lambda k: out["methods"][k]["ic_mean"]) if comp else None
    for base in list(COMPETITORS) + list(CONTROLS):
        if "hier" in ser and base in ser:
            d = (ser["hier"][0] - ser[base][0])[mask]; dn = (ser["hier"][2] - ser[base][2])[mask]
            out["paired"][base] = {"d_ic": float(np.nanmean(d)), "t": tstat(d), "d_net_bps": float(np.nanmean(dn) * 1e4), "net_t": tstat(dn)}
    return out


def verdict(summary: Dict) -> Dict:
    m = summary["methods"].get("hier"); best = summary.get("best_competitor")
    pr = summary["paired"].get(best) if best else None
    if not m or not pr:
        return {"verdict": "Not enough data", "reason": "No walk-forward predictions."}
    act = m.get("active_share", 1.0)
    sh = summary["paired"].get("hier_shuffled"); fa = summary["paired"].get("fast")
    macro_note = ""
    if sh is not None and fa is not None:
        macro_note = " Macro-layer check: hier minus fast dIC t = %.2f, hier minus shuffled-macro dIC t = %.2f (the macro layer contributes only if both are clearly positive)." % (fa["t"], sh["t"])
    if m["ic_t"] >= config.IC_T_SUPPORTED and pr["t"] >= config.IC_T_SUPPORTED and m["net_bps"] > 0:
        v, why = "Supported", "Significant IC, beats the best competitor (%s), and the top-3 pays after costs." % best
    elif m["ic_t"] >= config.IC_T_SUGGESTIVE and pr["t"] >= config.IC_T_SUGGESTIVE:
        v, why = "Suggestive", "Some ranking information beyond the best competitor (%s)" % best + ("" if m["net_bps"] > 0 else ", but the daily top-3 does not pay after costs (%.1f bps/day)." % m["net_bps"])
    else:
        v, why = "Not supported", "The model does not rank ETFs better than the best competitor, %s (IC t = %.2f, paired dIC t = %.2f); it made a forecast on %.0f%% of days." % (best, m["ic_t"], pr["t"], 100 * act)
    return {"verdict": v, "reason": why + macro_note, "best_competitor": best, "ic_mean": m["ic_mean"], "ic_t": m["ic_t"], "net_bps": m["net_bps"], "active_share": act, "vs_best": pr}


CODE_VERSION = "2026-12-09.2"      # a LITERAL in every module: a file from another release is named by trainer.py

"""
trainer.py  —  P2 HIERARCHICAL-MACRO-ATTENTION: the top-3 ETFs to trade at the next US close, from a hierarchical mixed-frequency attention model.

Each run, per universe: build the panel and the macro tokens; walk-forward over the last EVAL_YEARS (hier / flat / fast / shuffled-macro control, against the feature-based models, LightGBM with macro and a per-ETF macro ridge);
fit the final models on all history; if the hier model passes its held-out gate it names today's top 3 (with the monthly attention it used), otherwise it abstains and a reference ranking from the best competitor is shown.
"""
import os, sys, json, logging, warnings
from datetime import datetime
from typing import Dict
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import features as FE
import macro as MC
import model as M
import evaluate as E

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)
CODE_VERSION = "2026-12-09.2"
REQUIRED = {"config": ("GATE_T", "STRIDE", "N_MONTHS", "LOOKBACK", "RESULTS_REPO"), "macro": ("build_macro", "membership", "lookback_idx"), "model": ("fit", "predict", "Data", "MODES"),
            "evaluate": ("run_walk_forward", "summarize", "verdict", "block_models", "rolling_ridge"), "features": ("build_panel",)}


def check_versions():
    mods = {"config": config, "macro": MC, "model": M, "evaluate": E, "features": FE}
    problems = []
    for name, m in mods.items():
        if getattr(m, "CODE_VERSION", None) != CODE_VERSION:
            problems.append("%s.py is version %s, expected %s" % (name, getattr(m, "CODE_VERSION", "unknown (very old)"), CODE_VERSION))
        for sym in REQUIRED.get(name, ()):
            if not hasattr(m, sym):
                problems.append("%s.py is missing %s (an older copy)" % (name, sym))
    if problems:
        raise RuntimeError("Files from different releases - replace ALL files with the latest zip. " + "; ".join(problems))


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _clean(d):
    if isinstance(d, dict):
        return {str(k): _clean(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_clean(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return _f(d)
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (np.bool_,)):
        return bool(d)
    return d


def token_feature_names(cols):
    return ["level_z_" + c for c in cols] + ["chg_1m_" + c for c in cols] + ["var_in_month_" + c for c in cols] + ["mkt_ew_return_mtd", "mkt_dispersion"]


def attention_readout(panel, mp, att_row, t):
    """Which months the model attends to today, and the macro state of each."""
    K = config.N_MONTHS
    mid = mp["month_id"]; names = token_feature_names(mp["cols"])
    rows = []
    for j in range(K):
        mm = int(mid[t]) - (K - 1) + j
        rows.append({"month": "%04d-%02d" % (mm // 12, mm % 12 + 1), "months_ago": K - 1 - j, "attention": _f(att_row[j]), "available": bool(mp["mask"][t, j] > 0),
                     "state": {nm: _f(v) for nm, v in zip(names, mp["tokens"][t, j])}})
    return rows


def run_pipeline(prices_df, macro_df, fit_lgbm=True, eval_days=None, steps=None, modes=E.NN_MODES) -> Dict:
    out = {"status": "ok", "universes": {}}
    first = True
    for name, tickers in config.UNIVERSES.items():
        p = FE.build_panel(prices_df, macro_df, tickers, name)
        if p is None:
            continue
        n, Ne = p["valid"].shape
        if first:
            out["last_data_date"] = str(p["dates"][-1].date()); first = False
        logger.info("📊 %s: %d ETFs, %d days, macro=%s" % (name, Ne, n, p["have_macro"]))
        r = E.run_walk_forward(p, macro_df, eval_days=eval_days, steps=steps, modes=modes, fit_lgbm=fit_lgbm, log=logger.info)
        sm = E.summarize(p, r); v = E.verdict(sm)
        mp, data = r["macro"], r["data"]
        last = n - 1
        # final fits on all history and today's scores
        live = {}
        for mode in [m_ for m_ in ("hier", "flat", "fast") if m_ in r["active"]]:
            pm, info = M.fit(data, last, mode, steps=steps, seed=last)
            live[mode] = {"info": {k: info.get(k) for k in ("sel_ic", "sel_t", "gate_ic", "gate_t", "abstain")}}
            if pm is not None:
                sc, att = M.predict(pm, data, np.array([last]), mode)
                live[mode]["scores"] = sc[0]; live[mode]["att"] = att[0]
        qi = np.where(p["valid"][last])[0]
        picks, attn = [], None
        if "hier" in live and "scores" in live["hier"]:
            s = live["hier"]["scores"]
            order = qi[np.argsort(-s[qi])]
            picks = [{"etf": p["etfs"][j], "score": _f(s[j])} for j in order[:config.TOP_N]]
            if mp is not None:
                attn = attention_readout(p, mp, live["hier"]["att"], last)
        # reference ranking from the best feature-based competitor (shown only as a reference)
        ref_name = max([k for k in ("roll_ridge", "fixed_ridge", "lgbm", "lgbm_macro", "ridge_macro", "momentum") if k in sm["methods"]], key=lambda k: sm["methods"][k]["ic_mean"])
        if ref_name == "roll_ridge":
            rs = E.rolling_ridge(p, [last])[last]
        elif ref_name == "momentum":
            rs = np.where(p["valid"][last], p["X"][last, :, 2], np.nan)
        else:
            rs = E.block_models(p, mp, last, [last], fit_lgbm)[ref_name][last]
        ref = [{"etf": p["etfs"][j], "score": _f(rs[j])} for j in qi[np.argsort(-np.nan_to_num(rs[qi], nan=-9))][:config.TOP_N]]
        days = r["days"]
        ser = {"dates": [str(p["dates"][d].date()) for d in days[::config.SERIES_STEP]]}
        for k in ("hier", "flat", "fast", "ridge_macro", "lgbm_macro", "roll_ridge", "momentum"):
            scr = r["scores"].get(k)
            if scr is None:
                continue
            _, nt = E.topn_series(scr, p["ret_next"])
            if k in E.NN_MODES:
                nt = np.where(~r["active"][k] & np.isfinite(nt), 0.0, nt)
            ser[k] = [float(x) * 100 for x in np.cumsum(np.nan_to_num(nt[days]))[::config.SERIES_STEP]]
        out["universes"][name] = {"n_etfs": Ne, "have_macro": mp is not None, "window": [str(p["dates"][r["window"][0]].date()), str(p["dates"][r["window"][1] - 1].date())], "summary": sm, "verdict": v,
                                  "speaking": bool(picks), "picks": picks, "reference_model": ref_name, "reference": ref, "attention": attn, "live_gate": {k: x["info"] for k, x in live.items()},
                                  "blocks": r["blocks"], "series": ser, "macro_cols": mp["cols"] if mp else []}
        logger.info("  %s: hier IC %.4f (t %.2f, active %.0f%%) | best competitor %s | vs best dIC %.4f (t %.2f) | %s" % (name, sm["methods"]["hier"]["ic_mean"], sm["methods"]["hier"]["ic_t"], 100 * sm["methods"]["hier"]["active_share"],
                    sm["best_competitor"], sm["paired"][sm["best_competitor"]]["d_ic"], sm["paired"][sm["best_competitor"]]["t"], v["verdict"]) if "hier" in sm["methods"] else "  no hier results")
    return _clean(out)


def run_trainer(prices_loader=None, push: bool = True) -> Dict:
    check_versions()
    logger.info("🔄 Loading data...")
    try:
        if prices_loader is None:
            from data_manager import load_master_data, validate_data
            prices_df, macro_df = load_master_data()
            validate_data(prices_df, macro_df)
        else:
            prices_df, macro_df = prices_loader()
    except Exception as e:
        import traceback
        logger.error(f"Failed to load data: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return {}
    results = run_pipeline(prices_df, macro_df)
    results.update({"run_date": datetime.now().strftime("%Y-%m-%d"), "algorithm": "HIERARCHICAL-MACRO-ATTENTION",
                    "settings": {"eval_years": config.EVAL_YEARS, "refit_days": config.REFIT_DAYS, "lookback": config.LOOKBACK, "stride": config.STRIDE, "n_months": config.N_MONTHS, "steps": config.STEPS, "gate_t": config.GATE_T,
                                 "val_len": config.VAL_LEN, "cost_bps": config.TRADING_COST_BPS, "macro_cols": config.MACRO_COLS}})
    vpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_results.json")
    if os.path.exists(vpath):
        try:
            results["validation"] = json.load(open(vpath))
        except Exception:
            pass
    out = f"hma_results_{results['run_date']}.json"
    with open(out, "w") as f:
        json.dump(results, f, separators=(",", ":"), default=str)
    logger.info(f"💾 Saved: {out}")
    if push:
        try:
            from push_results import upload_results
            upload_results(out, hf_token=config.HF_TOKEN)
        except Exception as e:
            logger.warning(f"Could not upload results: {e}")
    return results


if __name__ == "__main__":
    out = run_trainer()
    if not out:
        logger.error("Run produced no results.")
        sys.exit(1)

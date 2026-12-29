"""
trainer.py  —  P2 HIERARCHICAL-MACRO-ATTENTION v2

Each run: load the master data and the FRED series (dated by first publication), then per universe: build the panel and the macro state, walk forward from 2013 at three horizons (1 / 5 / 21 days; 1 is the primary) with the
regime-retrieval ranker, its ablations and the classical competitors; fit the final models on all data and name today's top 3 per horizon if the held-out gate allows (otherwise abstain and show a reference ranking);
report which past months today's macro state resembles. The results file carries a fingerprint of the pre-registered settings.
"""
import os, sys, json, hashlib, logging, warnings
from datetime import datetime
from typing import Dict
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import features as FE
import fred as F
import macro as MC
import retrieval as RT
import targets as TG
import evaluate as E

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)
CODE_VERSION = "2026-12-19.1"
REQUIRED = {"config": ("FRED_SERIES", "HORIZONS", "EVAL_START", "GATE_T", "RESULTS_REPO", "K_RETRIEVE"), "fred": ("load_fred", "known_table", "to_known_series"), "macro": ("build_macro",),
            "retrieval": ("retrieve", "explain", "shuffle_map"), "targets": ("forward_targets",), "evaluate": ("Ctx", "run_walk_forward", "summarize", "verdict", "fit_predict", "fixed_and_macro_ridge", "rolling_ridge"),
            "features": ("build_panel",)}


def check_versions():
    mods = {"config": config, "fred": F, "macro": MC, "retrieval": RT, "targets": TG, "evaluate": E, "features": FE}
    problems = []
    for name, m in mods.items():
        if getattr(m, "CODE_VERSION", None) != CODE_VERSION:
            problems.append("%s.py is version %s, expected %s" % (name, getattr(m, "CODE_VERSION", "unknown (very old)"), CODE_VERSION))
        for sym in REQUIRED.get(name, ()):
            if not hasattr(m, sym):
                problems.append("%s.py is missing %s (an older copy)" % (name, sym))
    if problems:
        raise RuntimeError("Files from different releases - replace ALL files with the latest zip. " + "; ".join(problems))


def fingerprint() -> str:
    keys = {"horizons": config.HORIZONS, "eval_start": config.EVAL_START, "refit": config.REFIT_DAYS, "gate_t": config.GATE_T, "holdout": config.HOLDOUT_DAYS, "trees": config.TREES_GRID, "seeds": config.N_SEEDS,
            "k": config.K_RETRIEVE, "lgbm": config.LGBM_PARAMS, "fred": {k: v["transform"] for k, v in config.FRED_SERIES.items()}, "ic_t": [config.IC_T_SUPPORTED, config.IC_T_SUGGESTIVE, config.IC_T_SECONDARY_SUPPORTED, config.IC_T_SECONDARY_SUGGESTIVE],
            "cost": config.TRADING_COST_BPS, "chg": config.CHG_DAYS, "labels": config.LABEL_QUANTILES}
    return hashlib.sha256(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:12]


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


def reference_scores(ctx, panel, name, h, last):
    if name in ("hier", "macro_rank", "lgbm_rank", "lgbm_reg", "hier_reg", "hier_shuffled"):
        sc, _ = E.fit_predict(ctx, name, h, last, [last], seed=last)
        return None if sc is None else sc[0]
    if name == "roll_ridge":
        return E.rolling_ridge(ctx, h, [last])[last]
    if name == "momentum":
        return np.where(panel["valid"][last], panel["X"][last, :, 2], np.nan)
    fr, rm = E.fixed_and_macro_ridge(ctx, h, last, [last])
    return (fr if name == "fixed_ridge" else rm)[last]


def run_pipeline(prices_df, macro_df, fit_lgbm=True, eval_days=None, horizons=config.HORIZONS) -> Dict:
    out = {"status": "ok", "universes": {}, "fingerprint": fingerprint()}
    fred_all, fred_status = F.load_fred(prices_df.index, config.FRED_API_KEY)
    out["fred_status"] = fred_status
    logger.info("FRED: %s", {k: ("ok" if v.get("ok") else "FAILED") for k, v in fred_status.items()})
    first = True
    for name, tickers in config.UNIVERSES.items():
        p = FE.build_panel(prices_df, macro_df, tickers, name)
        if p is None:
            continue
        n, Ne = p["valid"].shape
        if first:
            out["last_data_date"] = str(p["dates"][-1].date()); first = False
        ft = fred_all.reindex(p["dates"]) if len(fred_all.columns) else None
        logger.info("📊 %s: %d ETFs, %d days, macro series %s" % (name, Ne, n, (list(macro_df.columns) if macro_df is not None else []) + (list(ft.columns) if ft is not None else [])))
        ctx = E.Ctx(p, macro_df, ft, horizons)
        r = E.run_walk_forward(p, macro_df, ft, eval_days=eval_days, horizons=horizons, fit_lgbm=fit_lgbm, log=logger.info, ctx=ctx)
        sm = E.summarize(p, r, horizons)
        last = n - 1
        qi = np.where(p["valid"][last])[0]
        uni = {"n_etfs": Ne, "window": [str(p["dates"][r["window"][0]].date()), str(p["dates"][r["window"][1] - 1].date())], "horizons": {}, "blocks": r["blocks"], "macro_features": ctx.mp["names"] if ctx.mp else []}
        for h in horizons:
            v = E.verdict(sm[h], h)
            sc, info = E.fit_predict(ctx, "hier", h, last, [last], seed=last)
            picks = []
            if sc is not None:
                s = sc[0]; order = qi[np.argsort(-np.nan_to_num(s[qi], nan=-9))]
                picks = [{"etf": p["etfs"][j], "score": _f(s[j])} for j in order[:config.TOP_N]]
            best = sm[h]["best_competitor"]
            ref = []
            try:
                rs = reference_scores(ctx, p, best, h, last)
                if rs is not None:
                    ref = [{"etf": p["etfs"][j], "score": _f(rs[j])} for j in qi[np.argsort(-np.nan_to_num(rs[qi], nan=-9))][:config.TOP_N]]
            except Exception as e:
                logger.warning("reference ranking failed (%s): %s", best, e)
            uni["horizons"][str(h)] = {"verdict": v, "summary": sm[h], "speaking": bool(picks), "picks": picks, "gate": {k: info.get(k) for k in ("trees", "sel_ic", "gate_ic", "gate_t", "abstain", "reason")},
                                       "reference_model": best, "reference": ref}
            logger.info("  %s h=%d: hier IC %.4f (t %.2f, active %.0f%%) | best competitor %s | %s | live: %s" % (name, h, sm[h]["methods"]["hier"]["ic_mean"], sm[h]["methods"]["hier"]["ic_t"], 100 * sm[h]["methods"]["hier"]["active_share"], best, v["verdict"], "speaks" if picks else "abstains"))
        if ctx.mp is not None:
            ex = RT.explain(ctx.mp, ctx.Y[config.PRIMARY_H], config.PRIMARY_H, last)
            uni["retrieval"] = [{"month": e["month"], "weight": e["weight"], "distance": e["distance"],
                                 "best_etfs": [p["etfs"][j] for j in np.argsort(-np.nan_to_num(e["mean_outcome"], nan=-9))[:3]], "worst_etfs": [p["etfs"][j] for j in np.argsort(np.nan_to_num(e["mean_outcome"], nan=9))[:3]]} for e in ex]
            uni["macro_state"] = {nm: _f(v_) for nm, v_ in zip(ctx.mp["names"], ctx.mp["Fz"][last])}
        days = r["days"]
        ser = {"dates": [str(p["dates"][d].date()) for d in days[::config.SERIES_STEP]]}
        for k in ("hier", "macro_rank", "lgbm_rank", "lgbm_reg", "roll_ridge", "momentum"):
            scr = r["scores"][config.PRIMARY_H].get(k)
            if scr is None:
                continue
            _, nt = E.topn_series(scr[days], ctx.FWD[config.PRIMARY_H][days])
            if k in E.RANKERS:
                nt = np.where(~r["active"][config.PRIMARY_H][k][days] & np.isfinite(nt), 0.0, nt)
            ser[k] = [float(x) * 100 for x in np.cumsum(np.nan_to_num(nt))[::config.SERIES_STEP]]
        uni["series"] = ser
        out["universes"][name] = uni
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
    results.update({"run_date": datetime.now().strftime("%Y-%m-%d"), "algorithm": "HIERARCHICAL-MACRO-ATTENTION-v2",
                    "settings": {"eval_start": config.EVAL_START, "refit_days": config.REFIT_DAYS, "horizons": list(config.HORIZONS), "primary": config.PRIMARY_H, "gate_t": config.GATE_T, "holdout": config.HOLDOUT_DAYS,
                                 "trees_grid": list(config.TREES_GRID), "seeds": config.N_SEEDS, "k_retrieve": config.K_RETRIEVE, "cost_bps": config.TRADING_COST_BPS, "secondary_t": config.IC_T_SECONDARY_SUPPORTED}})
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

"""
validation.py  —  does the v2 pipeline stay quiet when nothing is there, find what is there, and keep release-dated macro data from leaking?

Synthetic markets with a KNOWN predictable component, run through the SAME walk-forward, gate and verdict code as real data (2,600 days, the last 1,000 evaluated in 4 annual blocks).
Worlds:  null (nothing) | fast (a one-day reversal) | regime_fast (recurring ~2-month macro regimes, ETF-specific effects) | macro_leak (a monthly activity shock drives returns DURING the month; the figure is published 12 days after
the month ends) — the last one is run with the figure dated by RELEASE (proper), dated by the period it describes (LEAKY) and not given at all, to show what a leak would look like.
Also recorded: the share of null-world fits whose held-out gate lets a ranker speak (the false-positive rate), per horizon.

    python validation.py run <world index> <seed>        # one run, saved as validation_w<i>_s<seed>.json
    python validation.py merge                           # -> validation_results.json
"""
import sys, json, glob, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
import config, simworld as S, evaluate as E

WORLDS = [("null", 0.03, (1, 5, 21)), ("fast", 0.04, (1,)), ("regime_fast", 0.04, (1, 21)), ("macro_leak", 0.03, (1,))]
N_DAYS, EVAL_DAYS = 2600, 1000


def one_run(i, seed):
    kind, share, hs = WORLDS[i]
    P = S.make_panel(kind, n=N_DAYS, share=share, seed=seed)
    tabs = [("proper", P["fred_table"])] if kind != "macro_leak" else [("proper", P["fred_table"]), ("leaky", P["fred_leaky"]), ("no_fred", None)]
    out = {"world": kind, "share": share, "seed": seed, "tables": {}}
    for label, tab in tabs:
        r = E.run_walk_forward(P, P["macro_df"], tab, eval_days=EVAL_DAYS, horizons=hs)
        sm = E.summarize(P, r, hs)
        d = {}
        for h in hs:
            s = sm[h]; v = E.verdict(s, h)
            d[str(h)] = {"verdict": v["verdict"], "best": s["best_competitor"], "methods": {k: {m: x[m] for m in ("ic_mean", "ic_t", "net_bps", "active_share")} for k, x in s["methods"].items()},
                         "paired": {k: {"d_ic": x["d_ic"], "t": x["t"]} for k, x in s["paired"].items()}}
        gates = {}
        for b in r["blocks"]:
            for k, x in b.items():
                if k not in ("b0", "date") and x.get("gate_t") is not None:
                    gates.setdefault(k, []).append({"gate_t": x["gate_t"], "speaks": not x["abstain"]})
        out["tables"][label] = {"horizons": d, "gates": gates}
    return out


def merge():
    files = sorted(glob.glob("validation_w*_s*.json"))
    runs = [json.load(open(f)) for f in files]
    worlds = []
    for i, (kind, share, hs) in enumerate(WORLDS):
        rs = [r for r in runs if r["world"] == kind]
        if not rs:
            continue
        w = {"world": kind, "share": share, "n_runs": len(rs), "tables": {}}
        for label in rs[0]["tables"]:
            tb = {"horizons": {}}
            for h in rs[0]["tables"][label]["horizons"]:
                hh = [r["tables"][label]["horizons"][h] for r in rs]
                meth = {k: {m: float(np.mean([x["methods"][k][m] for x in hh if k in x["methods"]])) for m in ("ic_mean", "ic_t", "net_bps", "active_share")} for k in hh[0]["methods"]}
                paired = {k: {"d_ic": float(np.mean([x["paired"][k]["d_ic"] for x in hh if k in x["paired"]])), "mean_t": float(np.mean([x["paired"][k]["t"] for x in hh if k in x["paired"]]))} for k in hh[0]["paired"]}
                verd = {}
                for x in hh:
                    verd[x["verdict"]] = verd.get(x["verdict"], 0) + 1
                tb["horizons"][h] = {"verdicts": verd, "best": [x["best"] for x in hh], "methods": meth, "paired": paired}
            gt = {}
            for r in rs:
                for k, lst in r["tables"][label]["gates"].items():
                    gt.setdefault(k, []).extend(lst)
            tb["gate_speak_share"] = {k: float(np.mean([g["speaks"] for g in lst])) for k, lst in gt.items()}
            tb["gate_fits"] = {k: len(lst) for k, lst in gt.items()}
            w["tables"][label] = tb
        worlds.append(w)
    json.dump({"n_days": N_DAYS, "eval_days": EVAL_DAYS, "worlds": worlds}, open("validation_results.json", "w"), indent=1)
    print("merged %d runs -> validation_results.json" % len(runs))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge()
    else:
        i, seed = int(sys.argv[2]), int(sys.argv[3])
        t0 = time.time(); o = one_run(i, seed); o["seconds"] = round(time.time() - t0)
        json.dump(o, open("validation_w%d_s%d.json" % (i, seed), "w"), indent=1)
        kind = WORLDS[i][0]
        for label, tb in o["tables"].items():
            for h, d in tb["horizons"].items():
                m = d["methods"]
                print("%-12s seed %d [%-7s] h=%-2s %-13s | hier %+.3f (act %3.0f%%) | macro_rank %+.3f | lgbm_rank %+.3f | hier_reg %s | shuffled %s | lgbm_reg %+.3f | ridge_macro %+.3f | best %s   [%ds]" % (
                    kind, seed, label, h, d["verdict"], m["hier"]["ic_mean"], 100 * m["hier"]["active_share"], m["macro_rank"]["ic_mean"], m["lgbm_rank"]["ic_mean"],
                    ("%+.3f" % m["hier_reg"]["ic_mean"]) if "hier_reg" in m else "n/a", ("%+.3f" % m["hier_shuffled"]["ic_mean"]) if "hier_shuffled" in m else "n/a", m["lgbm_reg"]["ic_mean"], m["ridge_macro"]["ic_mean"], d["best"], o["seconds"]), flush=True)

"""
validation.py  —  does the pipeline stay quiet when nothing is there, find what is there, and does the macro layer matter?

Synthetic mixed-frequency markets (simworld.py) with a KNOWN predictable component, several seeds each, through the SAME walk-forward, gate and verdict code as real data. Worlds:
  null               nothing is predictable                          fast               a constant 1-day reversal (macro irrelevant)
  macro_event        irregular macro announcements move the next day  macro_interaction  momentum in one macro regime, reversal in the other
Reported per world: IC of every method, the share of days each network variant speaks, the verdicts, and the paired differences that answer the paper's questions:
hier vs flat (does the ATTENTION add anything over the same macro summary?), hier vs fast (does macro help?), hier vs the shuffled-macro control, hier vs the best competitor.

    python validation.py <seeds> <world indices ...>     # saves validation_world_<i>.json
    python validation.py <seeds> merge                   # -> validation_results.json
"""
import sys, json, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
import config, simworld as S, evaluate as E

WORLDS = [("null", 0.02), ("fast", 0.05), ("macro_event", 0.10), ("macro_interaction", 0.06)]
N_DAYS, EVAL_DAYS, STEPS = 1500, 400, 200


def one_run(kind, share, seed):
    P = S.make_panel(kind, n=N_DAYS, share=share, seed=seed)
    r = E.run_walk_forward(P, P["macro_df"], eval_days=EVAL_DAYS, steps=STEPS)
    sm = E.summarize(P, r)
    return {"seed": seed, "methods": sm["methods"], "paired": sm["paired"], "best": sm["best_competitor"], "verdict": E.verdict(sm)["verdict"]}


def run_world(i, seeds):
    kind, share = WORLDS[i]
    runs = [one_run(kind, share, 200 + s) for s in range(seeds)]
    w = {"world": kind, "share": share, "n_runs": seeds, "verdicts": {}, "methods": {}, "paired": {}, "best": [r["best"] for r in runs]}
    for r in runs:
        w["verdicts"][r["verdict"]] = w["verdicts"].get(r["verdict"], 0) + 1
    for k in runs[0]["methods"]:
        w["methods"][k] = {m: float(np.mean([r["methods"][k][m] for r in runs if k in r["methods"]])) for m in ("ic_mean", "ic_t", "net_bps", "active_share")}
    for k in runs[0]["paired"]:
        w["paired"][k] = {"d_ic": float(np.mean([r["paired"][k]["d_ic"] for r in runs])), "mean_t": float(np.mean([r["paired"][k]["t"] for r in runs]))}
    return w


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    if len(sys.argv) > 2 and sys.argv[2] == "merge":
        out = {"seeds_per_world": seeds, "n_days": N_DAYS, "eval_days": EVAL_DAYS, "steps": STEPS, "worlds": [json.load(open("validation_world_%d.json" % i)) for i in range(len(WORLDS))]}
        json.dump(out, open("validation_results.json", "w"), indent=1); print("merged -> validation_results.json")
    else:
        for i in [int(a) for a in sys.argv[2:]]:
            t0 = time.time(); w = run_world(i, seeds); w["seconds"] = round(time.time() - t0)
            json.dump(w, open("validation_world_%d.json" % i, "w"), indent=1)
            m, p = w["methods"], w["paired"]
            print("%s (share %.2f) %s in %ds | best competitor per run: %s" % (w["world"], w["share"], w["verdicts"], w["seconds"], w["best"]), flush=True)
            print("   IC: " + " | ".join("%s %+.4f%s" % (k, v["ic_mean"], "" if v["active_share"] > 0.999 else " (act %.0f%%)" % (100 * v["active_share"])) for k, v in m.items()))
            print("   hier minus: " + " | ".join("%s %+.4f (t %+.2f)" % (k, x["d_ic"], x["mean_t"]) for k, x in p.items() if k in ("flat", "fast", "hier_shuffled", "lgbm_macro", "ridge_macro")), flush=True)

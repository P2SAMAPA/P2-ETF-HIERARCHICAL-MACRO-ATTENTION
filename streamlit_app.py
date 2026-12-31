import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import glob
import os
import plotly.graph_objects as go

st.set_page_config(page_title="P2 Hierarchical Macro Attention", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")

PRIMARY = "#2563eb"
INK = "#0f172a"
SUBTLE = "#64748b"
CARD_BORDER = "#e2e8f0"
PAGE_BG = "#f8fafc"
VCOL = {"Supported": "#16a34a", "Suggestive": "#d97706", "Not supported": "#dc2626", "Not enough data": "#64748b"}
LABEL = {"hier": "Regime-retrieval ranker (the engine)", "macro_rank": "Same without retrieval (macro state only)", "lgbm_rank": "Same without macro (daily features only)", "hier_reg": "CONTROL: engine with regression loss",
         "hier_shuffled": "CONTROL: engine with shuffled macro", "lgbm_reg": "LightGBM regression (earlier)", "roll_ridge": "Rolling ridge", "fixed_ridge": "Fixed ridge", "ridge_macro": "Per-ETF ridge + macro", "momentum": "Momentum"}
HNAME = {"1": "1 day (primary)", "5": "5 days", "21": "21 days"}

CSS = """
<style>
    .stApp { background-color: __BG__; }
    #MainMenu, footer {visibility: hidden;}
    .app-title { font-size: 1.9rem; font-weight: 800; color: __INK__; margin: 0; }
    .app-subtitle { color: __SUB__; font-size: 0.95rem; margin-bottom: 1.1rem; }
    .banner { background: #ffffff; border: 1px solid __BD__; border-left: 6px solid var(--accent); border-radius: 10px;
        padding: 0.8rem 1.1rem; font-size: 0.92rem; color: __INK__; margin: 0.4rem 0 0.8rem 0; }
    .pick-card { background: #ffffff; border: 1px solid __BD__; border-radius: 14px; padding: 1rem 1.2rem; text-align: center; }
    .pick-rank { font-size: 0.72rem; color: __SUB__; text-transform: uppercase; letter-spacing: 0.05em; }
    .pick-ticker { font-size: 1.8rem; font-weight: 800; color: __INK__; }
    .pick-sub { font-size: 0.78rem; color: __SUB__; }
    .note { font-size: 0.82rem; color: __SUB__; margin: 0.4rem 0 0.9rem 0; }
    div[data-testid="stDataFrame"] { border: 1px solid __BD__; border-radius: 10px; overflow: hidden; }
</style>
"""
st.markdown(CSS.replace("__BG__", PAGE_BG).replace("__INK__", INK).replace("__SUB__", SUBTLE).replace("__BD__", CARD_BORDER), unsafe_allow_html=True)

RESULTS_REPO = "P2SAMAPA/p2-etf-hier-macro-attn-results"


def _latest(repo_id):
    try:
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files(repo_id, repo_type="dataset")
        names = sorted(f for f in files if f.startswith("hma_results_") and f.endswith(".json"))
        return (names[-1], None) if names else (None, "No hma_results_*.json files found in " + repo_id + ".")
    except Exception as e:
        return None, "Could not list files in " + repo_id + ": " + str(e)


@st.cache_data(show_spinner="Loading results...")
def load_data(_k=""):
    notes = []
    local = glob.glob("hma_results_*.json")
    if local:
        f = sorted(local)[-1]
        try:
            return json.load(open(f)), ["Loaded local file: " + f]
        except Exception as e:
            notes.append("Could not parse " + f + ": " + str(e))
    name, err = _latest(RESULTS_REPO)
    if err:
        notes.append(err)
    else:
        try:
            h = {"Authorization": "Bearer " + os.environ["HF_TOKEN"]} if os.environ.get("HF_TOKEN") else {}
            r = requests.get("https://huggingface.co/datasets/" + RESULTS_REPO + "/resolve/main/" + name, headers=h, timeout=30)
            if r.status_code == 200:
                return r.json(), ["Loaded from HF dataset: " + name]
            notes.append("Fetching " + name + " returned HTTP " + str(r.status_code) + ".")
        except Exception as e:
            notes.append("Fetching " + name + " failed: " + str(e))
    return None, notes


def fnum(x, fmt="%.2f", na="n/a"):
    return na if x is None else fmt % x


def render_today(name, u):
    st.markdown("#### " + name.replace("_", " ").title())
    hs = u["horizons"]
    p = hs.get("1")
    if p:
        v = p["verdict"]
        st.markdown('<div class="banner" style="--accent: ' + VCOL.get(v["verdict"], "#64748b") + ';"><b>Next US close (1 day): ' + v["verdict"] + '.</b> ' + str(v.get("reason", "")) + '</div>', unsafe_allow_html=True)
        if p["picks"]:
            cols = st.columns(len(p["picks"]))
            for i, (c, x) in enumerate(zip(cols, p["picks"])):
                with c:
                    st.markdown('<div class="pick-card"><div class="pick-rank">#' + str(i + 1) + ' for the next US close</div><div class="pick-ticker">' + x["etf"] + '</div><div class="pick-sub">ranker score ' + fnum(x.get("score"), "%+.2f") + '</div></div>', unsafe_allow_html=True)
        else:
            g = p.get("gate", {})
            st.info("No pick: the ranker abstains. Its check on held-out days it never used for selection did not confirm it (IC " + fnum(g.get("gate_ic"), "%+.3f") + ", t " + fnum(g.get("gate_t"), "%+.2f")
                    + "; it must reach t >= 1.65). Reference ranking from the best competitor (" + str(LABEL.get(p.get("reference_model"), p.get("reference_model"))) + "): " + ", ".join(r["etf"] for r in p.get("reference", []))
                    + (". It carries no demonstrated skill while the verdict is Not supported." if v["verdict"] == "Not supported" else "."))
    rows = []
    for h in ("5", "21"):
        if h in hs:
            x = hs[h]
            rows.append({"Horizon": HNAME[h], "Verdict (needs t >= 2.5)": x["verdict"]["verdict"], "Speaks today": "yes" if x["picks"] else "no", "Top 3 if it speaks": ", ".join(y["etf"] for y in x["picks"]) or "—",
                         "Reference (best competitor)": ", ".join(y["etf"] for y in x.get("reference", [])), "Hold": h + " days"})
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("The 5- and 21-day horizons are secondary: six extra tests, so they must clear IC t >= 2.5 to count. The top 3 is held for the whole horizon.")


def render_retrieval(data):
    st.markdown('<div class="note">Instead of a learned attention, the model <b>retrieves</b>: it finds the past months whose macro state most resembles today\'s (using only months that are complete and whose outcomes are already known) and gives each ETF the average relative return it had in those months as a feature. '
                'This is the hard version of the paper\'s monthly attention: months are matched on macro state, the daily outcomes inside them are the values.</div>', unsafe_allow_html=True)
    for name, u in data["universes"].items():
        st.markdown("##### " + name.replace("_", " ").title())
        rt = u.get("retrieval")
        if not rt:
            st.caption("No retrieval available (too little history or no macro data).")
            continue
        df = pd.DataFrame(rt)
        fig = go.Figure(go.Bar(x=df["month"], y=df["weight"], marker_color=PRIMARY))
        fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", paper_bgcolor="white", yaxis=dict(title="Retrieval weight", gridcolor="#eef2f7"), xaxis=dict(title="Retrieved month"))
        st.plotly_chart(fig, use_container_width=True, key="rt_" + name)
        show = pd.DataFrame({"Month": df["month"], "Weight": df["weight"], "Distance": df["distance"], "Best ETFs then": df["best_etfs"].apply(lambda v: ", ".join(v)), "Worst ETFs then": df["worst_etfs"].apply(lambda v: ", ".join(v))})
        st.dataframe(show.style.format({"Weight": "{:.2f}", "Distance": "{:.2f}"}), use_container_width=True, hide_index=True)
        ms = u.get("macro_state") or {}
        top = sorted(ms.items(), key=lambda kv: -abs(kv[1] or 0))[:8]
        st.caption("Today's most extreme macro features (z-scores): " + ", ".join("%s %+.1f" % (k, v) for k, v in top if v is not None))


def render_macro(data):
    fs = data.get("fred_status", {})
    st.markdown('<div class="note">Every FRED value is dated by the day it was <b>first published</b> (ALFRED initial release), not by the period it describes; where FRED gives no plausible first-release date a conservative fixed lag is used. '
                'A value only enters the model on or after its publication day.</div>', unsafe_allow_html=True)
    if "_all" in fs:
        st.warning(fs["_all"].get("reason"))
        return
    rows = [{"FRED id": k, "Series": v.get("name"), "Loaded": "yes" if v.get("ok") else "NO", "Observations": v.get("observations"), "First public": v.get("first_public"), "Last public": v.get("last_public"),
             "Dated by first release": v.get("from_first_release"), "Dated by fixed lag": v.get("from_fixed_lag"), "Problem": v.get("reason")} for k, v in fs.items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Master-data series in the macro layer as well: VIX, T10Y2Y, DXY. A series marked NO was skipped (the rest of the run is unaffected).")


def render_evidence(name, u):
    st.markdown("#### " + name.replace("_", " ").title() + " — walk-forward " + u["window"][0] + " to " + u["window"][1])
    for h, x in u["horizons"].items():
        sm = x["summary"]
        st.markdown("**Horizon " + HNAME.get(h, h) + "** — best competitor: " + str(LABEL.get(sm.get("best_competitor"), sm.get("best_competitor"))) + " | " + str(sm["n_periods"]) + " non-overlapping periods")
        rows = [{"Method": LABEL.get(k, k), "IC": m["ic_mean"], "t": m["ic_t"], "Top-3 gross bps/period": m["gross_bps"], "Top-3 net bps/period": m["net_bps"], "Active": m["active_share"]} for k, m in sm["methods"].items()]
        st.dataframe(pd.DataFrame(rows).style.format({"IC": "{:+.4f}", "t": "{:+.2f}", "Top-3 gross bps/period": "{:+.1f}", "Top-3 net bps/period": "{:+.1f}", "Active": "{:.0%}"}, na_rep="n/a"), use_container_width=True, hide_index=True)
        pr = [{"Engine minus": LABEL.get(k, k), "IC difference": q["d_ic"], "paired t": q["t"], "net bps/period difference": q["d_net_bps"]} for k, q in sm["paired"].items()]
        with st.expander("Engine vs every competitor and control (horizon " + HNAME.get(h, h) + ")"):
            st.dataframe(pd.DataFrame(pr).style.format({"IC difference": "{:+.4f}", "paired t": "{:+.2f}", "net bps/period difference": "{:+.2f}"}, na_rep="n/a"), use_container_width=True, hide_index=True)
    st.caption("Reading the controls: engine minus no-macro model = does macro help; minus macro-only = does RETRIEVAL help; minus shuffled-macro = is the macro information used at all; minus regression-loss = does ranking beat regression. "
               "Ranker variants abstain when their held-out gate fails (counted as IC 0, no trade); 'Active' is the share of periods they spoke. Costs 15 bps round trip per rebalance.")
    ser = u.get("series", {})
    if ser.get("dates"):
        fig = go.Figure()
        for k, col in (("hier", PRIMARY), ("macro_rank", "#6366f1"), ("lgbm_rank", "#94a3b8"), ("lgbm_reg", "#16a34a"), ("roll_ridge", "#a855f7"), ("momentum", "#dc2626")):
            if k in ser:
                fig.add_trace(go.Scatter(x=ser["dates"], y=ser[k], mode="lines", name=LABEL.get(k, k), line=dict(color=col, width=2.2 if k == "hier" else 1.2)))
        fig.update_layout(height=270, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified", yaxis=dict(title="1-day horizon: cumulative net top-3 vs universe (%)", gridcolor="#eef2f7"),
                          xaxis=dict(gridcolor="#eef2f7"), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(fig, use_container_width=True, key="cum_" + name)
    bl = u.get("blocks", [])
    if bl:
        brow = []
        for b in bl:
            r_ = {"Refit date": b["date"]}
            for h in u["horizons"]:
                x = b.get("hier_h" + h)
                if x:
                    r_["h" + h + " gate t"] = x.get("gate_t"); r_["h" + h + " speaks"] = "no" if x.get("abstain") else "yes"
            brow.append(r_)
        with st.expander("Held-out gate of the engine at each annual refit"):
            st.dataframe(pd.DataFrame(brow).style.format({c: "{:+.2f}" for c in pd.DataFrame(brow).columns if c.endswith("gate t")}, na_rep="—"), use_container_width=True, hide_index=True)


def render_validation(data):
    v = data.get("validation")
    if not v:
        st.info("No validation_results.json shipped with this run.")
        return
    st.markdown('<div class="note">Synthetic markets with a known predictable component (' + str(v.get("n_days")) + ' days, the last ' + str(v.get("eval_days")) + ' evaluated), through the same walk-forward, gate and verdict code as real data.</div>', unsafe_allow_html=True)
    rows = []
    for w in v["worlds"]:
        for label, tb in w["tables"].items():
            for h, d in tb["horizons"].items():
                m = d["methods"]
                rows.append({"World": w["world"], "Macro data": label, "Horizon": h + "d", "Verdicts": json.dumps(d["verdicts"]), "Engine IC": m["hier"]["ic_mean"], "Engine active": m["hier"]["active_share"],
                             "No-retrieval IC": m["macro_rank"]["ic_mean"], "No-macro IC": m["lgbm_rank"]["ic_mean"], "Shuffled-macro IC": m.get("hier_shuffled", {}).get("ic_mean"),
                             "Engine - no-macro (t)": d["paired"].get("lgbm_rank", {}).get("mean_t"), "Engine - shuffled (t)": d["paired"].get("hier_shuffled", {}).get("mean_t")})
    st.dataframe(pd.DataFrame(rows).style.format({"Engine IC": "{:+.3f}", "Engine active": "{:.0%}", "No-retrieval IC": "{:+.3f}", "No-macro IC": "{:+.3f}", "Shuffled-macro IC": "{:+.3f}", "Engine - no-macro (t)": "{:+.1f}", "Engine - shuffled (t)": "{:+.1f}"}, na_rep="—"), use_container_width=True, hide_index=True)
    st.caption("macro_leak: 'proper' = each figure dated by its release day; 'leaky' = dated by the period it describes (what a mistake would look like); 'no_fred' = figure withheld.")
    nw = [w for w in v["worlds"] if w["world"] == "null"]
    if nw:
        tb = nw[0]["tables"]["proper"]
        fits = sum(tb["gate_fits"].values()); speaks = sum(tb["gate_speak_share"][k] * tb["gate_fits"][k] for k in tb["gate_fits"])
        st.caption("Null world: a ranker was allowed to speak in " + str(int(round(speaks))) + " of " + str(fits) + " gated fits (" + "%.1f" % (100 * speaks / max(fits, 1)) + "%; nominal 5%).")


def main():
    if "kb" not in st.session_state:
        st.session_state.kb = 0
    a, b = st.columns([5, 1])
    with a:
        st.markdown('<div class="app-title">🧭 P2 Hierarchical Macro Attention v2</div>', unsafe_allow_html=True)
        st.markdown('<div class="app-subtitle">Top-3 ETFs for the next US close (and 5- and 21-day holds) from regime retrieval on a release-dated macro layer, ranked by LightGBM LambdaRank.</div>', unsafe_allow_html=True)
    with b:
        if st.button("🔄 Refresh data", use_container_width=True):
            st.cache_data.clear(); st.session_state.kb += 1; st.rerun()
    data, notes = load_data(str(st.session_state.kb))
    if not data:
        st.error("No results found.")
        with st.expander("Why? (click for details)", expanded=True):
            for n_ in notes or ["No diagnostic information was returned."]:
                st.write("• " + n_)
        return
    st.caption("🕒 Results generated: **" + str(data.get("run_date", "Unknown")) + "** | data through " + str(data.get("last_data_date")) + " | settings fingerprint **" + str(data.get("fingerprint")) + "** (a change means the pre-registered settings were changed)")
    if data.get("status") != "ok":
        st.warning(str(data.get("message", "The run did not produce a ranking."))); return
    t1, t2, t3, t4, t5 = st.tabs(["🎯 Today", "🧭 Regime retrieval", "🌐 Macro data", "📊 Evidence", "🧪 Validation"])
    with t1:
        for name, u in data["universes"].items():
            render_today(name, u)
    with t2:
        render_retrieval(data)
    with t3:
        render_macro(data)
    with t4:
        for name, u in data["universes"].items():
            render_evidence(name, u)
    with t5:
        render_validation(data)


if __name__ == "__main__":
    main()

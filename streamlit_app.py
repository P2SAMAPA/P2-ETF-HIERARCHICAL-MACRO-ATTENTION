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
LABEL = {"hier": "Hierarchical (macro attention)", "flat": "Flat (same macro summary, no attention)", "fast": "Fast only (no macro)", "hier_shuffled": "CONTROL: hierarchical with shuffled macro",
         "roll_ridge": "Rolling ridge", "fixed_ridge": "Fixed ridge", "lgbm": "LightGBM", "lgbm_macro": "LightGBM + macro + ETF id", "ridge_macro": "Per-ETF ridge + macro", "momentum": "Momentum"}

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
    v = u["verdict"]
    st.markdown('<div class="banner" style="--accent: ' + VCOL.get(v["verdict"], "#64748b") + ';"><b>' + name.replace("_", " ").title() + ': ' + v["verdict"] + '.</b> ' + str(v.get("reason", "")) + '</div>', unsafe_allow_html=True)
    picks = u.get("picks", [])
    if picks:
        cols = st.columns(len(picks))
        for i, (c, p) in enumerate(zip(cols, picks)):
            with c:
                st.markdown('<div class="pick-card"><div class="pick-rank">#' + str(i + 1) + ' for the next US close</div><div class="pick-ticker">' + p["etf"] + '</div><div class="pick-sub">model score ' + fnum(p.get("score"), "%+.3f") + '</div></div>', unsafe_allow_html=True)
    else:
        g = u.get("live_gate", {}).get("hier", {})
        st.info("No pick: the hierarchical model abstains. Its held-out check did not confirm it (IC " + fnum(g.get("gate_ic"), "%+.3f") + ", t " + fnum(g.get("gate_t"), "%+.2f") + "; it must reach t >= "
                + str(1.65) + " on days it did not use for selection). A reference ranking from the best feature-based model (" + str(LABEL.get(u.get("reference_model"), u.get("reference_model"))) + ") is below; it is not a signal of this engine"
                + (" and carries no demonstrated skill while the verdict is Not supported." if v["verdict"] == "Not supported" else "."))
    ref = u.get("reference", [])
    if ref:
        st.caption("Reference ranking (" + str(LABEL.get(u.get("reference_model"), u.get("reference_model"))) + "): " + ", ".join(r["etf"] for r in ref))


def render_attention(data):
    st.markdown('<div class="note">The model reads the <b>current month\'s</b> macro state as a query against the <b>monthly macro tokens</b> of the previous 12 months, giving a weight per month; each month\'s weight is projected onto the days of that month and '
                're-weights the daily ETF behaviour. The macro layer here is built from <b>weekly and monthly aggregates of VIX, T10Y2Y and DXY plus market-wide state derived from the ETFs</b>: the shared dataset has no claims, CPI or employment series, '
                'so this is a weaker test of the paper\'s idea than real macro releases would be.</div>', unsafe_allow_html=True)
    for name, u in data["universes"].items():
        st.markdown("##### " + name.replace("_", " ").title())
        att = u.get("attention")
        if not att:
            st.caption("The hierarchical model abstained, so there is no attention to show.")
            continue
        df = pd.DataFrame(att)
        fig = go.Figure(go.Bar(x=df["month"], y=[0 if a is None else a for a in df["attention"]], marker_color=PRIMARY))
        fig.update_layout(height=230, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", paper_bgcolor="white", yaxis=dict(title="Attention weight", gridcolor="#eef2f7"), xaxis=dict(title="Month (current month on the right)"))
        st.plotly_chart(fig, use_container_width=True, key="att_" + name)
        keys = [k for k in att[-1]["state"].keys() if k.startswith("level_z_") or k.startswith("chg_1m_")]
        rows = [dict({"Month": a["month"], "Attention": a["attention"]}, **{k: a["state"].get(k) for k in keys}) for a in sorted(att, key=lambda a: -(a["attention"] or 0))[:6]]
        st.dataframe(pd.DataFrame(rows).style.format({c: "{:+.2f}" for c in pd.DataFrame(rows).columns if c != "Month"} | {"Attention": "{:.2f}"}, na_rep="—"), use_container_width=True, hide_index=True)
        st.caption("The six most-attended months and the macro state of each (z-scores of the level, and changes in the month).")


def render_evidence(name, u):
    sm = u["summary"]
    st.markdown("**" + name.replace("_", " ").title() + "** — walk-forward " + u["window"][0] + " to " + u["window"][1] + " (best competitor: " + str(LABEL.get(sm.get("best_competitor"), sm.get("best_competitor"))) + ")")
    rows = [{"Method": LABEL.get(k, k), "IC": x["ic_mean"], "t": x["ic_t"], "Top-3 gross bps/day": x["gross_bps"], "Top-3 net bps/day": x["net_bps"], "Active days": x["active_share"]} for k, x in sm["methods"].items()]
    st.dataframe(pd.DataFrame(rows).style.format({"IC": "{:+.4f}", "t": "{:+.2f}", "Top-3 gross bps/day": "{:+.1f}", "Top-3 net bps/day": "{:+.1f}", "Active days": "{:.0%}"}, na_rep="n/a"), use_container_width=True, hide_index=True)
    pr = [{"Hierarchical minus": LABEL.get(k, k), "IC difference": x["d_ic"], "paired t": x["t"], "net bps/day difference": x["d_net_bps"]} for k, x in sm["paired"].items()]
    st.dataframe(pd.DataFrame(pr).style.format({"IC difference": "{:+.4f}", "paired t": "{:+.2f}", "net bps/day difference": "{:+.2f}"}, na_rep="n/a"), use_container_width=True, hide_index=True)
    st.caption("Does macro matter? Compare hierarchical with fast-only and with the shuffled-macro control (both should be clearly worse if the macro layer contributes). Does the ATTENTION matter? Compare hierarchical with flat. "
               "The network variants abstain when their held-out check fails (counted as IC 0, no trade); 'Active days' is the share on which they spoke. Top-3 costs are 15 bps round trip.")
    bl = u.get("blocks", [])
    if bl:
        brow = []
        for b in bl:
            r_ = {"Refit date": b["date"]}
            for m_ in ("hier", "flat", "fast", "hier_shuffled"):
                if m_ in b:
                    r_[m_ + " gate t"] = b[m_].get("gate_t"); r_[m_ + " speaks"] = "no" if b[m_].get("abstain") else "yes"
            brow.append(r_)
        with st.expander("Held-out gate at each refit"):
            st.dataframe(pd.DataFrame(brow).style.format({c: "{:+.2f}" for c in pd.DataFrame(brow).columns if c.endswith("gate t")}, na_rep="—"), use_container_width=True, hide_index=True)
    ser = u.get("series", {})
    if ser.get("dates"):
        fig = go.Figure()
        for k, col in (("hier", PRIMARY), ("flat", "#6366f1"), ("fast", "#94a3b8"), ("ridge_macro", "#f59e0b"), ("lgbm_macro", "#16a34a"), ("roll_ridge", "#a855f7"), ("momentum", "#dc2626")):
            if k in ser:
                fig.add_trace(go.Scatter(x=ser["dates"], y=ser[k], mode="lines", name=LABEL.get(k, k), line=dict(color=col, width=2.2 if k == "hier" else 1.2)))
        fig.update_layout(height=270, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white", hovermode="x unified", yaxis=dict(title="Cumulative net top-3 vs universe (%)", gridcolor="#eef2f7"),
                          xaxis=dict(gridcolor="#eef2f7"), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
        st.plotly_chart(fig, use_container_width=True, key="cum_" + name)


def render_validation(data):
    v = data.get("validation")
    if not v:
        st.info("No validation_results.json shipped with this run.")
        return
    st.markdown('<div class="note">Synthetic mixed-frequency markets with a known predictable component (' + str(v.get("seeds_per_world")) + ' seeds each), through the same walk-forward, gate and verdict code as real data.</div>', unsafe_allow_html=True)
    rows = []
    for w in v["worlds"]:
        m, p = w["methods"], w["paired"]
        rows.append({"World": w["world"], "Verdicts": json.dumps(w["verdicts"]), "hier IC": m["hier"]["ic_mean"], "hier active": m["hier"]["active_share"], "flat IC": m["flat"]["ic_mean"], "fast IC": m["fast"]["ic_mean"], "shuffled IC": m["hier_shuffled"]["ic_mean"],
                     "best feature model": max(("roll_ridge", "fixed_ridge", "lgbm", "lgbm_macro", "ridge_macro", "momentum"), key=lambda k: m[k]["ic_mean"]), "its IC": max(m[k]["ic_mean"] for k in ("roll_ridge", "fixed_ridge", "lgbm", "lgbm_macro", "ridge_macro", "momentum")),
                     "hier - fast (t)": p.get("fast", {}).get("mean_t"), "hier - shuffled (t)": p.get("hier_shuffled", {}).get("mean_t"), "hier - flat (t)": p.get("flat", {}).get("mean_t")})
    st.dataframe(pd.DataFrame(rows).style.format({c: "{:+.4f}" for c in ("hier IC", "flat IC", "fast IC", "shuffled IC", "its IC")} | {"hier active": "{:.0%}", "hier - fast (t)": "{:+.2f}", "hier - shuffled (t)": "{:+.2f}", "hier - flat (t)": "{:+.2f}"}, na_rep="n/a"), use_container_width=True, hide_index=True)


def main():
    if "kb" not in st.session_state:
        st.session_state.kb = 0
    a, b = st.columns([5, 1])
    with a:
        st.markdown('<div class="app-title">🧭 P2 Hierarchical Macro Attention</div>', unsafe_allow_html=True)
        st.markdown('<div class="app-subtitle">Top-3 ETFs for the next US trading day from a two-level mixed-frequency model: a daily ETF layer and a monthly macro layer joined by hierarchical cross-attention.</div>', unsafe_allow_html=True)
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
    st.caption("🕒 Results generated: **" + str(data.get("run_date", "Unknown")) + "** | data through " + str(data.get("last_data_date")))
    if data.get("status") != "ok":
        st.warning(str(data.get("message", "The run did not produce a ranking."))); return
    t1, t2, t3, t4 = st.tabs(["🎯 Today", "🧭 Macro attention", "📊 Evidence", "🧪 Validation"])
    with t1:
        for name, u in data["universes"].items():
            render_today(name, u)
    with t2:
        render_attention(data)
    with t3:
        for name, u in data["universes"].items():
            render_evidence(name, u)
    with t4:
        render_validation(data)


if __name__ == "__main__":
    main()

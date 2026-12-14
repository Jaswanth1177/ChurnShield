"""ChurnShield campaign management dashboard (Streamlit).

Run:  streamlit run src/churnshield/dashboard/app.py        (needs the API running)
"""
from __future__ import annotations

import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
LABELS = {"random": "Random", "churn_risk": "Churn-risk targeting", "uplift_greedy": "Uplift (greedy ROI)",
          "uplift_optimal": "Uplift + MILP optimiser"}
COLORS = {"random": "#9aa0a6", "churn_risk": "#e8710a", "uplift_greedy": "#1a73e8", "uplift_optimal": "#188038"}
SEG_COLORS = {"Persuadable": "#188038", "Sure Thing": "#1a73e8", "Lost Cause": "#9aa0a6",
              "Sleeping Dog": "#d93025", "Not Eligible": "#dadce0"}

st.set_page_config(page_title="ChurnShield", page_icon="🛡️", layout="wide")


def api(method: str, path: str, **kw):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=180, **kw)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        st.error(f"API error on {path}: {e.response.text[:300] if e.response is not None else e}")
    except requests.RequestException as e:
        st.error(f"Cannot reach the API at {API_URL} ({e.__class__.__name__}). Is it running?")
    return None


@st.cache_data(ttl=60, show_spinner=False)
def cached_get(path: str):
    return api("GET", path)


def money(x) -> str:
    return "-" if x is None else f"{x:,.0f}"


with st.sidebar:
    st.title("🛡️ ChurnShield")
    st.caption("Telecom retention decisioning")
    health = api("GET", "/health")
    if health:
        st.success("API healthy" if health["status"] == "ok" else f"API {health['status']}")
    st.info("**Data:** only the real IBM Telco dataset. Offers are mapped to real customer states (tech support, "
            "contract, autopay); effects are **observational estimates**, not randomised-trial results.")
    st.caption(f"API: {API_URL}")
if not health:
    st.stop()

offers_meta = {o["offer_id"]: o for o in (cached_get("/offers") or [])}
tab_over, tab_opt, tab_cmp, tab_ab, tab_cust = st.tabs(
    ["Overview & evidence", "Campaign optimiser", "Strategy comparison", "A/B experiments", "Customer lookup"])

# ------------------------------------------------------------------------------------- overview
with tab_over:
    summ, met = cached_get("/summary?split=test"), cached_get("/metrics")
    if summ and met:
        seg = pd.DataFrame(summ["segments"])
        persuadable = int(seg.loc[seg.segment == "Persuadable", "customers"].sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers (held-out test)", f"{summ['customers']:,}")
        c2.metric("Actual churn rate", f"{summ['churn_rate']:.1%}")
        c3.metric("Persuadables", f"{persuadable:,}", f"{persuadable / summ['customers']:.0%} of base")
        c4.metric("Churn model PR-AUC", f"{met['churn_lgbm']['pr_auc']:.3f}",
                  f"baseline {met['churn_lgbm']['test_prevalence']:.3f}", delta_color="off")

        left, right = st.columns(2)
        with left:
            st.subheader("Customer segments")
            fig = go.Figure(go.Bar(x=seg.segment, y=seg.customers, marker_color=[SEG_COLORS.get(s, "#555") for s in seg.segment],
                                   text=seg.customers, textposition="outside"))
            fig.update_layout(height=320, margin=dict(t=10, b=10), yaxis_title="customers")
            st.plotly_chart(fig, width="stretch")
        with right:
            st.subheader("Churn model: precision-recall")
            pr = met["churn_lgbm"]["pr_curve"]
            fig = go.Figure()
            fig.add_scatter(x=pr["recall"], y=pr["precision"], name="LightGBM", line=dict(color="#1a73e8"))
            fig.add_hline(y=met["churn_lgbm"]["test_prevalence"], line_dash="dash", line_color="#9aa0a6")
            fig.update_layout(height=320, margin=dict(t=10, b=10), xaxis_title="recall", yaxis_title="precision")
            st.plotly_chart(fig, width="stretch")

        st.subheader("Do the offers actually work? Naive vs confounding-adjusted effect")
        diag = met["causal_diagnostics"]
        fig = go.Figure()
        for key, col, lab in (("naive", "#9aa0a6", "Naive difference"), ("dr", "#188038", "Adjusted (doubly robust)")):
            ks = list(diag)
            m = [diag[k][f"{key}_effect"] for k in ks]
            fig.add_scatter(x=m, y=ks, mode="markers", name=lab, marker=dict(color=col, size=11),
                            error_x=dict(type="data", symmetric=False, color=col,
                                         array=[diag[k][f"{key}_ci"][1] - diag[k][f"{key}_effect"] for k in ks],
                                         arrayminus=[diag[k][f"{key}_effect"] - diag[k][f"{key}_ci"][0] for k in ks]))
        fig.add_vline(x=0, line_color="black")
        fig.update_layout(height=300, margin=dict(t=10, b=10), xaxis_title="effect on churn probability (negative = protective)",
                          legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Contract and tech-support effects survive adjustment; autopay's apparent benefit was mostly "
                   "confounding. Offers must also pass held-out validation before they are ever recommended.")

        st.subheader("Uplift models on held-out customers (doubly-robust Qini)")
        cols = st.columns(len(offers_meta))
        for col, k in zip(cols, offers_meta):
            m = met[f"uplift_{k}"]
            t = m["test"][m["selected_learner"]]
            with col:
                st.markdown(f"**{offers_meta[k]['name']}**  \n`{m['selected_learner']}` · "
                            + ("✅ validated" if m["validated"] else "⛔ not validated"))
                fig = go.Figure()
                fig.add_scatter(x=t["qini_curve"]["x"], y=t["qini_curve"]["q"], name="Uplift model", line=dict(color="#188038", width=3))
                fig.add_scatter(x=t["churn_risk_curve"]["x"], y=t["churn_risk_curve"]["q"], name="Churn-risk ranking", line=dict(color="#e8710a"))
                fig.add_scatter(x=t["random_curve"]["x"], y=t["random_curve"]["q"], name="Random", line=dict(color="#9aa0a6", dash="dash"))
                fig.update_layout(height=280, margin=dict(t=10, b=10), xaxis_title="fraction targeted",
                                  yaxis_title="est. customers retained", legend=dict(orientation="h", font=dict(size=9)))
                st.plotly_chart(fig, width="stretch")

        cc = met.get("crosscheck")
        if cc and cc.get("rows"):
            with st.expander("Cross-check: our learners vs EconML and CausalML"):
                st.caption(f"Library versions: {cc['versions']}  ·  status: {cc['status']}")
                df = pd.DataFrame(cc["rows"]).pivot(index="implementation", columns="offer_id", values="qini_coefficient")
                st.dataframe(df.style.format("{:.4f}"), width="stretch")

# ------------------------------------------------------------------------------------ optimiser
with tab_opt:
    st.subheader("Assign retention offers under a budget")
    c1, c2, c3, c4 = st.columns(4)
    budget = c1.slider("Campaign budget", 500, 30000, 10000, 500)
    strategy = c2.selectbox("Strategy", list(LABELS), index=3, format_func=LABELS.get)
    cap_on = c3.checkbox("Cap customers contacted")
    cap = c3.number_input("Max customers", 10, 5000, 300, 10, disabled=not cap_on)
    min_roi = c4.slider("Minimum ROI per offer", 0.0, 5.0, 0.0, 0.25)
    persist = st.checkbox("Save this run to PostgreSQL", value=False)
    if st.button("Optimise", type="primary"):
        with st.spinner("Solving..."):
            st.session_state["opt"] = api("POST", "/optimize", json={
                "budget": budget, "strategy": strategy, "min_roi": min_roi, "persist": persist,
                "max_customers": int(cap) if cap_on else None})
    res = st.session_state.get("opt")
    if res:
        est, dr = res["estimated"], res.get("dr_evaluation", {})
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Customers targeted", f"{est['n_targeted']:,}")
        k2.metric("Expected cost", money(est["est_cost"]))
        k3.metric("Model-expected net value", money(est["est_net"]))
        k4.metric("Model-expected ROI", "-" if est["est_roi"] is None else f"{est['est_roi']:.0%}")
        k5.metric("Held-out estimate (DR)", money(dr.get("dr_net")),
                  f"95% CI [{money(dr.get('dr_net_ci_low'))}, {money(dr.get('dr_net_ci_high'))}]", delta_color="off",
                  help="Off-policy doubly-robust estimate on held-out customers.")
        st.caption(f"Offer mix: {res['offer_mix']}" + (f"  |  saved as run #{res['run_id']}" if "run_id" in res else ""))
        if "comparison" in res:
            comp = pd.DataFrame(res["comparison"])
            fig = go.Figure(go.Bar(
                x=[LABELS[s] for s in comp.strategy], y=comp["dr_net"], marker_color=[COLORS[s] for s in comp.strategy],
                error_y=dict(type="data", symmetric=False, array=comp["dr_net_ci_high"] - comp["dr_net"],
                             arrayminus=comp["dr_net"] - comp["dr_net_ci_low"])))
            fig.update_layout(height=320, margin=dict(t=30, b=10), yaxis_title="held-out net value (DR, 95% CI)",
                              title=f"Same budget ({budget:,}), four strategies")
            st.plotly_chart(fig, width="stretch")
        if res["assignments"]:
            df = pd.DataFrame(res["assignments"])
            st.dataframe(df.style.format({"uplift": "{:.3f}", "p_churn": "{:.2f}", "monthly_charges": "{:.2f}",
                                          "est_gain": "{:.0f}", "est_cost": "{:.0f}", "est_net": "{:.0f}", "est_roi": "{:.1f}"}),
                         hide_index=True, width="stretch", height=320)
            st.download_button("Download assignments (CSV)", df.to_csv(index=False), "assignments.csv", "text/csv")

# ---------------------------------------------------------------------------- strategy comparison
with tab_cmp:
    st.subheader("Net value vs budget (held-out customers, doubly-robust estimates)")
    sc = cached_get("/strategy-comparison")
    if sc:
        df = pd.DataFrame(sc)
        fig = go.Figure()
        for s, g in df.groupby("strategy"):
            g = g.sort_values("budget")
            fig.add_scatter(x=g.budget, y=g.dr_net, mode="lines+markers", name=LABELS[s],
                            line=dict(color=COLORS[s], width=3 if s == "uplift_optimal" else 2))
        fig.add_hline(y=0, line_color="black", line_width=1)
        fig.update_layout(height=420, xaxis_title="budget", yaxis_title="estimated net value", legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        piv = df.pivot(index="budget", columns="strategy", values="dr_net").rename(columns=LABELS)
        st.dataframe(piv.style.format("{:,.0f}"), width="stretch")
        st.caption("Estimates are noisy (≈1.4k held-out customers): see the confidence bands in "
                   "`reports/figures/budget_curve.png` and the `dr_net_ci_*` columns.")

# --------------------------------------------------------------------------------------- A/B test
with tab_ab:
    st.subheader("Simulate a campaign A/B test (digital twin)")
    st.caption("The twin draws outcomes from effects *estimated on the real data* by an independent doubly-robust "
               "learner. It tests experiment design (sample size, power, noise); only a real pilot can confirm the effects.")
    a1, a2, a3 = st.columns(3)
    ab_strategy = a1.selectbox("Policy under test", list(LABELS), index=3, format_func=LABELS.get, key="ab_s")
    ab_budget = a2.slider("Budget", 500, 30000, 10000, 500, key="ab_b")
    n_sims = a3.select_slider("Replications (for power)", [50, 100, 200, 500, 1000], 200)
    if st.button("Run simulated experiment", type="primary"):
        with st.spinner("Simulating..."):
            st.session_state["ab"] = api("POST", "/experiments/simulate",
                                         json={"strategy": ab_strategy, "budget": ab_budget, "n_sims": n_sims})
    ab = st.session_state.get("ab")
    if ab:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Churn: treatment vs holdout", f"{ab['churn_rate_treatment']:.1%}",
                  f"{-ab['abs_churn_reduction']:.1%} vs {ab['churn_rate_control']:.1%}", delta_color="inverse")
        k2.metric("p-value (churn)", f"{ab['p_value']:.4f}")
        k3.metric("Incremental net revenue", money(ab["incremental_net_revenue"]),
                  f"95% CI [{money(ab['incremental_net_revenue_ci_low'])}, {money(ab['incremental_net_revenue_ci_high'])}]", delta_color="off")
        k4.metric("Empirical power", f"{ab['empirical_power']:.0%}", f"{ab['n_sims']} replications", delta_color="off")
        st.caption(f"{ab['n_treatment']} treated / {ab['n_control']} holdout · campaign cost {money(ab['campaign_cost'])} · "
                   f"replications: mean {money(ab['sim_mean_net_revenue'])}, P(net revenue > 0) = {ab['sim_prob_positive_revenue']:.0%}")
        fig = go.Figure(go.Histogram(x=ab["sim_net_revenue_samples"], nbinsx=30, marker_color=COLORS[ab["strategy"]]))
        fig.add_vline(x=0, line_color="black")
        fig.update_layout(height=280, margin=dict(t=30, b=10), title="Incremental net revenue across replications",
                          xaxis_title="incremental net revenue", yaxis_title="experiments")
        st.plotly_chart(fig, width="stretch")

    with st.expander("Analyse a REAL experiment (upload results CSV)"):
        st.caption("Columns: `customer_id, group (treatment|control), churned (0/1), offer_id` (offer_id for treatment rows).")
        up = st.file_uploader("Experiment results", type="csv")
        if up is not None and st.button("Analyse uploaded experiment"):
            rows = pd.read_csv(up).to_dict("records")
            for r in rows:
                r["offer_id"] = None if pd.isna(r.get("offer_id")) else r.get("offer_id")
            real = api("POST", "/experiments/analyze", json={"rows": rows})
            if real:
                st.json({k: real[k] for k in ("n_treatment", "n_control", "churn_rate_treatment", "churn_rate_control",
                                              "p_value", "incremental_net_revenue", "incremental_net_revenue_ci_low",
                                              "incremental_net_revenue_ci_high", "roi")})
    with st.expander("Sample-size calculator"):
        s1, s2, s3 = st.columns(3)
        pc = s1.number_input("Control churn rate", 0.01, 0.99, 0.25, 0.01)
        pt = s2.number_input("Expected treatment churn rate", 0.01, 0.99, 0.20, 0.01)
        pw = s3.slider("Power", 0.5, 0.99, 0.8, 0.01)
        if pc != pt:
            r = api("GET", "/experiments/sample-size", params={"p_control": pc, "p_treatment": pt, "power": pw})
            if r:
                st.write(f"**{r['n_per_arm']:,} customers per arm** ({2 * r['n_per_arm']:,} total).")


def decision_card(d: dict):
    st.markdown(f"### {d['segment']}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn probability", f"{d['p_churn']:.1%}")
    m2.metric("Best offer", d["best_offer"])
    m3.metric("Expected net value", money(d["best_net"]))
    st.success(d["recommendation"])
    df = pd.DataFrame(d["offers"])[["offer_id", "eligible", "uplift", "est_net", "reason"]]
    st.dataframe(df.style.format({"uplift": "{:+.1%}", "est_net": "{:,.0f}"}, na_rep="-"), hide_index=True, width="stretch")


# ------------------------------------------------------------------------------------ customers
with tab_cust:
    st.subheader("Look up a customer")
    top = cached_get("/customers?segment=Persuadable&limit=15")
    cid = st.selectbox("Customer ID (top persuadables shown; type any ID)", [c["customer_id"] for c in top or []],
                       index=None, placeholder="e.g. 7590-VHVEG", accept_new_options=True)
    if cid:
        r = api("GET", f"/customers/{cid}")
        if r:
            decision_card(r["decision"])
            p = r["profile"]
            st.json({k: p[k] for k in ("contract", "internet_service", "tenure", "monthly_charges", "payment_method",
                                       "tech_support", "churn")}, expanded=False)
    st.divider()
    st.subheader("What-if scoring (new customer)")
    w1, w2, w3, w4 = st.columns(4)
    contract = w1.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = w2.selectbox("Internet", ["Fiber optic", "DSL", "No"], index=1)
    tenure = w3.slider("Tenure (months)", 0, 72, 30)
    monthly = w4.slider("Monthly charges", 18.0, 120.0, 65.0, 0.5)
    x1, x2, x3 = st.columns(3)
    pay = x1.selectbox("Payment", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    support = x2.selectbox("Tech support", ["No", "Yes"]) if internet != "No" else "No internet service"
    family = x3.checkbox("Has partner/dependents")
    n = "No internet service" if internet == "No" else "No"
    payload = {"gender": "Female", "senior_citizen": 0, "partner": "Yes" if family else "No", "dependents": "No",
               "tenure": tenure, "phone_service": "Yes", "multiple_lines": "No", "internet_service": internet,
               "online_security": n, "online_backup": n, "device_protection": n, "tech_support": support,
               "streaming_tv": n, "streaming_movies": n, "contract": contract, "paperless_billing": "Yes",
               "payment_method": pay, "monthly_charges": monthly}
    r = api("POST", "/score", json=payload)
    if r:
        decision_card(r)

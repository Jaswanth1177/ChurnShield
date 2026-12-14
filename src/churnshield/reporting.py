"""Saves everything a run produces: figures, CSV tables, metrics.json, RESULTS.md and TEST_REPORT.md."""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, db  # noqa: E402

COLORS = {"random": "#9aa0a6", "churn_risk": "#e8710a", "uplift_greedy": "#1a73e8", "uplift_optimal": "#188038"}
LABELS = {"random": "Random", "churn_risk": "Churn-risk targeting", "uplift_greedy": "Uplift (greedy ROI)",
          "uplift_optimal": "Uplift + MILP optimiser"}
SEG_COLORS = {"Persuadable": "#188038", "Sure Thing": "#1a73e8", "Lost Cause": "#9aa0a6",
              "Sleeping Dog": "#d93025", "Not Eligible": "#dadce0"}
OFFER_COLORS = {"support_bundle": "#1a73e8", "contract_incentive": "#188038", "autopay": "#e8710a"}


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / name, dpi=140)
    plt.close(fig)


def _md_table(df: pd.DataFrame, floatfmt="{:,.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v)
                                     else ("" if (isinstance(v, float) and pd.isna(v)) else str(v)) for v in r) + " |")
    return "\n".join(out)


def build_all():
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    churn = db.latest_run("churn_lgbm")
    up = {k: db.latest_run(f"uplift_{k}") for k in config.OFFER_IDS}
    diag = db.latest_run("causal_diagnostics")
    cc = db.latest_run("crosscheck")
    cmp_ = db.read_df("SELECT * FROM strategy_comparison ORDER BY budget, strategy")
    cmp_["budget"] = cmp_["budget"].astype(float)
    ab = db.read_df("SELECT * FROM ab_experiments ORDER BY experiment_id")
    seg = db.read_df("SELECT segment, count(*)::int n, avg(p_churn) avg_p_churn, avg(best_uplift) avg_best_uplift, "
                     "sum(best_net) total_best_net FROM model_scores WHERE split='test' GROUP BY segment ORDER BY n DESC")
    prop = db.read_df("SELECT offer_id, treated, propensity FROM offer_scores")

    # ---- tables saved as CSV
    db.read_df("SELECT * FROM model_scores ORDER BY customer_id").to_csv(config.TABLES_DIR / "customer_scores.csv", index=False)
    db.read_df("SELECT * FROM offer_scores ORDER BY customer_id, offer_id").to_csv(config.TABLES_DIR / "offer_scores.csv", index=False)
    cmp_.drop(columns=["id", "created_at"]).to_csv(config.TABLES_DIR / "strategy_comparison.csv", index=False)
    ab.drop(columns=["created_at"]).to_csv(config.TABLES_DIR / "ab_experiments.csv", index=False)
    seg.to_csv(config.TABLES_DIR / "segments_test.csv", index=False)
    ate = pd.DataFrame([{"offer_id": k, "observed_treatment": v["observed_treatment"], "n": v["n"],
                         "treated_share": v["n_treated"] / v["n"], "naive_effect": v["naive_effect"],
                         "naive_ci_low": v["naive_ci"][0], "naive_ci_high": v["naive_ci"][1],
                         "ipw_effect": v["ipw_effect"], "dr_effect": v["dr_effect"], "dr_ci_low": v["dr_ci"][0],
                         "dr_ci_high": v["dr_ci"][1], "share_outside_support": v["overlap"]["share_outside_support"]}
                        for k, v in diag.items()])
    ate.to_csv(config.TABLES_DIR / "causal_effects.csv", index=False)
    upl = pd.DataFrame([{"offer_id": k, "selected_learner": m["selected_learner"], "validated": m["validated"],
                         "cv_qini_selected": m["cv_qini"][m["selected_learner"]],
                         **{f"heldout_qini_{n}": m["test"][n]["qini_coefficient"] for n in m["test"]},
                         "heldout_qini_churn_risk_ranking": m["test"][m["selected_learner"]]["churn_risk_qini_coefficient"],
                         "top20_estimated_uplift": m["test"][m["selected_learner"]]["top20_estimated_uplift"],
                         "overall_estimated_uplift": m["test"][m["selected_learner"]]["overall_estimated_uplift"]}
                        for k, m in up.items()])
    upl.to_csv(config.TABLES_DIR / "uplift_validation.csv", index=False)
    rows = []
    for k, m in up.items():
        for d in m["test"][m["selected_learner"]]["deciles"]:
            rows.append({"offer_id": k, **d})
    pd.DataFrame(rows).to_csv(config.TABLES_DIR / "uplift_quintiles_heldout.csv", index=False)

    # ---- figures
    fig, ax = plt.subplots(figsize=(5.5, 4))
    c = churn["pr_curve"]
    ax.plot(c["recall"], c["precision"], color="#1a73e8", lw=2, label=f"LightGBM (PR-AUC {churn['pr_auc']:.3f})")
    ax.axhline(churn["test_prevalence"], ls="--", color="#9aa0a6", label=f"Prevalence ({churn['test_prevalence']:.2f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Churn model: precision-recall (held-out)")
    ax.legend(); _save(fig, "pr_curve.png")

    for k, m in up.items():
        t = m["test"][m["selected_learner"]]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.plot(t["qini_curve"]["x"], t["qini_curve"]["q"], color="#188038", lw=2,
                label=f"{m['selected_learner']} uplift (Qini {t['qini_coefficient']:.4f})")
        ax.plot(t["churn_risk_curve"]["x"], t["churn_risk_curve"]["q"], color="#e8710a", lw=2,
                label=f"churn-risk ranking (Qini {t['churn_risk_qini_coefficient']:.4f})")
        ax.plot(t["random_curve"]["x"], t["random_curve"]["q"], "--", color="#9aa0a6", label="random")
        ax.set(xlabel="Fraction of customers targeted", ylabel="Est. incremental customers retained (DR)",
               title=f"{config.OFFERS[k].name}" + ("" if m["validated"] else "  [NOT VALIDATED]"))
        ax.legend(fontsize=8); _save(fig, f"qini_{k}.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(seg["segment"], seg["n"], color=[SEG_COLORS.get(s, "#555") for s in seg["segment"]])
    ax.set(ylabel="Customers (test split)", title="Customer segments"); plt.setp(ax.get_xticklabels(), rotation=15)
    _save(fig, "segments.png")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for s, g in cmp_.groupby("strategy"):
        g = g.sort_values("budget")
        ax.plot(g["budget"], g["dr_net"], marker="o", color=COLORS[s], label=LABELS[s], lw=2)
        ax.fill_between(g["budget"], g["dr_net_ci_low"], g["dr_net_ci_high"], color=COLORS[s], alpha=0.12)
    ax.axhline(0, color="black", lw=0.7)
    ax.set(xlabel="Campaign budget", ylabel="Estimated net value (held-out, doubly robust)",
           title="Net value vs budget by strategy (95% bootstrap band)")
    ax.legend(fontsize=8); _save(fig, "budget_curve.png")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, r in ab.iterrows():
        yerr = [[r.incremental_net_revenue - r.incremental_net_revenue_ci_low],
                [r.incremental_net_revenue_ci_high - r.incremental_net_revenue]]
        ax.bar(i, r.incremental_net_revenue, color=COLORS.get(r.strategy, "#555"), yerr=yerr, capsize=5)
    ax.set_xticks(range(len(ab)), [LABELS.get(s, s) for s in ab.strategy], rotation=15, fontsize=8)
    ax.axhline(0, color="black", lw=0.7)
    ax.set(ylabel="Incremental net revenue (95% CI)", title="A/B digital-twin simulation")
    _save(fig, "ab_results.png")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (k, v) in enumerate(diag.items()):
        for off, key, col, lab in ((-0.12, "naive", "#9aa0a6", "naive difference"), (0.12, "dr", "#188038", "adjusted (doubly robust)")):
            lo, hi = v[f"{key}_ci"]; m = v[f"{key}_effect"]
            ax.errorbar(m, i + off, xerr=[[m - lo], [hi - m]], fmt="o", color=col, capsize=4, label=lab if i == 0 else None)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(range(len(diag)), list(diag)); ax.invert_yaxis()
    ax.set(xlabel="Change in churn probability (negative = protective)", title="Naive vs adjusted treatment effects")
    ax.legend(fontsize=8, loc="lower right"); _save(fig, "causal_effects.png")

    fig, axes = plt.subplots(1, len(config.OFFER_IDS), figsize=(10, 3.2), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), config.OFFER_IDS):
        s = prop[prop.offer_id == k]
        for tv, col, lab in ((True, "#188038", "treated"), (False, "#e8710a", "untreated")):
            ax.hist(s[s.treated == tv].propensity, bins=25, range=(0, 1), alpha=0.6, color=col, label=lab)
        for x in config.PROPENSITY_CLIP: ax.axvline(x, color="black", ls=":", lw=1)
        ax.set(title=k, xlabel="propensity e(x)")
    np.atleast_1d(axes)[0].legend(fontsize=8); _save(fig, "overlap.png")

    if cc and cc.get("rows"):
        df = pd.DataFrame(cc["rows"])
        piv = df.pivot(index="implementation", columns="offer_id", values="qini_coefficient")
        fig, ax = plt.subplots(figsize=(8, 4.2)); piv.plot.barh(ax=ax, color=[OFFER_COLORS[c] for c in piv.columns])
        ax.axvline(0, color="black", lw=0.7)
        ax.set(xlabel="Held-out doubly-robust Qini coefficient", title="Cross-check: our learners vs EconML / CausalML")
        _save(fig, "crosscheck.png")

    # ---- metrics.json + RESULTS.md
    at = cmp_[cmp_.budget == float(config.DEFAULT_BUDGET)]
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps({
        "churn_model": {k: v for k, v in churn.items() if k != "pr_curve"},
        "causal_effects": diag,
        "uplift": {k: {kk: vv for kk, vv in m.items() if kk != "test"} | {
            n: {a: b for a, b in t.items() if not a.endswith("curve")} for n, t in m["test"].items()} for k, m in up.items()},
        "crosscheck": cc, "strategy_comparison_default_budget": at.drop(columns=["id", "created_at"]).to_dict("records"),
        "ab_experiments": ab.drop(columns=["created_at"]).to_dict("records"), "segments_test": seg.to_dict("records"),
    }, indent=2, default=str))
    write_results_md(churn, diag, upl, cc, cmp_, ab, seg, ate)


def write_results_md(churn, diag, upl, cc, cmp_, ab, seg, ate):
    b = float(config.DEFAULT_BUDGET)
    at = cmp_[cmp_.budget == b].copy()
    at["strategy"] = at["strategy"].map(LABELS)
    ate_md = ate[["offer_id", "observed_treatment", "n", "treated_share", "naive_effect", "dr_effect", "dr_ci_low",
                  "dr_ci_high", "share_outside_support"]].copy()
    ate_md["verdict"] = np.where(ate_md.dr_ci_high < 0, "real protective effect",
                                 np.where(ate_md.dr_ci_low > 0, "harmful", "no reliable effect"))
    ate_md.loc[ate_md.share_outside_support > 0.25, "verdict"] += " (weak overlap)"
    md = f"""# ChurnShield results

_Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · seed {config.SEED} · dataset `{config.DATA_RAW.name}`
(7,043 real customers; **no synthetic data is used in modelling**)._

## 1. Churn prediction (LightGBM, held-out 20% test split)
| Metric | Value |
|---|---|
| **PR-AUC** | **{churn['pr_auc']:.3f}** (prevalence baseline {churn['test_prevalence']:.3f}, logistic regression {churn['baseline_logreg_pr_auc']:.3f}) |
| ROC-AUC | {churn['roc_auc']:.3f} |
| Precision / recall / lift in top 20% | {churn['precision_at_20pct']:.1%} / {churn['recall_at_20pct']:.1%} / {churn['lift_at_20pct']:.2f}x |
| Brier score / log-loss | {churn['brier']:.3f} / {churn['log_loss']:.3f} |

## 2. Do the offers work? Real-data causal effects (all customers, cross-fitted)
Offers are mapped to real states already present in the data; the effect compares customers in that state with
comparable customers who are not (observational, adjusted for all other covariates).

{_md_table(ate_md)}

*Effect = change in churn probability (negative = protective). "naive" is the raw difference in churn rates; the
gap between naive and doubly-robust shows how much of the apparent benefit was confounding.*

## 3. Uplift models (T-Learner / X-Learner on LightGBM, plus doubly-robust learner)
Evaluated on held-out customers with doubly-robust Qini scores (a model is **validated** only if its ranking beats
chance in cross-validation AND on the held-out set; unvalidated offers are never recommended).

{_md_table(upl.round(4))}

## 4. Cross-check against EconML and CausalML
{('Versions: ' + json.dumps(cc['versions']) + '  ·  status: ' + json.dumps(cc['status'])) if cc else 'not run'}

{_md_table(pd.DataFrame(cc['rows'])[['offer_id','implementation','qini_coefficient','top20_estimated_uplift','spearman_vs_ours_x','spearman_vs_ours_t']].round(4)) if cc else ''}

## 5. Budget-constrained targeting at budget {b:,.0f} (held-out customers, doubly-robust off-policy estimate)
{_md_table(at[['strategy','n_targeted','dr_cost','dr_net','dr_net_ci_low','dr_net_ci_high','dr_roi','dr_incremental_retained']].round(2), "{:,.2f}")}

## 6. A/B experiment framework (digital-twin simulation, {int(ab['n_sims'].dropna().max()) if len(ab) else 0} replications)
Simulated from effects estimated on the real data (not hand-set); it tests the experiment *design*. Run
`python -m churnshield.pipeline analyze-experiment results.csv` on real campaign data when available.

{_md_table(ab[['strategy','n_targeted','churn_rate_treatment','churn_rate_control','p_value','incremental_net_revenue','incremental_net_revenue_ci_low','incremental_net_revenue_ci_high','sim_mean_net_revenue','sim_sd_net_revenue','sim_prob_positive_revenue','empirical_power']].round(3)) if len(ab) else ''}

## 7. Customer segments (test split)
{_md_table(seg.round(3))}

## Limitations (read before presenting)
* Effects are **observational**: valid only if the covariates capture everything that drives both the offer-state and
  churn. They are not a substitute for a randomised pilot.
* Offers are proxies for real states (Tech Support, 1/2-year contract, autopay); the dataset contains no discount
  or campaign data. Costs/margins are assumptions in `config.py`. Full take-up of an offer is assumed.
* Offers are only scored where comparable treated and untreated customers exist (propensity within
  {config.PROPENSITY_CLIP}); other customers are "Not Eligible" for that offer.
* The A/B stage is a simulation unless fed real experiment data.

Figures: `reports/figures/` · tables: `reports/tables/` · tests: `reports/TEST_REPORT.md`
"""
    (config.REPORTS_DIR / "RESULTS.md").write_text(md)


def write_test_report(pytest_output: str, returncode: int, seconds: float):
    cases, total_cov = [], None
    xml = config.REPORTS_DIR / "test_results.xml"
    if xml.exists():
        for tc in ET.parse(xml).getroot().iter("testcase"):
            status = "failed" if tc.find("failure") is not None or tc.find("error") is not None else (
                "skipped" if tc.find("skipped") is not None else "passed")
            cases.append((tc.get("classname", "").split(".")[-1], tc.get("name"), status, float(tc.get("time", 0))))
    cov = config.REPORTS_DIR / "coverage.xml"
    if cov.exists():
        total_cov = float(ET.parse(cov).getroot().get("line-rate", 0)) * 100
    n = len(cases); passed = sum(c[2] == "passed" for c in cases); failed = sum(c[2] == "failed" for c in cases)
    skipped = sum(c[2] == "skipped" for c in cases)
    lines = [f"# Test report", "",
             f"_Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}_", "",
             f"**Result: {'PASSED' if returncode == 0 else 'FAILED'}** - {passed} passed, {failed} failed, {skipped} skipped "
             f"({n} tests, {seconds:.1f}s)" + (f", line coverage {total_cov:.0f}%" if total_cov is not None else ""), "",
             "Unit tests use small *synthetic* arrays with a known ground truth purely to verify the algorithms "
             "(e.g. that doubly-robust estimators recover a planted effect under confounding). "
             "No synthetic data enters the modelling pipeline.", "",
             "| Test file | Test | Status | Time (s) |", "|---|---|---|---|"]
    lines += [f"| {c[0]} | `{c[1]}` | {c[2]} | {c[3]:.2f} |" for c in cases]
    m = re.search(r"TOTAL\s+\d+\s+\d+\s+(\d+)%", pytest_output)
    lines += ["", "<details><summary>Raw pytest output</summary>", "", "```", pytest_output.strip()[-4000:], "```", "</details>"]
    (config.REPORTS_DIR / "TEST_REPORT.md").write_text("\n".join(lines))

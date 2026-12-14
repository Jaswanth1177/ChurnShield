"""End-to-end pipeline CLI. Every run saves its results to ./reports (figures, tables, RESULTS.md, ...).

    python -m churnshield.pipeline run-all             # everything: raw CSV -> models -> reports -> tests
    python -m churnshield.pipeline <step> [options]    # or one step at a time

Steps: init-db, load-data, causal-diagnostics, train-churn, train-uplift, crosscheck, score, optimize,
       abtest, report, test-report, analyze-experiment <csv>
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import (abtest, causal, churn_model, config, crosscheck, data_prep, db, optimizer, repository,
               treatments, uplift)
from .scoring import Scorer

log = logging.getLogger("churnshield.pipeline")


# ------------------------------------------------------------------------------------- helpers
def _offer_frame(cust: pd.DataFrame, X: pd.DataFrame, offer_id: str):
    """Population rows, offer-specific covariates, treatment indicator and outcome for one offer."""
    pop = treatments.population_mask(cust, offer_id).to_numpy()
    d = cust[pop]
    Xs = X.loc[pop, treatments.feature_columns(X.columns, offer_id)]
    t = treatments.treated_mask(d, offer_id).astype(int).to_numpy()
    return d, Xs, t, d["churn"].to_numpy()


# ------------------------------------------------------------------------------------------ steps
def step_init_db(reset: bool = False):
    db.init_schema(reset=reset)


def step_load_data():
    raw = data_prep.load_raw()
    df = data_prep.add_split(data_prep.clean(raw))
    db.truncate(["customers", "offers"])
    db.write_df(df[data_prep.CUSTOMER_COLUMNS + ["churn", "split"]], "customers")
    db.write_df(pd.DataFrame([vars(o) for o in config.OFFERS.values()])[
        ["offer_id", "name", "description", "observed_treatment", "fixed_cost", "discount_pct",
         "discount_months", "requires_internet"]], "offers")
    log.info("Loaded %d REAL customers (%.1f%% churn, %d train / %d test) from %s", len(df), 100 * df.churn.mean(),
             (df.split == "train").sum(), (df.split == "test").sum(), config.DATA_RAW.name)


def step_causal_diagnostics():
    """Descriptive causal diagnostics on all real customers: naive vs adjusted effects and overlap."""
    cust = db.load_customers()
    X = data_prep.build_features(cust)
    out = {}
    for k in config.OFFER_IDS:
        d, Xs, t, y = _offer_frame(cust, X, k)
        e, m0, m1 = causal.cross_fit(Xs, y, t)
        raw = causal.Nuisance().fit(Xs, y, t).propensity(Xs, clip=False)
        out[k] = {**causal.ate_summary(y, t, e, m0, m1), "overlap": causal.overlap_summary(raw),
                  "observed_treatment": config.OFFERS[k].observed_treatment}
        a = out[k]
        log.info("Causal[%s] n=%d treated=%.0f%% | effect on churn: naive %+.3f -> doubly-robust %+.3f  (95%% CI %+.3f..%+.3f) | outside support %.0f%%",
                 k, a["n"], 100 * a["n_treated"] / a["n"], a["naive_effect"], a["dr_effect"], a["dr_ci"][0],
                 a["dr_ci"][1], 100 * a["overlap"]["share_outside_support"])
    db.log_run("causal", "causal_diagnostics", out)


def step_train_churn():
    cust = db.load_customers()
    X = data_prep.build_features(cust)
    tr, te = (cust.split == "train").to_numpy(), (cust.split == "test").to_numpy()
    model, metrics = churn_model.train(X[tr], cust.churn.to_numpy()[tr], X[te], cust.churn.to_numpy()[te])
    churn_model.save(model, list(X.columns), metrics)
    db.log_run("churn", "churn_lgbm", metrics)
    log.info("Churn model  PR-AUC=%.3f (LogReg %.3f, prevalence %.3f)  ROC-AUC=%.3f  lift@20%%=%.2f",
             metrics["pr_auc"], metrics["baseline_logreg_pr_auc"], metrics["test_prevalence"],
             metrics["roc_auc"], metrics["lift_at_20pct"])


def step_train_uplift():
    cust = db.load_customers()
    X = data_prep.build_features(cust)
    cb = churn_model.load()
    p_churn = pd.Series(cb["model"].predict_proba(X[cb["features"]])[:, 1], index=cust.index)
    db.truncate(["causal_eval"])

    for k in config.OFFER_IDS:
        d, Xs, t, y = _offer_frame(cust, X, k)
        tr, te = (d["split"] == "train").to_numpy(), (d["split"] == "test").to_numpy()
        nuis = causal.Nuisance(config.SEED).fit(Xs[tr], y[tr], t[tr])        # nuisances from TRAIN only
        cv = uplift.cv_select(Xs[tr], y[tr], t[tr])
        chosen = max(cv, key=cv.get)
        results, models = {}, {}
        for name, cls in uplift.LEARNERS.items():
            models[name] = cls(config.SEED).fit(Xs[tr], y[tr], t[tr])
            results[name] = uplift.evaluate(models[name], Xs[te], y[te], t[te], nuis,
                                            churn_prob=p_churn[d.index[te]].to_numpy())
        sel = results[chosen]
        # validation gate: an offer is only recommended if its uplift ranking beats chance in BOTH
        # cross-validation (train) and held-out evaluation (test)
        validated = bool(cv[chosen] > 0 and sel["qini_coefficient"] > 0)
        uplift.save({"model": models[chosen], "features": list(Xs.columns), "nuisance": nuis,
                     "learner": chosen, "validated": validated}, k)

        # held-out doubly-robust signals for policy evaluation and the A/B twin
        e, m0, m1 = nuis.predict(Xs[te])
        phi = causal.dr_retention_effect(y[te], t[te], e, m0, m1)
        ce = pd.DataFrame({"customer_id": d["customer_id"].to_numpy()[te], "offer_id": k,
                           "treated": t[te].astype(bool), "propensity": e, "mu0": m0, "phi_retention": phi,
                           "twin_uplift": models["dr_learner"].predict(Xs[te])})
        db.write_df(ce, "causal_eval")
        db.log_run("uplift", f"uplift_{k}", {
            "offer": k, "observed_treatment": config.OFFERS[k].observed_treatment, "selected_learner": chosen,
            "validated": validated, "cv_qini": cv, "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "n_treated_train": int(t[tr].sum()), "test": results})
        log.info("Uplift[%s] selected=%s validated=%s | held-out DR-Qini: T=%.4f X=%.4f DR=%.4f churn-risk=%.4f | top-20%% est. uplift %.3f vs overall %.3f",
                 k, chosen, validated, results["t_learner"]["qini_coefficient"], results["x_learner"]["qini_coefficient"],
                 results["dr_learner"]["qini_coefficient"], sel["churn_risk_qini_coefficient"],
                 sel["top20_estimated_uplift"], sel["overall_estimated_uplift"])


def step_crosscheck():
    cust = db.load_customers()
    X = data_prep.build_features(cust)
    rows, status = [], {}
    for k in config.OFFER_IDS:
        d, Xs, t, y = _offer_frame(cust, X, k)
        tr, te = (d["split"] == "train").to_numpy(), (d["split"] == "test").to_numpy()
        nuis = uplift.load(k)["nuisance"]
        r, status[k] = crosscheck.crosscheck_offer(k, Xs[tr], y[tr], t[tr], Xs[te], y[te], t[te], nuis)
        rows += r
    df = pd.DataFrame(rows)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLES_DIR / "crosscheck_econml_causalml.csv", index=False)
    db.log_run("crosscheck", "crosscheck", {"versions": crosscheck._lib_versions(), "status": status,
                                            "rows": df.round(5).to_dict("records")})
    log.info("Cross-check (EconML %s, CausalML %s):\n%s", crosscheck._lib_versions()["econml"],
             crosscheck._lib_versions()["causalml"],
             df.pivot(index="implementation", columns="offer_id", values="qini_coefficient").round(4).to_string())


def step_score():
    cust = db.load_customers()
    sc, long = Scorer().score(cust)
    sc["split"] = cust["split"].to_numpy()
    db.truncate(["model_scores", "offer_scores"])
    db.write_df(sc[["customer_id", "split", "p_churn", "n_eligible", "best_offer", "best_uplift", "best_net", "segment"]],
                "model_scores")
    db.write_df(long[["customer_id", "offer_id", "treated", "propensity", "has_support", "validated", "eligible",
                      "uplift", "est_gain", "est_cost", "est_net"]], "offer_scores")
    log.info("Scored %d customers. Test-split segments: %s", len(sc), sc[sc.split == "test"].segment.value_counts().to_dict())


def _persist_run(strategy: str, budget: float, plan: pd.DataFrame, est: dict, max_customers=None, min_roi=0.0,
                 split: str = "test") -> int:
    from sqlalchemy import text
    with db.get_engine().begin() as conn:
        run_id = conn.execute(text(
            """INSERT INTO optimization_runs (strategy, split, budget, max_customers, min_roi, n_targeted,
                   est_cost, est_gain, est_net, est_roi)
               VALUES (:s, :sp, :b, :mc, :mr, :n, :c, :g, :net, :roi) RETURNING run_id"""),
            {"s": strategy, "sp": split, "b": budget, "mc": max_customers, "mr": min_roi, "n": est["n_targeted"],
             "c": est["est_cost"], "g": est["est_gain"], "net": est["est_net"], "roi": est["est_roi"]}).scalar_one()
    if not plan.empty:
        out = plan[["customer_id", "offer_id", "uplift", "est_gain", "est_cost", "est_net"]].copy()
        out.insert(0, "run_id", run_id)
        db.write_df(out, "optimization_assignments")
    return int(run_id)


def step_optimize(budget: float = config.DEFAULT_BUDGET):
    cands = repository.load_candidates("test")
    ce = repository.load_causal_eval()
    if cands.empty:
        log.warning("No eligible offers on the test split - nothing to optimise"); return
    full_cost = float(optimizer.optimize_offers(cands, 1e12)["est_cost"].sum())
    budgets = sorted({float(round(f * full_cost, -2)) for f in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0)} | {float(budget)})
    log.info("Unconstrained optimum would spend %.0f; sweeping budgets %s", full_cost, budgets)
    db.truncate(["strategy_comparison", "optimization_runs"])
    rows = []
    for b in budgets:
        for s in optimizer.STRATEGIES:
            plan = optimizer.select(s, cands, b)
            est = optimizer.summarize(plan)
            rows.append({"strategy": s, "budget": b, "n_targeted": est["n_targeted"], "est_cost": est["est_cost"],
                         "est_net": est["est_net"], **optimizer.evaluate_plan_dr(plan, ce)})
            if b == float(budget):
                _persist_run(s, b, plan, est)
                config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
                plan.to_csv(config.TABLES_DIR / f"plan_{s}_budget_{int(b)}.csv", index=False)
    cmp_ = pd.DataFrame(rows)
    db.write_df(cmp_, "strategy_comparison")
    head = cmp_[cmp_.budget == float(budget)].set_index("strategy")[
        ["n_targeted", "dr_cost", "dr_net", "dr_net_ci_low", "dr_net_ci_high", "dr_roi"]]
    log.info("At budget %.0f (held-out doubly-robust estimates):\n%s", budget, head.round(2).to_string())


AB_COLUMNS = {"source", "seed", "n_targeted", "n_treatment", "n_control", "churn_rate_treatment", "churn_rate_control",
              "abs_churn_reduction", "p_value", "incremental_net_revenue", "incremental_net_revenue_ci_low",
              "incremental_net_revenue_ci_high", "projected_rollout_net_revenue", "campaign_cost", "roi",
              "empirical_power", "n_sims", "sim_mean_net_revenue", "sim_sd_net_revenue", "sim_prob_positive_revenue"}


def step_abtest(budget: float = config.DEFAULT_BUDGET, n_sims: int = 300):
    cands, ce = repository.load_candidates("test"), repository.load_causal_eval()
    db.truncate(["ab_experiments"])
    rows = []
    for s in optimizer.STRATEGIES:
        plan = optimizer.select(s, cands, budget)
        if plan.empty:
            continue
        res = abtest.run_experiment(plan, ce, seed=config.SEED, n_sims=n_sims)
        rows.append({"strategy": s, "budget": budget, **{k: v for k, v in res.items() if k in AB_COLUMNS}})
        log.info("A/B[twin] %-15s n=%4d churn %.3f vs %.3f (p=%.4f) net %+9.0f [%+.0f, %+.0f] | %d sims: mean %+.0f sd %.0f P(>0)=%.2f power=%.2f",
                 s, res["n_targeted"], res["churn_rate_treatment"], res["churn_rate_control"], res["p_value"],
                 res["incremental_net_revenue"], res["incremental_net_revenue_ci_low"], res["incremental_net_revenue_ci_high"],
                 res["n_sims"], res["sim_mean_net_revenue"], res["sim_sd_net_revenue"], res["sim_prob_positive_revenue"],
                 res["empirical_power"])
    db.write_df(pd.DataFrame(rows), "ab_experiments")


def step_analyze_experiment(path: str):
    res = pd.read_csv(path)
    out = abtest.analyze_experiment(res, db.load_customers())
    print(json.dumps(out, indent=2))
    row = {"strategy": "real_experiment", "budget": None, **{k: v for k, v in out.items() if k in AB_COLUMNS}}
    db.write_df(pd.DataFrame([row]), "ab_experiments")


def step_report():
    from . import reporting
    reporting.build_all()


def step_test_report():
    """Run the test-suite and save JUnit XML, coverage and a Markdown summary into ./reports."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pytest", "-q", f"--junitxml={config.REPORTS_DIR / 'test_results.xml'}",
           "--cov=churnshield", "--cov-report=term", f"--cov-report=xml:{config.REPORTS_DIR / 'coverage.xml'}"]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=config.ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if "unrecognized arguments: --cov" in out:               # pytest-cov not installed: run without coverage
        proc = subprocess.run(cmd[:4], cwd=config.ROOT, capture_output=True, text=True); out = proc.stdout + proc.stderr
    from . import reporting
    reporting.write_test_report(out, proc.returncode, time.time() - t0)
    (config.REPORTS_DIR / "test_output.txt").write_text(out)
    log.info("Tests %s (see reports/TEST_REPORT.md)", "PASSED" if proc.returncode == 0 else "FAILED")
    return proc.returncode


STEPS = ["init-db", "load-data", "causal-diagnostics", "train-churn", "train-uplift", "crosscheck", "score",
         "optimize", "abtest", "report", "test-report"]


def run_all(reset: bool = True, budget: float = config.DEFAULT_BUDGET, run_tests: bool = True):
    t0 = time.time()
    step_init_db(reset=reset)
    step_load_data()
    step_causal_diagnostics()
    step_train_churn()
    step_train_uplift()
    step_crosscheck()
    step_score()
    step_optimize(budget)
    step_abtest(budget)
    step_report()
    code = step_test_report() if run_tests else 0
    (config.REPORTS_DIR / "run_info.json").write_text(json.dumps({
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - t0, 1),
        "seed": config.SEED, "budget": budget, "python": platform.python_version(), "dataset": config.DATA_RAW.name,
        "libraries": {m: __import__(m).__version__ for m in ("pandas", "numpy", "sklearn", "lightgbm", "pulp")},
        "crosscheck_libraries": crosscheck._lib_versions(), "tests_passed": code == 0}, indent=2))
    log.info("Pipeline finished in %.1fs. Results saved to %s", time.time() - t0, config.REPORTS_DIR)
    return code


def main(argv=None):
    ap = argparse.ArgumentParser(prog="churnshield.pipeline")
    ap.add_argument("step", choices=["run-all", "analyze-experiment", *STEPS])
    ap.add_argument("path", nargs="?", help="CSV for analyze-experiment (customer_id, group, churned, offer_id)")
    ap.add_argument("--reset", action="store_true", help="drop and recreate all tables first")
    ap.add_argument("--budget", type=float, default=config.DEFAULT_BUDGET)
    ap.add_argument("--n-sims", type=int, default=300)
    ap.add_argument("--skip-tests", action="store_true", help="run-all: do not run the test-suite at the end")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if a.step == "run-all":
        sys.exit(run_all(True, a.budget, not a.skip_tests))
    if a.step == "analyze-experiment":
        if not a.path: ap.error("analyze-experiment needs a CSV path")
        return step_analyze_experiment(a.path)
    {"init-db": lambda: step_init_db(a.reset), "load-data": step_load_data,
     "causal-diagnostics": step_causal_diagnostics, "train-churn": step_train_churn,
     "train-uplift": step_train_uplift, "crosscheck": step_crosscheck, "score": step_score,
     "optimize": lambda: step_optimize(a.budget), "abtest": lambda: step_abtest(a.budget, a.n_sims),
     "report": step_report, "test-report": lambda: sys.exit(step_test_report())}[a.step]()


if __name__ == "__main__":
    main()

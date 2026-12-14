"""ChurnShield decisioning API (FastAPI).

Run:  uvicorn churnshield.api.main:app --reload        Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .. import abtest, config, data_prep, db, optimizer, repository
from ..pipeline import AB_COLUMNS, _persist_run
from ..scoring import Scorer
from .schemas import AnalyzeRequest, CustomerIn, Decision, ExperimentRequest, OptimizeRequest

log = logging.getLogger("churnshield.api")

app = FastAPI(
    title="ChurnShield API", version="2.0.0",
    description=("Retention decisioning built on the real IBM Telco data: churn risk, per-offer uplift "
                 "(observational causal estimates), budget-constrained offer assignment and A/B analysis."),
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@lru_cache(maxsize=1)
def get_scorer() -> Scorer:
    try:
        return Scorer()
    except FileNotFoundError as e:  # pragma: no cover
        raise HTTPException(503, "Models not found - run `python -m churnshield.pipeline run-all` first") from e


def _reason(in_pop, treated, has_support, validated, eligible) -> str:
    if not in_pop: return "not applicable (customer has no internet service)"
    if treated: return "customer already has this service/state"
    if not has_support: return "no comparable customers in the data (positivity); effect cannot be estimated"
    if not validated: return "offer failed validation (no reliable effect on held-out data)"
    return "eligible" if eligible else "not eligible"


def _decision(cust: dict, offers: pd.DataFrame) -> Decision:
    by_offer = {r["offer_id"]: r for r in offers.to_dict("records")}
    items = []
    for k, o in config.OFFERS.items():
        r = by_offer.get(k)
        if r is None:
            items.append(dict(offer_id=k, name=o.name, eligible=False, reason=_reason(False, False, False, False, False)))
            continue
        el = bool(r["eligible"])
        items.append(dict(offer_id=k, name=o.name, eligible=el,
                          reason=_reason(True, bool(r["treated"]), bool(r["has_support"]), bool(r["validated"]), el),
                          uplift=None if pd.isna(r["uplift"]) else float(r["uplift"]),
                          est_gain=None if not el or pd.isna(r["est_gain"]) else float(r["est_gain"]),
                          est_cost=None if not el or pd.isna(r["est_cost"]) else float(r["est_cost"]),
                          est_net=None if not el or pd.isna(r["est_net"]) else float(r["est_net"])))
    best = config.OFFERS.get(cust["best_offer"])
    if best is not None:
        rec = (f"Offer '{best.name}': expected churn reduction {cust['best_uplift']:.1%}, "
               f"expected net value {cust['best_net']:.0f}.")
    else:
        rec = {"Sleeping Dog": "Do not contact: available offers are predicted to increase churn.",
               "Lost Cause": "Do not spend budget: high risk but unresponsive to the available offers.",
               "Sure Thing": "No offer needed: likely to stay without an incentive.",
               "Not Eligible": "No applicable offer: the customer already has the services we could offer, or the "
                               "data cannot support an estimate."}.get(cust["segment"], "No offer has positive expected value.")
    return Decision(customer_id=cust.get("customer_id"), p_churn=float(cust["p_churn"]), segment=cust["segment"],
                    n_eligible=int(cust["n_eligible"]), best_offer=cust["best_offer"],
                    best_uplift=float(cust["best_uplift"]), best_net=float(cust["best_net"]),
                    offers=items, recommendation=rec)


def _candidates(split: str) -> pd.DataFrame:
    c = repository.load_candidates(split)
    if c.empty:
        raise HTTPException(503, "No eligible offers in the database - run the pipeline first")
    return c


# ------------------------------------------------------------------------------------------- meta
@app.get("/health", tags=["meta"])
def health():
    ok_db = db.db_available()
    models = (config.MODELS_DIR / "churn_lgbm.joblib").exists()
    return {"status": "ok" if ok_db and models else "degraded", "database": ok_db, "models_loaded": models}


@app.get("/offers", tags=["meta"])
def offers():
    return [vars(o) for o in config.OFFERS.values()]


@app.get("/metrics", tags=["meta"])
def metrics():
    """Latest churn / causal / uplift / cross-check metrics (incl. PR and Qini curves)."""
    names = ["churn_lgbm", "causal_diagnostics", "crosscheck", *[f"uplift_{k}" for k in config.OFFER_IDS]]
    out = {n: db.latest_run(n) for n in names}
    if out["churn_lgbm"] is None:
        raise HTTPException(404, "No model runs recorded - run the pipeline first")
    return out


@app.get("/summary", tags=["meta"])
def summary(split: str = Query("test", pattern="^(test|train|all)$")):
    where = "" if split == "all" else "WHERE s.split = :split"
    seg = db.read_df(f"""SELECT segment, count(*)::int AS customers, avg(p_churn) AS avg_p_churn,
                                avg(best_uplift) AS avg_best_uplift, sum(best_net) AS total_best_net
                         FROM model_scores s {where} GROUP BY segment ORDER BY customers DESC""", {"split": split})
    tot = db.read_df(f"""SELECT count(*)::int AS customers, avg(c.churn)::float AS churn_rate,
                                avg(c.monthly_charges::float) AS avg_monthly_charges
                         FROM model_scores s JOIN customers c USING (customer_id) {where}""", {"split": split})
    return {"split": split, **tot.iloc[0].to_dict(), "segments": seg.to_dict("records")}


# ------------------------------------------------------------------------------------- customers
@app.get("/customers", tags=["customers"])
def list_customers(segment: str | None = None, best_offer: str | None = None,
                   split: str = Query("test", pattern="^(test|train|all)$"),
                   limit: int = Query(50, ge=1, le=1000), offset: int = Query(0, ge=0)):
    clauses, params = [], {"limit": limit, "offset": offset}
    if split != "all":
        clauses.append("s.split = :split"); params["split"] = split
    if segment:
        clauses.append("s.segment = :segment"); params["segment"] = segment
    if best_offer:
        clauses.append("s.best_offer = :best_offer"); params["best_offer"] = best_offer
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    df = db.read_df(f"""SELECT s.customer_id, s.split, s.segment, s.p_churn, s.best_offer, s.best_uplift, s.best_net,
                               c.contract, c.internet_service, c.tenure, c.monthly_charges::float AS monthly_charges
                        FROM model_scores s JOIN customers c USING (customer_id) {where}
                        ORDER BY s.best_net DESC, s.customer_id LIMIT :limit OFFSET :offset""", params)
    return df.astype(object).where(df.notna(), None).to_dict("records")


@app.get("/customers/{customer_id}", tags=["customers"])
def get_customer(customer_id: str):
    c = db.read_df("SELECT * FROM customers WHERE customer_id = :id", {"id": customer_id})
    s = db.read_df("SELECT * FROM model_scores WHERE customer_id = :id", {"id": customer_id})
    if c.empty or s.empty:
        raise HTTPException(404, f"Customer {customer_id} not found")
    o = db.read_df("SELECT * FROM offer_scores WHERE customer_id = :id", {"id": customer_id})
    profile = c.iloc[0].to_dict()
    profile["monthly_charges"], profile["total_charges"] = float(profile["monthly_charges"]), float(profile["total_charges"])
    return {"profile": profile, "decision": _decision(s.iloc[0].to_dict(), o).model_dump()}


@app.post("/score", response_model=Decision, tags=["decisioning"])
def score(customer: CustomerIn):
    """Score a single (possibly new) customer in real time with the persisted models."""
    df = data_prep.normalize_payload(pd.DataFrame([customer.model_dump()]))
    cust, long = get_scorer().score(df)
    return _decision(cust.iloc[0].to_dict(), long)


# ------------------------------------------------------------------------------- optimisation
@app.post("/optimize", tags=["decisioning"])
def optimize(req: OptimizeRequest):
    """Assign retention offers under a budget (and optional contact cap / ROI floor)."""
    cands = _candidates(req.split)
    ce = repository.load_causal_eval()
    plan = optimizer.select(req.strategy, cands, req.budget, req.max_customers, req.min_roi)
    est = optimizer.summarize(plan)
    resp: dict = {"strategy": req.strategy, "budget": req.budget, "split": req.split, "estimated": est,
                  "offer_mix": plan["offer_id"].value_counts().to_dict() if not plan.empty else {}}
    if req.evaluate:
        resp["dr_evaluation"] = optimizer.evaluate_plan_dr(plan, ce)
    if req.compare:
        comp = []
        for s in optimizer.STRATEGIES:
            p = plan if s == req.strategy else optimizer.select(s, cands, req.budget, req.max_customers, req.min_roi)
            comp.append({"strategy": s, **optimizer.summarize(p), **(optimizer.evaluate_plan_dr(p, ce) if req.evaluate else {})})
        resp["comparison"] = comp
    if req.persist:
        resp["run_id"] = _persist_run(req.strategy, req.budget, plan, est, req.max_customers, req.min_roi, req.split)
    cols = ["customer_id", "offer_id", "uplift", "p_churn", "monthly_charges", "est_gain", "est_cost", "est_net", "est_roi"]
    resp["assignments"] = (plan.sort_values("est_net", ascending=False)[cols].head(req.max_rows).to_dict("records")
                           if not plan.empty else [])
    resp["assignments_truncated"] = len(plan) > req.max_rows
    return resp


@app.get("/optimize/runs", tags=["decisioning"])
def optimization_runs(limit: int = Query(20, ge=1, le=200)):
    df = db.read_df("SELECT * FROM optimization_runs ORDER BY run_id DESC LIMIT :l", {"l": limit})
    return df.astype(object).where(df.notna(), None).to_dict("records")


@app.get("/optimize/runs/{run_id}/assignments", tags=["decisioning"])
def optimization_assignments(run_id: int):
    df = db.read_df("SELECT * FROM optimization_assignments WHERE run_id = :r ORDER BY est_net DESC", {"r": run_id})
    if df.empty:
        raise HTTPException(404, f"No assignments for run {run_id}")
    return df.to_dict("records")


@app.get("/strategy-comparison", tags=["decisioning"])
def strategy_comparison():
    df = db.read_df("SELECT * FROM strategy_comparison ORDER BY budget, strategy")
    df["budget"] = df["budget"].astype(float)
    df = df.drop(columns=["created_at"])
    return df.astype(object).where(df.notna(), None).to_dict("records")


# ------------------------------------------------------------------------------- experimentation
def _persist_experiment(res: dict, strategy: str, budget):
    row = {"strategy": strategy, "budget": budget, **{k: v for k, v in res.items() if k in AB_COLUMNS}}
    db.write_df(pd.DataFrame([row]), "ab_experiments")


@app.post("/experiments/simulate", tags=["experiments"])
def simulate_experiment(req: ExperimentRequest):
    """Simulate an A/B campaign (digital twin built from real-data effect estimates)."""
    plan = optimizer.select(req.strategy, _candidates("test"), req.budget)
    if plan.empty:
        raise HTTPException(422, "The strategy selects no customers at this budget")
    res = abtest.run_experiment(plan, repository.load_causal_eval(), seed=req.seed, n_sims=req.n_sims)
    if req.persist:
        _persist_experiment(res, req.strategy, req.budget)
    return {"strategy": req.strategy, "budget": req.budget, **res}


@app.post("/experiments/analyze", tags=["experiments"])
def analyze_real_experiment(req: AnalyzeRequest):
    """Analyse REAL campaign results (treatment vs holdout): z-test, bootstrap CI on incremental net revenue."""
    df = pd.DataFrame([r.model_dump() for r in req.rows])
    try:
        res = abtest.analyze_experiment(df, db.load_customers())
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if req.persist:
        _persist_experiment(res, "real_experiment", None)
    return res


@app.get("/experiments", tags=["experiments"])
def experiments(limit: int = Query(50, ge=1, le=500)):
    df = db.read_df("SELECT * FROM ab_experiments ORDER BY experiment_id DESC LIMIT :l", {"l": limit})
    df["budget"] = df["budget"].astype(float)
    df = df.drop(columns=["created_at"])
    return df.astype(object).where(df.notna(), None).to_dict("records")


@app.get("/experiments/sample-size", tags=["experiments"])
def sample_size(p_control: float = Query(..., gt=0, lt=1), p_treatment: float = Query(..., gt=0, lt=1),
                alpha: float = Query(0.05, gt=0, lt=1), power: float = Query(0.8, gt=0, lt=1)):
    if p_control == p_treatment:
        raise HTTPException(422, "p_control and p_treatment must differ")
    return {"n_per_arm": abtest.required_sample_size(p_control, p_treatment, alpha, power), "alpha": alpha, "power": power}

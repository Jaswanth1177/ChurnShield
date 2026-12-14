"""API integration tests. Skipped unless PostgreSQL is reachable and the pipeline has been run."""
import pytest

from churnshield import config, db

pytestmark = pytest.mark.skipif(
    not (db.db_available() and (config.MODELS_DIR / "churn_lgbm.joblib").exists()),
    reason="needs PostgreSQL + trained models (run `python -m churnshield.pipeline run-all`)")

PAYLOAD = {"gender": "Female", "senior_citizen": 0, "partner": "No", "dependents": "No", "tenure": 5,
           "phone_service": "Yes", "multiple_lines": "No", "internet_service": "Fiber optic",
           "online_security": "No", "online_backup": "No", "device_protection": "No", "tech_support": "No",
           "streaming_tv": "Yes", "streaming_movies": "No", "contract": "Month-to-month",
           "paperless_billing": "Yes", "payment_method": "Electronic check", "monthly_charges": 84.5}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from churnshield.api.main import app
    return TestClient(app)


def test_health_and_offers(client):
    assert client.get("/health").json()["status"] == "ok"
    assert {o["offer_id"] for o in client.get("/offers").json()} == set(config.OFFERS)


def test_score_valid_and_invalid(client):
    r = client.post("/score", json=PAYLOAD)
    assert r.status_code == 200
    b = r.json()
    assert 0 <= b["p_churn"] <= 1 and b["segment"] in config.SEGMENTS and len(b["offers"]) == 3
    assert client.post("/score", json={**PAYLOAD, "contract": "Weekly"}).status_code == 422


def test_eligibility_rules(client):
    def offers(p): return {o["offer_id"]: o for o in client.post("/score", json=p).json()["offers"]}
    o = offers({**PAYLOAD, "tech_support": "Yes"})
    assert not o["support_bundle"]["eligible"] and "already" in o["support_bundle"]["reason"]
    o = offers({**PAYLOAD, "contract": "Two year"})
    assert not o["contract_incentive"]["eligible"]
    no_net = {**PAYLOAD, "internet_service": "No", **{k: "No internet service" for k in (
        "online_security", "online_backup", "device_protection", "tech_support", "streaming_tv", "streaming_movies")}}
    o = offers(no_net)
    assert not o["support_bundle"]["eligible"] and "no internet" in o["support_bundle"]["reason"]


def test_optimize_respects_budget_and_reports_dr_evaluation(client):
    r = client.post("/optimize", json={"budget": 10000, "max_rows": 5}).json()
    assert r["estimated"]["est_cost"] <= 10000 + 1e-6 and "dr_net_ci_low" in r["dr_evaluation"]
    comp = {c["strategy"]: c["dr_net"] for c in r["comparison"]}
    assert comp["uplift_optimal"] > comp["churn_risk"]                  # cost-aware uplift beats risk-only targeting


def test_optimize_contact_cap_and_roi_floor(client):
    r = client.post("/optimize", json={"budget": 50000, "max_customers": 25, "min_roi": 1.0, "compare": False}).json()
    assert r["estimated"]["n_targeted"] <= 25 and all(a["est_roi"] >= 1.0 for a in r["assignments"])


def test_customer_lookup(client):
    assert client.get("/customers/does-not-exist").status_code == 404
    rows = client.get("/customers", params={"segment": "Persuadable", "limit": 3}).json()
    assert len(rows) == 3
    d = client.get(f"/customers/{rows[0]['customer_id']}").json()["decision"]
    assert d["segment"] == "Persuadable" and d["best_offer"] in config.OFFERS


def test_experiment_endpoints(client):
    r = client.post("/experiments/simulate", json={"strategy": "uplift_optimal", "budget": 8000, "n_sims": 30})
    assert r.status_code == 200 and r.json()["n_treatment"] > 0 and r.json()["source"] == "twin_simulation"
    ids = [c["customer_id"] for c in client.get("/customers", params={"limit": 200}).json()]
    rows = [{"customer_id": i, "group": "treatment" if n % 2 else "control", "churned": n % 3 == 0 and 1 or 0,
             "offer_id": "autopay" if n % 2 else None} for n, i in enumerate(ids)]
    a = client.post("/experiments/analyze", json={"rows": rows})
    assert a.status_code == 200 and a.json()["source"] == "real_experiment"
    assert client.post("/experiments/analyze", json={"rows": rows[:5]}).status_code == 422
    assert client.get("/experiments/sample-size", params={"p_control": .25, "p_treatment": .2}).json()["n_per_arm"] > 500


def test_pipeline_saved_its_results():
    for f in ("RESULTS.md", "metrics.json", "figures/budget_curve.png", "figures/causal_effects.png",
              "tables/customer_scores.csv", "tables/crosscheck_econml_causalml.csv"):
        assert (config.REPORTS_DIR / f).exists(), f

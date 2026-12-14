import numpy as np
import pandas as pd
import pytest

from churnshield import abtest, config, economics, optimizer
from churnshield.scoring import assign_segment


def test_economics_discount_cost_scales_with_stay_probability():
    o = config.OFFERS["contract_incentive"]
    assert economics.offer_cost(o, 100, 0.9) > economics.offer_cost(o, 100, 0.1) > o.fixed_cost - 1e-9
    gain, cost, net = economics.offer_economics(o, 100.0, 0.5, 0.2)
    assert gain == pytest.approx(0.2 * 100 * config.HORIZON_MONTHS * config.GROSS_MARGIN)
    assert net == pytest.approx(gain - cost)


def cands(n=80, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for k in rng.choice(config.OFFER_IDS, 2, replace=False):
            mc, p, u = rng.uniform(20, 110), rng.uniform(0.05, 0.8), rng.uniform(-0.05, 0.35)
            g, c, net = economics.offer_economics(config.OFFERS[k], mc, p, u)
            rows.append(dict(customer_id=f"C{i}", offer_id=k, uplift=u, p_churn=p, monthly_charges=mc,
                             est_gain=float(g), est_cost=float(c), est_net=float(net), est_roi=float(net / c)))
    return pd.DataFrame(rows)


def test_optimizer_respects_constraints_and_dominates_greedy_on_its_objective():
    c = cands()
    for budget in (200, 600, 2000):
        plan = optimizer.optimize_offers(c, budget, max_customers=20, min_roi=0.2)
        assert plan["est_cost"].sum() <= budget + 1e-6 and plan["customer_id"].is_unique and len(plan) <= 20
        assert (plan["est_roi"] >= 0.2).all() and (plan["est_net"] > 0).all()
        greedy = optimizer.select("uplift_greedy", c, budget, 20, 0.2)
        assert plan["est_net"].sum() >= greedy["est_net"].sum() - 1e-6


@pytest.mark.parametrize("strategy", optimizer.STRATEGIES)
def test_all_strategies_stay_within_budget(strategy):
    plan = optimizer.select(strategy, cands(), 500)
    assert plan["est_cost"].sum() <= 500 + 1e-6 and plan["customer_id"].is_unique
    if strategy == "churn_risk":
        assert set(plan.offer_id) <= {config.DEFAULT_OFFER}


def test_optimizer_empty_without_budget():
    assert optimizer.optimize_offers(cands(), 0).empty


def test_dr_policy_evaluation_matches_planted_effects():
    plan = pd.DataFrame({"customer_id": ["a", "b"], "offer_id": "autopay", "monthly_charges": [100.0, 50.0],
                         "est_cost": [10.0, 5.0]})
    ce = pd.DataFrame({"customer_id": ["a", "b"], "offer_id": "autopay", "phi_retention": [0.2, 0.1]})
    r = optimizer.evaluate_plan_dr(plan, ce, n_boot=50)
    value = lambda mc: mc * config.HORIZON_MONTHS * config.GROSS_MARGIN
    assert r["dr_gain"] == pytest.approx(0.2 * value(100) + 0.1 * value(50))
    assert r["dr_net"] == pytest.approx(r["dr_gain"] - 15) and r["dr_incremental_retained"] == pytest.approx(0.3)
    assert optimizer.evaluate_plan_dr(plan.iloc[0:0], ce)["dr_net"] == 0


def twin(n=800, p0=0.5, uplift=0.25):
    ids = [f"C{i}" for i in range(n)]
    plan = pd.DataFrame({"customer_id": ids, "offer_id": "support_bundle", "monthly_charges": 80.0})
    ce = pd.DataFrame({"customer_id": ids, "offer_id": "support_bundle", "mu0": p0, "twin_uplift": uplift})
    return plan, ce


def test_twin_simulation_power_and_null():
    plan, ce = twin()
    res = abtest.run_experiment(plan, ce, seed=3, n_sims=60)
    assert res["n_treatment"] + res["n_control"] == 800
    assert res["empirical_power"] > 0.95 and res["abs_churn_reduction"] > 0.1
    assert res["incremental_net_revenue_ci_low"] < res["incremental_net_revenue"] < res["incremental_net_revenue_ci_high"]
    null = abtest.run_experiment(plan, twin(uplift=0.0)[1], seed=3, n_sims=200)
    assert null["empirical_power"] < 0.15                          # ~ type-I error rate


def test_analyze_real_experiment_and_validation():
    rng = np.random.default_rng(5); n = 1000
    cust = pd.DataFrame({"customer_id": [f"C{i}" for i in range(n)], "monthly_charges": 70.0})
    grp = np.where(rng.random(n) < 0.5, "treatment", "control")
    churned = (rng.random(n) < np.where(grp == "treatment", 0.15, 0.30)).astype(int)
    res = pd.DataFrame({"customer_id": cust.customer_id, "group": grp, "churned": churned,
                        "offer_id": np.where(grp == "treatment", "autopay", None)})
    out = abtest.analyze_experiment(res, cust)
    assert out["source"] == "real_experiment" and out["p_value"] < 0.001 and out["abs_churn_reduction"] > 0.08
    with pytest.raises(ValueError):
        abtest.analyze_experiment(res.assign(group="x"), cust)
    with pytest.raises(ValueError):
        abtest.analyze_experiment(res[res.group == "treatment"], cust)
    with pytest.raises(ValueError):
        abtest.analyze_experiment(res.assign(customer_id="nope"), cust)


def test_sample_size_matches_textbook():
    assert abtest.required_sample_size(0.25, 0.20) == pytest.approx(1094, abs=5)


def test_segments_including_not_eligible():
    seg = assign_segment([0.6, 0.05, 0.5, 0.1, 0.9], [0.2, 0.0, 0.01, -0.05, 0.3], [True, True, True, True, False])
    assert list(seg) == ["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog", "Not Eligible"]

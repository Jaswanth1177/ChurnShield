"""Algorithm tests on small SYNTHETIC arrays with a known planted effect (unit-test fixtures only;
no synthetic data is used anywhere in the modelling pipeline)."""
import numpy as np
import pandas as pd
import pytest

from churnshield import causal, uplift


def confounded(n=6000, seed=0, heterogeneous=False):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    e = 1 / (1 + np.exp(-1.5 * X.a))                          # treatment depends on a
    t = (rng.random(n) < e).astype(int)
    base = 1 / (1 + np.exp(-(-0.5 + 1.2 * X.a)))              # churn also depends on a -> confounding
    tau = -0.25 * (X.b > 0) if heterogeneous else np.full(n, -0.15)
    y = (rng.random(n) < np.clip(base + t * tau, 0.01, 0.99)).astype(int)
    return X, y, t, tau


def test_doubly_robust_removes_confounding_bias():
    X, y, t, tau = confounded()
    e, m0, m1 = causal.cross_fit(X, y, t)
    s = causal.ate_summary(y, t, e, m0, m1)
    assert abs(s["naive_effect"] - (-0.15)) > 0.05            # naive comparison is biased by confounding
    assert abs(s["dr_effect"] - (-0.15)) < 0.03               # DR recovers the planted effect
    assert s["dr_ci"][0] < -0.15 < s["dr_ci"][1] or abs(s["dr_effect"] + 0.15) < 0.02


def test_dr_scores_are_unbiased_for_cate():
    X, y, t, tau = confounded(heterogeneous=True, n=8000)
    e, m0, m1 = causal.cross_fit(X, y, t)
    phi = causal.dr_churn_effect(y, t, e, m0, m1)
    assert phi[X.b > 0].mean() < phi[X.b <= 0].mean() - 0.15


@pytest.mark.parametrize("name", ["t_learner", "x_learner", "dr_learner"])
def test_learners_recover_heterogeneity_under_confounding(name):
    X, y, t, _ = confounded(heterogeneous=True, n=8000)
    m = uplift.LEARNERS[name](0).fit(X, y, t)
    pred = m.predict(X)
    assert pred[X.b > 0].mean() > pred[X.b <= 0].mean() + 0.08      # uplift positive where the offer helps


def test_dr_qini_prefers_informative_scores_and_cv_select_runs():
    X, y, t, _ = confounded(heterogeneous=True, n=6000)
    nuis = causal.Nuisance(0).fit(X.iloc[:4000], y[:4000], t[:4000])
    e, m0, m1 = nuis.predict(X.iloc[4000:])
    phi = causal.dr_retention_effect(y[4000:], t[4000:], e, m0, m1)
    good, bad = causal.dr_qini_coefficient(phi, X.b.iloc[4000:]), causal.dr_qini_coefficient(phi, -X.b.iloc[4000:])
    assert good > 0 > bad
    scores = uplift.cv_select(X, y, t, folds=3, repeats=1)
    assert set(scores) == set(uplift.SELECTABLE) and all(np.isfinite(list(scores.values())))


def test_overlap_summary_flags_extreme_propensities():
    s = causal.overlap_summary(np.r_[np.full(50, 0.01), np.full(50, 0.5), np.full(50, 0.99)])
    assert s["share_outside_support"] == pytest.approx(2 / 3)


def test_dr_bins_are_monotone_for_good_scores():
    rng = np.random.default_rng(1)
    score = rng.random(3000); phi = score + rng.normal(0, 0.3, 3000)
    bins = causal.dr_bins(phi, score, 5)
    est = [b["estimated_uplift"] for b in bins]
    assert est == sorted(est, reverse=True)

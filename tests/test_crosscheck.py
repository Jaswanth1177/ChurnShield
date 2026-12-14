"""Cross-check against EconML / CausalML on a real offer (skipped if the libraries are missing)."""
import numpy as np
import pytest

pytest.importorskip("econml"); pytest.importorskip("causalml")

from churnshield import causal, crosscheck, data_prep, treatments


def test_independent_implementations_agree_on_real_data():
    df = data_prep.add_split(data_prep.clean(data_prep.load_raw()))
    X = data_prep.build_features(df)
    k = "support_bundle"
    pop = treatments.population_mask(df, k).to_numpy(); d = df[pop]
    Xs = X.loc[pop, treatments.feature_columns(X.columns, k)]
    t = treatments.treated_mask(d, k).astype(int).to_numpy(); y = d.churn.to_numpy()
    tr, te = (d.split == "train").to_numpy(), (d.split == "test").to_numpy()
    nuis = causal.Nuisance(0).fit(Xs[tr], y[tr], t[tr])
    rows, status = crosscheck.crosscheck_offer(k, Xs[tr], y[tr], t[tr], Xs[te], y[te], t[te], nuis, seed=0)
    assert status == {"econml": "ok", "causalml": "ok"}
    got = {r["implementation"]: r for r in rows}
    assert {"ours_x_learner", "econml_x_learner", "causalml_x_learner", "econml_dr_learner"} <= set(got)
    # same method, same base learners -> near-identical rankings
    assert got["causalml_x_learner"]["spearman_vs_ours_x"] > 0.95
    assert got["causalml_t_learner"]["spearman_vs_ours_t"] > 0.95
    assert got["econml_dr_learner"]["spearman_vs_ours_x"] > 0.4

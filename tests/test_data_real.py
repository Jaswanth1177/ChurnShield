"""Tests that pin the pipeline to the REAL supplied dataset (no synthetic data)."""
import pandas as pd
import pytest

from churnshield import config, data_prep, treatments


@pytest.fixture(scope="module")
def df():
    return data_prep.clean(data_prep.load_raw())


def test_dataset_is_the_ibm_telco_file(df):
    assert df.shape[0] == 7043 and int(df.churn.sum()) == 1869
    assert df.customer_id.is_unique
    assert (df.loc[df.tenure == 0, "total_charges"] == 0).all()          # 11 blank TotalCharges fixed


@pytest.mark.parametrize("offer,n_pop,n_treated", [
    ("support_bundle", 5517, 2044), ("contract_incentive", 7043, 3168), ("autopay", 7043, 3066)])
def test_treatments_map_to_real_columns(df, offer, n_pop, n_treated):
    pop, tr = treatments.population_mask(df, offer), treatments.treated_mask(df, offer)
    assert int(pop.sum()) == n_pop and int((tr & pop).sum()) == n_treated


def test_treatment_defining_features_are_excluded_from_covariates(df):
    X = data_prep.build_features(df)
    assert "tech_support" not in treatments.feature_columns(X.columns, "support_bundle")
    assert not any(c.startswith("contract__") for c in treatments.feature_columns(X.columns, "contract_incentive"))
    ap = treatments.feature_columns(X.columns, "autopay")
    assert "autopay" not in ap and not any(c.startswith("payment_method__") for c in ap)


def test_split_is_stratified_and_stable(df):
    a, b = data_prep.add_split(df), data_prep.add_split(df)
    assert (a.split == b.split).all()
    rates = a.groupby("split").churn.mean()
    assert abs(rates["train"] - rates["test"]) < 0.01 and (a.split == "test").mean() == pytest.approx(0.2, abs=0.01)


def test_features_are_deterministic_and_numeric(df):
    X1, X2 = data_prep.build_features(df), data_prep.build_features(df.iloc[:5])
    assert list(X1.columns) == list(X2.columns)
    assert X1.dtypes.eq(float).all() and not X1.isna().any().any()


def test_clean_rejects_unknown_category(df):
    raw = data_prep.load_raw().head(20).copy(); raw.loc[0, "Contract"] = "Weekly"
    with pytest.raises(ValueError):
        data_prep.clean(raw)


def test_offer_catalogue_is_complete():
    assert set(config.OFFERS) == {"support_bundle", "contract_incentive", "autopay"}
    assert config.DEFAULT_OFFER in config.OFFERS

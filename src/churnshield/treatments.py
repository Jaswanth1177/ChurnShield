"""Maps each retention offer to a REAL, observed treatment in the Telco data.

For offer k we compare customers who are already in the treated state (e.g. have Tech Support) with
comparable customers who are not, adjusting for covariates. The offer is then applied to customers who
are currently *untreated*. This is observational causal inference (no randomisation): effects are only
trustworthy to the extent that the covariates capture everything that drives both the treatment and churn.
"""
from __future__ import annotations

import pandas as pd

from . import config


def population_mask(df: pd.DataFrame, offer_id: str) -> pd.Series:
    """Customers on whom the effect of the offer can be learned (and to whom it could apply)."""
    if config.OFFERS[offer_id].requires_internet:
        return df["internet_service"] != "No"
    return pd.Series(True, index=df.index)


def treated_mask(df: pd.DataFrame, offer_id: str) -> pd.Series:
    """Customers already in the treated state (real column values)."""
    if offer_id == "support_bundle":
        return df["tech_support"] == "Yes"
    if offer_id == "contract_incentive":
        return df["contract"] != "Month-to-month"
    if offer_id == "autopay":
        return df["payment_method"].str.contains("automatic")
    raise KeyError(offer_id)


def excluded_features(columns, offer_id: str) -> list[str]:
    """Features that define (or mechanically encode) the treatment must not be used as covariates."""
    cols = list(columns)
    if offer_id == "support_bundle":
        drop = ["tech_support", "num_addons", "charge_per_addon"]
    elif offer_id == "contract_incentive":
        drop = [c for c in cols if c.startswith("contract__")]
    elif offer_id == "autopay":
        drop = ["autopay"] + [c for c in cols if c.startswith("payment_method__")]
    else:
        raise KeyError(offer_id)
    return [c for c in drop if c in cols]


def feature_columns(columns, offer_id: str) -> list[str]:
    ex = set(excluded_features(columns, offer_id))
    return [c for c in columns if c not in ex]

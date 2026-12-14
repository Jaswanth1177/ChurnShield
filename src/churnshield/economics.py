"""Unit economics shared by the optimiser, the scorer and the A/B simulator.

Definitions (all in currency units, over the planning horizon):
  value_i        = monthly_charges_i * HORIZON_MONTHS * GROSS_MARGIN     (margin from keeping customer i)
  uplift_ik      = P(churn | no offer) - P(churn | offer k)              (positive = offer helps)
  gain_ik        = uplift_ik * value_i                                    (expected margin saved)
  cost_ik        = fixed_k + P(stay | offer k) * discount_pct_k * monthly_charges_i * discount_months_k
  net_ik         = gain_ik - cost_ik
  roi_ik         = net_ik / cost_ik

Note that discount cost is paid by every customer who stays - including "sure things" who would
have stayed anyway. This is exactly the leakage that uplift targeting is designed to avoid.
"""
from __future__ import annotations

import numpy as np

from . import config
from .config import Offer


def customer_value(monthly_charges):
    return np.asarray(monthly_charges, dtype=float) * config.HORIZON_MONTHS * config.GROSS_MARGIN


def p_stay_treated(p_churn, uplift):
    return np.clip(1.0 - (np.asarray(p_churn, dtype=float) - np.asarray(uplift, dtype=float)), 0.0, 1.0)


def offer_cost(offer: Offer, monthly_charges, p_stay_if_treated):
    mc = np.asarray(monthly_charges, dtype=float)
    return offer.fixed_cost + np.asarray(p_stay_if_treated) * offer.discount_pct * mc * offer.discount_months


def offer_economics(offer: Offer, monthly_charges, p_churn, uplift):
    """Return (gain, cost, net) arrays for giving `offer` to each customer."""
    gain = np.asarray(uplift, dtype=float) * customer_value(monthly_charges)
    cost = offer_cost(offer, monthly_charges, p_stay_treated(p_churn, uplift))
    return gain, cost, gain - cost

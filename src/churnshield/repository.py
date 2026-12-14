"""Shared DB reads used by the pipeline, the API and the scripts."""
from __future__ import annotations

import pandas as pd

from . import db


def load_candidates(split: str = "test") -> pd.DataFrame:
    """Eligible (customer, offer) pairs with model estimates; deterministic order."""
    where = "" if split == "all" else "AND s.split = :split"
    df = db.read_df(
        f"""SELECT o.customer_id, o.offer_id, o.uplift, o.est_gain, o.est_cost, o.est_net, s.p_churn,
                   c.monthly_charges::float AS monthly_charges
            FROM offer_scores o
            JOIN model_scores s USING (customer_id) JOIN customers c USING (customer_id)
            WHERE o.eligible {where} ORDER BY o.customer_id, o.offer_id""", {"split": split})
    df["est_roi"] = df["est_net"] / df["est_cost"]
    return df


def load_causal_eval() -> pd.DataFrame:
    return db.read_df("SELECT * FROM causal_eval ORDER BY customer_id, offer_id")

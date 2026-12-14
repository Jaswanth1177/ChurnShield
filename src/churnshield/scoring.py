"""Turns raw customer rows into churn risk, per-offer uplift/economics, best offer and segment."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import churn_model, config, economics, treatments, uplift
from .data_prep import build_features


def assign_segment(p_churn, max_uplift, any_eligible) -> np.ndarray:
    p, u, ok = np.asarray(p_churn), np.asarray(max_uplift), np.asarray(any_eligible)
    seg = np.select(
        [u < config.SLEEPING_DOG_MAX_UPLIFT, u >= config.PERSUADABLE_MIN_UPLIFT, p >= config.LOST_CAUSE_MIN_RISK],
        ["Sleeping Dog", "Persuadable", "Lost Cause"], default="Sure Thing")
    return np.where(ok, seg, "Not Eligible")


class Scorer:
    """Loads the persisted churn + per-offer uplift bundles once and scores any customer frame."""

    def __init__(self):
        self.churn = churn_model.load()
        self.bundles = {k: uplift.load(k) for k in config.OFFER_IDS}

    def score(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (customer-level scores, long customer x offer table)."""
        df = df.reset_index(drop=True)
        X = build_features(df)
        ids = df["customer_id"].to_numpy() if "customer_id" in df else np.full(len(df), None, dtype=object)
        p = self.churn["model"].predict_proba(X[self.churn["features"]])[:, 1]
        mc = df["monthly_charges"].to_numpy(float)
        lo, hi = config.PROPENSITY_CLIP

        longs, net_cols, up_cols, el_cols = [], [], [], []
        for k, offer in config.OFFERS.items():
            b = self.bundles[k]
            pop = treatments.population_mask(df, k).to_numpy()
            treated = treatments.treated_mask(df, k).to_numpy()
            Xk = X[b["features"]]
            e_raw = b["nuisance"].propensity(Xk, clip=False)
            support = (e_raw >= lo) & (e_raw <= hi)
            u = b["model"].predict(Xk)
            eligible = pop & ~treated & support & bool(b["validated"])
            gain, cost, net = economics.offer_economics(offer, mc, p, u)
            longs.append(pd.DataFrame({
                "customer_id": ids, "offer_id": k, "treated": treated, "propensity": e_raw,
                "has_support": support, "validated": bool(b["validated"]), "eligible": eligible,
                "uplift": u, "est_gain": gain, "est_cost": cost, "est_net": net})[pop])
            net_cols.append(np.where(eligible, net, -np.inf)); up_cols.append(np.where(eligible, u, -np.inf))
            el_cols.append(eligible)

        net_m, up_m, el_m = np.column_stack(net_cols), np.column_stack(up_cols), np.column_stack(el_cols)
        any_el = el_m.any(axis=1)
        best_idx = net_m.argmax(axis=1)
        best_net = net_m[np.arange(len(df)), best_idx]
        has_best = any_el & (best_net > 0)
        offer_ids = np.array(config.OFFER_IDS)
        cust = pd.DataFrame({
            "customer_id": ids, "p_churn": p, "n_eligible": el_m.sum(axis=1),
            "best_offer": np.where(has_best, offer_ids[best_idx], "none"),
            "best_uplift": np.where(has_best, np.where(np.isfinite(up_m[np.arange(len(df)), best_idx]),
                                                      up_m[np.arange(len(df)), best_idx], 0.0), 0.0),
            "best_net": np.where(has_best, best_net, 0.0),
            "segment": assign_segment(p, np.where(any_el, up_m.max(axis=1), 0.0), any_el),
        })
        long = pd.concat(longs, ignore_index=True)
        long.loc[~long["eligible"], ["est_gain", "est_cost", "est_net"]] = np.nan
        return cust, long

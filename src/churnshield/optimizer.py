"""Budget-constrained offer assignment (PuLP / CBC) plus baseline targeting policies.

    maximise   sum_ik  net_ik * x_ik
    subject to sum_ik  cost_ik * x_ik <= budget
               sum_k   x_ik           <= 1      for every customer i
               sum_ik  x_ik           <= max_customers                (optional)
               x_ik = 0 unless net_ik > 0 and net_ik / cost_ik >= min_roi

Candidates are ELIGIBLE (customer, offer) pairs only: the customer is not already in the treated state,
comparable customers exist (positivity) and the offer passed validation. Policies are evaluated off-policy
on held-out customers with doubly-robust scores - no simulated outcomes are used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pulp

from . import config, economics

STRATEGIES = ["random", "churn_risk", "uplift_greedy", "uplift_optimal"]


def optimize_offers(cands: pd.DataFrame, budget: float, max_customers: int | None = None,
                    min_roi: float = 0.0) -> pd.DataFrame:
    c = cands[(cands["est_net"] > 0) & (cands["est_roi"] >= min_roi)].reset_index(drop=True)
    if c.empty or budget <= 0:
        return c.iloc[0:0]
    prob = pulp.LpProblem("churnshield_offer_assignment", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_{i}", cat=pulp.LpBinary) for i in range(len(c))]
    prob += pulp.lpSum(float(n) * v for n, v in zip(c["est_net"], x))
    prob += pulp.lpSum(float(k) * v for k, v in zip(c["est_cost"], x)) <= float(budget), "budget"
    for _, idx in c.groupby("customer_id").indices.items():
        if len(idx) > 1:
            prob += pulp.lpSum(x[i] for i in idx) <= 1
    if max_customers is not None:
        prob += pulp.lpSum(x) <= int(max_customers), "contact_cap"
    status = prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=60, gapRel=1e-4))
    if pulp.LpStatus[status] not in ("Optimal", "Not Solved"):
        raise RuntimeError(f"Optimiser failed: {pulp.LpStatus[status]}")
    chosen = [i for i, v in enumerate(x) if (v.value() or 0) > 0.5]
    return c.iloc[chosen].reset_index(drop=True)


def _fill_budget(ordered: pd.DataFrame, budget: float, max_customers: int | None) -> pd.DataFrame:
    spent, seen, keep = 0.0, set(), []
    for i, row in enumerate(ordered.itertuples(index=False)):
        if row.customer_id in seen or spent + row.est_cost > budget:
            continue
        if max_customers is not None and len(keep) >= max_customers:
            break
        keep.append(i); seen.add(row.customer_id); spent += row.est_cost
    return ordered.iloc[keep].reset_index(drop=True)


def select(strategy: str, cands: pd.DataFrame, budget: float, max_customers: int | None = None,
           min_roi: float = 0.0, seed: int = config.SEED) -> pd.DataFrame:
    if strategy == "uplift_optimal":
        return optimize_offers(cands, budget, max_customers, min_roi)
    if strategy == "uplift_greedy":
        c = cands[(cands["est_net"] > 0) & (cands["est_roi"] >= min_roi)]
        return _fill_budget(c.sort_values(["est_roi", "customer_id"], ascending=[False, True]), budget, max_customers)
    if strategy == "churn_risk":    # the "standard churn model" play: default offer to the likeliest churners
        c = cands[cands["offer_id"] == config.DEFAULT_OFFER].sort_values(["p_churn", "customer_id"], ascending=[False, True])
        return _fill_budget(c, budget, max_customers)
    if strategy == "random":
        return _fill_budget(cands.sample(frac=1.0, random_state=seed), budget, max_customers)
    raise ValueError(f"Unknown strategy {strategy!r}; choose from {STRATEGIES}")


def summarize(plan: pd.DataFrame) -> dict:
    cost, gain = float(plan["est_cost"].sum()), float(plan["est_gain"].sum())
    return {"n_targeted": int(len(plan)), "est_cost": cost, "est_gain": gain, "est_net": gain - cost,
            "est_roi": (gain - cost) / cost if cost > 0 else None}


def evaluate_plan_dr(plan: pd.DataFrame, causal_eval: pd.DataFrame, n_boot: int = 500, seed: int = config.SEED) -> dict:
    """Off-policy value of a plan on held-out customers using doubly-robust retention effects.

    gain = sum_i phi_i * value_i (phi_i: cross-fitted DR retention effect), cost = model-estimated cost.
    Valid under unconfoundedness because the plan depends only on features / train-fitted models.
    """
    empty = {"dr_cost": 0.0, "dr_gain": 0.0, "dr_net": 0.0, "dr_net_ci_low": 0.0, "dr_net_ci_high": 0.0,
             "dr_roi": None, "dr_incremental_retained": 0.0}
    if plan.empty:
        return empty
    m = plan[["customer_id", "offer_id", "monthly_charges", "est_cost"]].merge(
        causal_eval[["customer_id", "offer_id", "phi_retention"]], on=["customer_id", "offer_id"], how="left")
    m = m.dropna(subset=["phi_retention"])
    if m.empty:
        return empty
    gain_i = m["phi_retention"].to_numpy() * economics.customer_value(m["monthly_charges"])
    net_i = gain_i - m["est_cost"].to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(net_i, (n_boot, len(net_i))).sum(axis=1)
    cost = float(m["est_cost"].sum())
    return {"dr_cost": cost, "dr_gain": float(gain_i.sum()), "dr_net": float(net_i.sum()),
            "dr_net_ci_low": float(np.percentile(boots, 2.5)), "dr_net_ci_high": float(np.percentile(boots, 97.5)),
            "dr_roi": float(net_i.sum() / cost) if cost > 0 else None,
            "dr_incremental_retained": float(m["phi_retention"].sum())}

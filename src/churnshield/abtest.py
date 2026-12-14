"""A/B experimentation framework.

Two modes share one analysis engine:

1. ``analyze_experiment``  - analyse a REAL campaign (customers randomised to offer vs holdout):
   churn rates, two-proportion z-test, bootstrap CI on incremental net revenue.
2. ``run_experiment``      - SIMULATE a campaign (milestone 5: "simulate campaign experimentation") with a
   *digital twin* built from effects estimated on the real data: holdout churns with mu0(x); treated
   customers churn with mu0(x) - uplift(x), where uplift comes from an independent doubly-robust learner.
   The twin tests the *experiment design* (sample size, power, noise in the revenue estimate); it cannot
   prove that the estimated effects are real - only a real randomised pilot can.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from . import config, economics


def _offer_params(offer_ids: pd.Series):
    fixed = offer_ids.map({o: v.fixed_cost for o, v in config.OFFERS.items()}).fillna(0.0).to_numpy(float)
    disc = offer_ids.map({o: v.discount_pct * v.discount_months for o, v in config.OFFERS.items()}).fillna(0.0).to_numpy(float)
    return fixed, disc


def _analyse(treated: np.ndarray, churn: np.ndarray, mc: np.ndarray, offer_ids: pd.Series,
             rng: np.random.Generator, n_boot: int = 500) -> dict:
    """Shared analysis of one experiment (real or simulated)."""
    fixed, disc = _offer_params(offer_ids)
    retained = ~churn
    cost = np.where(treated, fixed + retained * disc * mc, 0.0)
    revenue = retained * economics.customer_value(mc) - cost

    nt, nc = int(treated.sum()), int((~treated).sum())
    ct, cc = churn[treated].sum(), churn[~treated].sum()
    rt, rc = ct / nt, cc / nc
    pooled = (ct + cc) / (nt + nc)
    se = math.sqrt(max(pooled * (1 - pooled) * (1 / nt + 1 / nc), 1e-12))
    p_value = float(2 * (1 - stats.norm.cdf(abs((rc - rt) / se))))
    diff = revenue[treated].mean() - revenue[~treated].mean()
    res = {
        "n_targeted": nt + nc, "n_treatment": nt, "n_control": nc,
        "churn_rate_treatment": float(rt), "churn_rate_control": float(rc),
        "abs_churn_reduction": float(rc - rt), "p_value": p_value,
        "incremental_net_revenue": float(diff * nt), "projected_rollout_net_revenue": float(diff * (nt + nc)),
        "campaign_cost": float(cost[treated].sum()),
    }
    res["roi"] = float(diff * nt / cost[treated].sum()) if cost[treated].sum() > 0 else None
    if n_boot:
        bt = rng.choice(revenue[treated], (n_boot, nt)).mean(1)
        bc = rng.choice(revenue[~treated], (n_boot, nc)).mean(1)
        lo, hi = np.percentile((bt - bc) * nt, [2.5, 97.5])
        res["incremental_net_revenue_ci_low"], res["incremental_net_revenue_ci_high"] = float(lo), float(hi)
    return res


def analyze_experiment(results: pd.DataFrame, customers: pd.DataFrame, seed: int = config.SEED) -> dict:
    """Analyse a real experiment.

    ``results`` columns: customer_id, group ('treatment'|'control'), churned (0/1) and, for treatment rows,
    offer_id. ``customers`` supplies monthly_charges (customer_id, monthly_charges).
    """
    need = {"customer_id", "group", "churned"}
    if not need <= set(results.columns):
        raise ValueError(f"results must contain columns {sorted(need)}")
    m = results.merge(customers[["customer_id", "monthly_charges"]], on="customer_id", how="left")
    if m["monthly_charges"].isna().any():
        raise ValueError("Some customer_id values are not in the customers table")
    g = m["group"].str.lower()
    if not g.isin(["treatment", "control"]).all():
        raise ValueError("group must be 'treatment' or 'control'")
    treated = (g == "treatment").to_numpy()
    if treated.sum() == 0 or (~treated).sum() == 0:
        raise ValueError("Need both treatment and control rows")
    offer_ids = m["offer_id"] if "offer_id" in m else pd.Series([None] * len(m))
    if treated.any() and "offer_id" in m and m.loc[treated, "offer_id"].isna().any():
        raise ValueError("Treatment rows need an offer_id")
    res = _analyse(treated, m["churned"].to_numpy().astype(bool), m["monthly_charges"].to_numpy(float),
                   offer_ids, np.random.default_rng(seed), n_boot=1000)
    res["source"] = "real_experiment"
    return res


# ------------------------------------------------------------------------------------- simulation
def _twin_frame(plan: pd.DataFrame, causal_eval: pd.DataFrame) -> pd.DataFrame:
    m = plan[["customer_id", "offer_id", "monthly_charges"]].merge(
        causal_eval[["customer_id", "offer_id", "mu0", "twin_uplift"]], on=["customer_id", "offer_id"], how="inner")
    m["p0"] = m["mu0"].clip(0.01, 0.99)
    m["p1"] = (m["p0"] - m["twin_uplift"]).clip(0.0, 1.0)
    return m


def _one_sim(m: pd.DataFrame, rng: np.random.Generator, treat_frac: float, n_boot: int) -> dict:
    n = len(m)
    treated = np.zeros(n, bool)
    treated[rng.permutation(n)[: int(round(n * treat_frac))]] = True
    churn = rng.random(n) < np.where(treated, m["p1"].to_numpy(), m["p0"].to_numpy())
    return _analyse(treated, churn, m["monthly_charges"].to_numpy(float), m["offer_id"], rng, n_boot)


def run_experiment(plan: pd.DataFrame, causal_eval: pd.DataFrame, seed: int = config.SEED,
                   n_sims: int = 200, treat_frac: float = 0.5) -> dict:
    """Headline simulated experiment (with bootstrap CI) + `n_sims` replications for empirical power."""
    m = _twin_frame(plan, causal_eval)
    if m.empty:
        raise ValueError("Empty plan: nothing to experiment on")
    head = _one_sim(m, np.random.default_rng(seed), treat_frac, n_boot=1000)
    sim = pd.DataFrame([_one_sim(m, np.random.default_rng(seed + 1 + i), treat_frac, 0) for i in range(n_sims)])
    head.update({
        "source": "twin_simulation", "seed": seed, "n_sims": n_sims,
        "empirical_power": float((sim["p_value"] < 0.05).mean()),
        "sim_mean_net_revenue": float(sim["incremental_net_revenue"].mean()),
        "sim_sd_net_revenue": float(sim["incremental_net_revenue"].std()),
        "sim_net_revenue_p5": float(sim["incremental_net_revenue"].quantile(0.05)),
        "sim_net_revenue_p95": float(sim["incremental_net_revenue"].quantile(0.95)),
        "sim_prob_positive_revenue": float((sim["incremental_net_revenue"] > 0).mean()),
        "sim_net_revenue_samples": sim["incremental_net_revenue"].round(1).tolist()[:300],
    })
    return head


def required_sample_size(p_control: float, p_treatment: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Customers needed *per arm* for a two-sided two-proportion z-test."""
    if p_control == p_treatment:
        return int(1e9)
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p_control + p_treatment) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(
        p_control * (1 - p_control) + p_treatment * (1 - p_treatment))) ** 2
    return int(math.ceil(num / (p_control - p_treatment) ** 2))

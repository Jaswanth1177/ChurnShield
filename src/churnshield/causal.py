"""Observational causal-inference toolkit (doubly-robust estimation and evaluation).

Notation: t = treated (0/1), y = churned (0/1), e(x) = propensity P(t=1|x),
mu_t(x) = P(churn | x, t).  Conventions: "uplift" = REDUCTION in churn probability.

Identification relies on UNCONFOUNDEDNESS (all common causes of treatment and churn are in X) and
OVERLAP (0 < e(x) < 1). Neither can be verified from data alone; we report overlap diagnostics and
clip/guard propensities, and the README states the limits plainly.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from . import config

_trapz = getattr(np, "trapezoid", None) or np.trapz

CLF = dict(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=40,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)


class Nuisance:
    """Propensity model e(x) and the two outcome models mu0(x), mu1(x)."""

    def __init__(self, seed: int = config.SEED):
        self.seed = seed

    def fit(self, X, y, t):
        y, t = np.asarray(y), np.asarray(t)
        self.e_model = lgb.LGBMClassifier(**CLF, random_state=self.seed).fit(X, t)
        self.m0 = lgb.LGBMClassifier(**CLF, random_state=self.seed).fit(X[t == 0], y[t == 0])
        self.m1 = lgb.LGBMClassifier(**CLF, random_state=self.seed).fit(X[t == 1], y[t == 1])
        return self

    def propensity(self, X, clip: bool = True):
        e = self.e_model.predict_proba(X)[:, 1]
        return np.clip(e, *config.PROPENSITY_CLIP) if clip else e

    def predict(self, X):
        """Return (e, mu0, mu1) with e clipped to PROPENSITY_CLIP."""
        return self.propensity(X), self.m0.predict_proba(X)[:, 1], self.m1.predict_proba(X)[:, 1]


def cross_fit(X: pd.DataFrame, y, t, folds: int = 5, seed: int = config.SEED):
    """Out-of-fold (e, mu0, mu1) for every row - the standard cross-fitting trick for DR estimators."""
    y, t = np.asarray(y), np.asarray(t)
    e, m0, m1 = (np.zeros(len(y)) for _ in range(3))
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, t * 2 + y):
        n = Nuisance(seed).fit(X.iloc[tr], y[tr], t[tr])
        e[va], m0[va], m1[va] = n.predict(X.iloc[va])
    return e, m0, m1


def dr_churn_effect(y, t, e, mu0, mu1):
    """Doubly-robust pseudo-outcome whose conditional mean is the CATE on churn (treated - untreated)."""
    y, t = np.asarray(y, float), np.asarray(t, float)
    return (mu1 - mu0) + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)


def dr_retention_effect(y, t, e, mu0, mu1):
    """Same, on retention: the per-customer 'uplift' signal used for evaluation (positive = helps)."""
    return -dr_churn_effect(y, t, e, mu0, mu1)


def ate_summary(y, t, e, mu0, mu1) -> dict:
    """Naive vs IPW vs doubly-robust average effect on churn, with 95% CIs. Shows how much confounding matters."""
    y, t = np.asarray(y, float), np.asarray(t, float)
    n1, n0 = int(t.sum()), int((1 - t).sum())
    naive = y[t == 1].mean() - y[t == 0].mean()
    se_naive = np.sqrt(y[t == 1].var(ddof=1) / n1 + y[t == 0].var(ddof=1) / n0)
    ipw_scores = t * y / e - (1 - t) * y / (1 - e)
    phi = dr_churn_effect(y, t, e, mu0, mu1)
    z = stats.norm.ppf(0.975)
    def ci(m, s): return [float(m - z * s), float(m + z * s)]
    return {
        "n": int(len(y)), "n_treated": n1, "n_untreated": n0,
        "churn_rate_treated": float(y[t == 1].mean()), "churn_rate_untreated": float(y[t == 0].mean()),
        "naive_effect": float(naive), "naive_ci": ci(naive, se_naive),
        "ipw_effect": float(ipw_scores.mean()), "ipw_ci": ci(ipw_scores.mean(), ipw_scores.std(ddof=1) / np.sqrt(len(y))),
        "dr_effect": float(phi.mean()), "dr_ci": ci(phi.mean(), phi.std(ddof=1) / np.sqrt(len(y))),
    }


def overlap_summary(e_raw) -> dict:
    lo, hi = config.PROPENSITY_CLIP
    e_raw = np.asarray(e_raw)
    return {"share_below_clip": float((e_raw < lo).mean()), "share_above_clip": float((e_raw > hi).mean()),
            "share_outside_support": float(((e_raw < lo) | (e_raw > hi)).mean()),
            "propensity_quantiles": {str(q): float(np.quantile(e_raw, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}}


# ------------------------------------------------------------------ evaluation with DR scores
def dr_qini_curve(phi_retention, score):
    """Cumulative estimated incremental retained customers when targeting the top-k by `score`."""
    order = np.argsort(-np.asarray(score), kind="stable")
    q = np.cumsum(np.asarray(phi_retention)[order])
    x = np.arange(1, len(q) + 1) / len(q)
    return np.r_[0.0, x], np.r_[0.0, q]


def dr_qini_coefficient(phi_retention, score) -> float:
    """Area between the model curve and the random-targeting diagonal, divided by n."""
    x, q = dr_qini_curve(phi_retention, score)
    return float(_trapz(q - x * q[-1], x) / (len(q) - 1))


def dr_bins(phi_retention, score, bins: int = 5) -> list[dict]:
    df = pd.DataFrame({"phi": np.asarray(phi_retention), "s": np.asarray(score)})
    df["bin"] = pd.qcut(df["s"].rank(method="first", ascending=False), bins, labels=False) + 1
    out = []
    for b, g in df.groupby("bin"):
        out.append({"bin": int(b), "n": int(len(g)), "mean_predicted_uplift": float(g.s.mean()),
                    "estimated_uplift": float(g.phi.mean()), "se": float(g.phi.std(ddof=1) / np.sqrt(len(g)))})
    return out


def downsample(x, q, n=60):
    idx = np.unique(np.linspace(0, len(x) - 1, n).astype(int))
    return {"x": np.asarray(x)[idx].tolist(), "q": np.asarray(q)[idx].tolist()}

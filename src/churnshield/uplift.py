"""Uplift learners on LightGBM: Two-Model (T-Learner), X-Learner, and a Doubly-Robust learner.

Convention: every learner returns *uplift = P(churn | untreated) - P(churn | treated)* (positive = helps).
Data are observational, so:
  * the X-Learner blends its two effect models with the *learned propensity* e(x) (not a constant),
  * evaluation uses cross-fitted doubly-robust scores (causal.py) instead of the randomised-trial Qini.
"""
from __future__ import annotations

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from . import causal, config

CLF = causal.CLF
REG = dict(n_estimators=120, learning_rate=0.04, num_leaves=5, min_child_samples=60,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0, verbose=-1)


class TLearner:
    """Two-Model approach: separate churn models for treated and untreated customers."""
    name = "t_learner"

    def __init__(self, seed: int = config.SEED):
        self.seed = seed

    def fit(self, X, y, t):
        y, t = np.asarray(y), np.asarray(t)
        self.m0 = lgb.LGBMClassifier(**CLF, random_state=self.seed).fit(X[t == 0], y[t == 0])
        self.m1 = lgb.LGBMClassifier(**CLF, random_state=self.seed).fit(X[t == 1], y[t == 1])
        return self

    def predict(self, X):
        return self.m0.predict_proba(X)[:, 1] - self.m1.predict_proba(X)[:, 1]


class XLearner:
    """X-Learner (Kunzel et al. 2019) with a learned, clipped propensity score e(x)."""
    name = "x_learner"

    def __init__(self, seed: int = config.SEED):
        self.seed = seed

    def fit(self, X, y, t):
        y, t = np.asarray(y), np.asarray(t)
        X0, X1, y0, y1 = X[t == 0], X[t == 1], y[t == 0], y[t == 1]
        self.prop = lgb.LGBMClassifier(**CLF, random_state=self.seed).fit(X, t)
        mu0 = lgb.LGBMClassifier(**CLF, random_state=self.seed).fit(X0, y0)
        mu1 = lgb.LGBMClassifier(**CLF, random_state=self.seed).fit(X1, y1)
        d1 = y1 - mu0.predict_proba(X1)[:, 1]          # imputed effects (churn, treated - untreated)
        d0 = mu1.predict_proba(X0)[:, 1] - y0
        self.tau1 = lgb.LGBMRegressor(**REG, random_state=self.seed).fit(X1, d1)
        self.tau0 = lgb.LGBMRegressor(**REG, random_state=self.seed).fit(X0, d0)
        return self

    def predict(self, X):
        g = np.clip(self.prop.predict_proba(X)[:, 1], *config.PROPENSITY_CLIP)
        tau = g * self.tau0.predict(X) + (1 - g) * self.tau1.predict(X)
        return -tau


class DRLearner:
    """Doubly-robust learner: regress cross-fitted DR pseudo-outcomes on X."""
    name = "dr_learner"

    def __init__(self, seed: int = config.SEED, folds: int = 3):
        self.seed, self.folds = seed, folds

    def fit(self, X, y, t):
        e, m0, m1 = causal.cross_fit(X, y, t, self.folds, self.seed)
        phi = causal.dr_churn_effect(y, t, e, m0, m1)
        self.reg = lgb.LGBMRegressor(**REG, random_state=self.seed).fit(X, phi)
        return self

    def predict(self, X):
        return -self.reg.predict(X)


LEARNERS = {"t_learner": TLearner, "x_learner": XLearner, "dr_learner": DRLearner}
SELECTABLE = ("t_learner", "x_learner")      # the learners the brief asks for compete for deployment


def cv_select(X: pd.DataFrame, y, t, seed: int = config.SEED, folds: int = 4, repeats: int = 2) -> dict[str, float]:
    """Repeated-CV doubly-robust Qini coefficient per selectable learner (training data only)."""
    y, t = np.asarray(y), np.asarray(t)
    out = {k: [] for k in SELECTABLE}
    for tr, va in RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed).split(X, t * 2 + y):
        nuis = causal.Nuisance(seed).fit(X.iloc[tr], y[tr], t[tr])
        e, m0, m1 = nuis.predict(X.iloc[va])
        phi_ret = causal.dr_retention_effect(y[va], t[va], e, m0, m1)
        for name in SELECTABLE:
            m = LEARNERS[name](seed).fit(X.iloc[tr], y[tr], t[tr])
            out[name].append(causal.dr_qini_coefficient(phi_ret, m.predict(X.iloc[va])))
    return {k: float(np.mean(v)) for k, v in out.items()}


def evaluate(model, X_test, y_test, t_test, nuisance: causal.Nuisance, churn_prob=None) -> dict:
    """Held-out evaluation with doubly-robust scores (nuisances were fitted on TRAIN data only)."""
    e, m0, m1 = nuisance.predict(X_test)
    phi = causal.dr_retention_effect(y_test, t_test, e, m0, m1)
    pred = model.predict(X_test)
    x, q = causal.dr_qini_curve(phi, pred)
    top = np.argsort(-pred)[: max(1, int(0.2 * len(pred)))]
    out = {
        "n_test": int(len(y_test)), "n_treated": int(np.sum(t_test)),
        "qini_coefficient": causal.dr_qini_coefficient(phi, pred),
        "estimated_total_retained_if_all_treated": float(q[-1]),
        "top20_estimated_uplift": float(phi[top].mean()), "overall_estimated_uplift": float(phi.mean()),
        "top20_predicted_uplift": float(pred[top].mean()), "mean_predicted_uplift": float(pred.mean()),
        "qini_curve": causal.downsample(x, q),
        "random_curve": causal.downsample(x, x * q[-1]),
        "deciles": causal.dr_bins(phi, pred, bins=5),
    }
    if churn_prob is not None:
        xr, qr = causal.dr_qini_curve(phi, np.asarray(churn_prob))
        out["churn_risk_qini_coefficient"] = causal.dr_qini_coefficient(phi, np.asarray(churn_prob))
        out["churn_risk_curve"] = causal.downsample(xr, qr)
    return out


def save(bundle: dict, name: str):
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.MODELS_DIR / f"uplift_{name}.joblib")


def load(name: str):
    return joblib.load(config.MODELS_DIR / f"uplift_{name}.joblib")

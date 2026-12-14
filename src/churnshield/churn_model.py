"""Gradient-boosted churn model (LightGBM), evaluated with PR-AUC."""
from __future__ import annotations

import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

PARAMS = dict(
    n_estimators=800, learning_rate=0.03, num_leaves=15, min_child_samples=30,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0, verbose=-1,
)


def _downsample_curve(recall, precision, n=80):
    idx = np.unique(np.linspace(0, len(recall) - 1, n).astype(int))
    return {"recall": recall[idx].tolist(), "precision": precision[idx].tolist()}


def _top_k(y, p, frac=0.2):
    k = max(1, int(len(y) * frac))
    order = np.argsort(-p)[:k]
    prec = y[order].mean()
    return {"precision_at_20pct": float(prec), "recall_at_20pct": float(y[order].sum() / y.sum()),
            "lift_at_20pct": float(prec / y.mean())}


def train(X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, y_test: np.ndarray,
          seed: int = config.SEED):
    # 1) pick the number of trees with early stopping on an inner validation split
    Xa, Xv, ya, yv = train_test_split(X_train, y_train, test_size=0.15, stratify=y_train, random_state=seed)
    probe = lgb.LGBMClassifier(**PARAMS, random_state=seed)
    probe.fit(Xa, ya, eval_set=[(Xv, yv)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(60, verbose=False)])
    best_iter = int(probe.best_iteration_ or PARAMS["n_estimators"])
    # 2) refit on the full training split with that number of trees
    model = lgb.LGBMClassifier(**{**PARAMS, "n_estimators": best_iter}, random_state=seed)
    model.fit(X_train, y_train)

    p = model.predict_proba(X_test)[:, 1]
    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)).fit(X_train, y_train)
    p_lr = base.predict_proba(X_test)[:, 1]

    prec, rec, thr = precision_recall_curve(y_test, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    best = int(np.nanargmax(f1[:-1]))

    metrics = {
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "test_prevalence": float(np.mean(y_test)),
        "best_iteration": best_iter,
        "pr_auc": float(average_precision_score(y_test, p)),
        "roc_auc": float(roc_auc_score(y_test, p)),
        "brier": float(brier_score_loss(y_test, p)),
        "log_loss": float(log_loss(y_test, p)),
        "baseline_logreg_pr_auc": float(average_precision_score(y_test, p_lr)),
        "baseline_logreg_roc_auc": float(roc_auc_score(y_test, p_lr)),
        "baseline_prevalence_pr_auc": float(np.mean(y_test)),
        "best_f1_threshold": float(thr[best]), "best_f1": float(f1[best]),
        **_top_k(np.asarray(y_test), p),
        "pr_curve": _downsample_curve(rec, prec),
        "feature_importance": dict(sorted(
            zip(X_train.columns, model.booster_.feature_importance("gain").round(1).tolist()),
            key=lambda kv: -kv[1])[:15]),
    }
    return model, metrics


def save(model, feature_names: list[str], metrics: dict, path=None):
    path = path or config.MODELS_DIR / "churn_lgbm.joblib"
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_names,
                 "threshold": metrics["best_f1_threshold"]}, path)
    return path


def load(path=None):
    return joblib.load(path or config.MODELS_DIR / "churn_lgbm.joblib")

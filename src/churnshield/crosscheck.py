"""Cross-check our LightGBM T/X/DR learners against EconML and CausalML implementations.

Same data, same LightGBM base learners, same held-out customers; we compare
  * doubly-robust Qini coefficient (does the model rank customers by true benefit?),
  * estimated uplift in the top 20% of predictions,
  * rank agreement (Spearman) with our deployed learners.
If independent implementations agree, the finding is not an artefact of our code.
Both libraries are optional: missing ones are reported as skipped.
"""
from __future__ import annotations

import logging
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import causal, config, uplift

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


def _lib_versions() -> dict:
    from importlib import metadata
    out = {}
    for lib in ("econml", "causalml"):
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def _econml_models(Xtr, ytr, ttr, Xte, seed):
    from econml.dr import DRLearner
    from econml.metalearners import TLearner, XLearner
    reg = lambda: lgb.LGBMRegressor(**uplift.REG, random_state=seed)
    clf = lambda: lgb.LGBMClassifier(**causal.CLF, random_state=seed)
    A, Xa, Xb, y = Xtr.to_numpy(), Xtr.to_numpy(), Xte.to_numpy(), ytr.astype(float)
    out = {}
    m = XLearner(models=reg(), propensity_model=clf(), cate_models=reg()).fit(y, ttr, X=Xa)
    out["econml_x_learner"] = -m.effect(Xb).ravel()
    m = TLearner(models=reg()).fit(y, ttr, X=Xa)
    out["econml_t_learner"] = -m.effect(Xb).ravel()
    m = DRLearner(model_propensity=clf(), model_regression=reg(), model_final=reg(), cv=3, random_state=seed).fit(y, ttr, X=Xa)
    out["econml_dr_learner"] = -m.effect(Xb).ravel()
    return out


def _causalml_models(Xtr, ytr, ttr, Xte, nuis, seed):
    from causalml.inference.meta import BaseTClassifier, BaseXClassifier
    lab = lambda a: np.where(a == 1, "treated", "control")
    clf = lambda: lgb.LGBMClassifier(**causal.CLF, random_state=seed)
    reg = lambda: lgb.LGBMRegressor(**uplift.REG, random_state=seed)
    A, B = Xtr.to_numpy(), Xte.to_numpy()
    out = {}
    m = BaseXClassifier(outcome_learner=clf(), effect_learner=reg(), control_name="control")
    m.fit(X=A, treatment=lab(ttr), y=ytr, p=nuis.propensity(Xtr))
    out["causalml_x_learner"] = -np.asarray(m.predict(X=B, p=nuis.propensity(Xte))).ravel()
    m = BaseTClassifier(learner=clf(), control_name="control").fit(X=A, treatment=lab(ttr), y=ytr)
    out["causalml_t_learner"] = -np.asarray(m.predict(X=B)).ravel()
    return out


def crosscheck_offer(offer_id: str, Xtr, ytr, ttr, Xte, yte, tte, nuis: causal.Nuisance, seed: int = config.SEED):
    """Return (rows, predictions) for one offer. Predictions are uplift (churn reduction) on the test set."""
    preds = {}
    for name, cls in uplift.LEARNERS.items():
        preds[f"ours_{name}"] = cls(seed).fit(Xtr, ytr, ttr).predict(Xte)
    status = {}
    for lib, fn in (("econml", lambda: _econml_models(Xtr, ytr, ttr, Xte, seed)),
                    ("causalml", lambda: _causalml_models(Xtr, ytr, ttr, Xte, nuis, seed))):
        try:
            preds.update(fn()); status[lib] = "ok"
        except ImportError:
            status[lib] = "not installed"; log.warning("%s not installed - cross-check skipped for it", lib)
        except Exception as e:  # pragma: no cover
            status[lib] = f"failed: {e.__class__.__name__}: {e}"; log.warning("%s failed: %s", lib, e)

    e, m0, m1 = nuis.predict(Xte)
    phi = causal.dr_retention_effect(yte, tte, e, m0, m1)
    ref_x, ref_t = preds["ours_x_learner"], preds["ours_t_learner"]
    rows = []
    for name, p in preds.items():
        top = np.argsort(-p)[: max(1, int(0.2 * len(p)))]
        rows.append({
            "offer_id": offer_id, "implementation": name,
            "library": name.split("_")[0], "learner": "_".join(name.split("_")[1:]),
            "qini_coefficient": causal.dr_qini_coefficient(phi, p),
            "top20_estimated_uplift": float(phi[top].mean()), "mean_predicted_uplift": float(np.mean(p)),
            "spearman_vs_ours_x": float(spearmanr(p, ref_x).statistic),
            "spearman_vs_ours_t": float(spearmanr(p, ref_t).statistic)})
    return rows, status

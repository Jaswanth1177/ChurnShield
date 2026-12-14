# ChurnShield results

_Generated 2026-12-13 18:47 UTC · seed 42 · dataset `WA_Fn-UseC_-Telco-Customer-Churn.csv`
(7,043 real customers; **no synthetic data is used in modelling**)._

## 1. Churn prediction (LightGBM, held-out 20% test split)
| Metric | Value |
|---|---|
| **PR-AUC** | **0.657** (prevalence baseline 0.265, logistic regression 0.654) |
| ROC-AUC | 0.847 |
| Precision / recall / lift in top 20% | 66.5% / 50.0% / 2.51x |
| Brier score / log-loss | 0.136 / 0.420 |

## 2. Do the offers work? Real-data causal effects (all customers, cross-fitted)
Offers are mapped to real states already present in the data; the effect compares customers in that state with
comparable customers who are not (observational, adjusted for all other covariates).

| offer_id | observed_treatment | n | treated_share | naive_effect | dr_effect | dr_ci_low | dr_ci_high | share_outside_support | verdict |
|---|---|---|---|---|---|---|---|---|---|
| autopay | payment_method contains 'automatic' | 7043 | 0.435 | -0.187 | -0.020 | -0.040 | 0.001 | 0.000 | no reliable effect |
| support_bundle | tech_support == 'Yes' | 5517 | 0.370 | -0.265 | -0.077 | -0.102 | -0.053 | 0.049 | real protective effect |
| contract_incentive | contract in ('One year','Two year') | 7043 | 0.450 | -0.360 | -0.182 | -0.205 | -0.159 | 0.396 | real protective effect (weak overlap) |

*Effect = change in churn probability (negative = protective). "naive" is the raw difference in churn rates; the
gap between naive and doubly-robust shows how much of the apparent benefit was confounding.*

## 3. Uplift models (T-Learner / X-Learner on LightGBM, plus doubly-robust learner)
Evaluated on held-out customers with doubly-robust Qini scores (a model is **validated** only if its ranking beats
chance in cross-validation AND on the held-out set; unvalidated offers are never recommended).

| offer_id | selected_learner | validated | cv_qini_selected | heldout_qini_t_learner | heldout_qini_x_learner | heldout_qini_dr_learner | heldout_qini_churn_risk_ranking | top20_estimated_uplift | overall_estimated_uplift |
|---|---|---|---|---|---|---|---|---|---|
| support_bundle | t_learner | True | 0.009 | 0.002 | 0.006 | 0.000 | 0.024 | 0.102 | 0.097 |
| contract_incentive | t_learner | True | 0.041 | 0.037 | 0.035 | 0.042 | 0.041 | 0.440 | 0.158 |
| autopay | x_learner | False | -0.004 | 0.005 | 0.007 | 0.004 | -0.007 | -0.010 | -0.017 |

## 4. Cross-check against EconML and CausalML
Versions: {"econml": "0.17.1", "causalml": "0.18.0"}  ·  status: {"autopay": {"econml": "ok", "causalml": "ok"}, "support_bundle": {"econml": "ok", "causalml": "ok"}, "contract_incentive": {"econml": "ok", "causalml": "ok"}}

| offer_id | implementation | qini_coefficient | top20_estimated_uplift | spearman_vs_ours_x | spearman_vs_ours_t |
|---|---|---|---|---|---|
| support_bundle | ours_t_learner | 0.002 | 0.102 | 0.795 | 1.000 |
| support_bundle | ours_x_learner | 0.006 | 0.088 | 1.000 | 0.795 |
| support_bundle | ours_dr_learner | 0.000 | 0.061 | 0.719 | 0.659 |
| support_bundle | econml_x_learner | 0.007 | 0.139 | 0.962 | 0.794 |
| support_bundle | econml_t_learner | 0.009 | 0.077 | 0.804 | 0.872 |
| support_bundle | econml_dr_learner | -0.005 | 0.002 | 0.684 | 0.629 |
| support_bundle | causalml_x_learner | 0.006 | 0.088 | 1.000 | 0.795 |
| support_bundle | causalml_t_learner | 0.002 | 0.102 | 0.795 | 1.000 |
| contract_incentive | ours_t_learner | 0.037 | 0.440 | 0.872 | 1.000 |
| contract_incentive | ours_x_learner | 0.035 | 0.387 | 1.000 | 0.872 |
| contract_incentive | ours_dr_learner | 0.042 | 0.472 | 0.862 | 0.866 |
| contract_incentive | econml_x_learner | 0.034 | 0.373 | 0.980 | 0.853 |
| contract_incentive | econml_t_learner | 0.037 | 0.483 | 0.905 | 0.943 |
| contract_incentive | econml_dr_learner | 0.036 | 0.439 | 0.840 | 0.841 |
| contract_incentive | causalml_x_learner | 0.035 | 0.387 | 1.000 | 0.872 |
| contract_incentive | causalml_t_learner | 0.037 | 0.440 | 0.872 | 1.000 |
| autopay | ours_t_learner | 0.005 | -0.016 | 0.796 | 1.000 |
| autopay | ours_x_learner | 0.007 | -0.010 | 1.000 | 0.796 |
| autopay | ours_dr_learner | 0.004 | -0.011 | 0.714 | 0.609 |
| autopay | econml_x_learner | 0.007 | 0.043 | 0.957 | 0.768 |
| autopay | econml_t_learner | 0.010 | -0.014 | 0.825 | 0.856 |
| autopay | econml_dr_learner | 0.002 | -0.059 | 0.762 | 0.643 |
| autopay | causalml_x_learner | 0.007 | -0.010 | 1.000 | 0.796 |
| autopay | causalml_t_learner | 0.005 | -0.016 | 0.796 | 1.000 |

## 5. Budget-constrained targeting at budget 10,000 (held-out customers, doubly-robust off-policy estimate)
| strategy | n_targeted | dr_cost | dr_net | dr_net_ci_low | dr_net_ci_high | dr_roi | dr_incremental_retained |
|---|---|---|---|---|---|---|---|
| Churn-risk targeting | 110 | 9,978.68 | -2,291.14 | -10,929.49 | 6,098.93 | -0.23 | 17.33 |
| Random | 253 | 9,988.00 | 5,565.95 | -7,299.48 | 18,772.20 | 0.56 | 25.92 |
| Uplift (greedy ROI) | 379 | 9,987.16 | 18,768.47 | 910.71 | 44,582.07 | 1.88 | 63.47 |
| Uplift + MILP optimiser | 350 | 9,999.83 | 19,231.10 | 2,399.92 | 48,709.03 | 1.92 | 61.84 |

## 6. A/B experiment framework (digital-twin simulation, 300 replications)
Simulated from effects estimated on the real data (not hand-set); it tests the experiment *design*. Run
`python -m churnshield.pipeline analyze-experiment results.csv` on real campaign data when available.

| strategy | n_targeted | churn_rate_treatment | churn_rate_control | p_value | incremental_net_revenue | incremental_net_revenue_ci_low | incremental_net_revenue_ci_high | sim_mean_net_revenue | sim_sd_net_revenue | sim_prob_positive_revenue | empirical_power |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 253 | 0.198 | 0.323 | 0.024 | 331.949 | -6,847.337 | 7,358.991 | 185.664 | 3,385.773 | 0.523 | 0.417 |
| churn_risk | 110 | 0.255 | 0.455 | 0.028 | 1,229.980 | -3,662.684 | 6,105.695 | 2,704.556 | 2,474.168 | 0.873 | 0.847 |
| uplift_greedy | 379 | 0.363 | 0.481 | 0.020 | 3,015.347 | -5,936.921 | 11,954.717 | 6,122.312 | 4,975.174 | 0.887 | 0.737 |
| uplift_optimal | 350 | 0.354 | 0.560 | 0.000 | 11,801.320 | 3,231.921 | 20,601.838 | 6,301.306 | 4,425.357 | 0.920 | 0.747 |

## 7. Customer segments (test split)
| segment | n | avg_p_churn | avg_best_uplift | total_best_net |
|---|---|---|---|---|
| Persuadable | 624 | 0.358 | 0.147 | 23,520.486 |
| Not Eligible | 568 | 0.160 | 0.000 | 0.000 |
| Sure Thing | 98 | 0.118 | 0.005 | 44.772 |
| Sleeping Dog | 74 | 0.345 | 0.000 | 0.000 |
| Lost Cause | 45 | 0.529 | 0.008 | 27.167 |

## Limitations (read before presenting)
* Effects are **observational**: valid only if the covariates capture everything that drives both the offer-state and
  churn. They are not a substitute for a randomised pilot.
* Offers are proxies for real states (Tech Support, 1/2-year contract, autopay); the dataset contains no discount
  or campaign data. Costs/margins are assumptions in `config.py`. Full take-up of an offer is assumed.
* Offers are only scored where comparable treated and untreated customers exist (propensity within
  (0.05, 0.95)); other customers are "Not Eligible" for that offer.
* The A/B stage is a simulation unless fed real experiment data.

Figures: `reports/figures/` · tables: `reports/tables/` · tests: `reports/TEST_REPORT.md`

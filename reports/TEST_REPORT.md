# Test report

_Generated 2026-12-13 18:47 UTC_

**Result: PASSED** - 38 passed, 0 failed, 0 skipped (38 tests, 24.8s), line coverage 56%

Unit tests use small *synthetic* arrays with a known ground truth purely to verify the algorithms (e.g. that doubly-robust estimators recover a planted effect under confounding). No synthetic data enters the modelling pipeline.

| Test file | Test | Status | Time (s) |
|---|---|---|---|
| test_api | `test_health_and_offers` | passed | 1.18 |
| test_api | `test_score_valid_and_invalid` | passed | 0.21 |
| test_api | `test_eligibility_rules` | passed | 0.32 |
| test_api | `test_optimize_respects_budget_and_reports_dr_evaluation` | passed | 0.39 |
| test_api | `test_optimize_contact_cap_and_roi_floor` | passed | 0.18 |
| test_api | `test_customer_lookup` | passed | 0.06 |
| test_api | `test_experiment_endpoints` | passed | 0.47 |
| test_api | `test_pipeline_saved_its_results` | passed | 0.00 |
| test_causal_units | `test_doubly_robust_removes_confounding_bias` | passed | 0.96 |
| test_causal_units | `test_dr_scores_are_unbiased_for_cate` | passed | 1.09 |
| test_causal_units | `test_learners_recover_heterogeneity_under_confounding[t_learner]` | passed | 0.23 |
| test_causal_units | `test_learners_recover_heterogeneity_under_confounding[x_learner]` | passed | 0.44 |
| test_causal_units | `test_learners_recover_heterogeneity_under_confounding[dr_learner]` | passed | 0.73 |
| test_causal_units | `test_dr_qini_prefers_informative_scores_and_cv_select_runs` | passed | 1.87 |
| test_causal_units | `test_overlap_summary_flags_extreme_propensities` | passed | 0.00 |
| test_causal_units | `test_dr_bins_are_monotone_for_good_scores` | passed | 0.01 |
| test_crosscheck | `test_independent_implementations_agree_on_real_data` | passed | 6.79 |
| test_data_real | `test_dataset_is_the_ibm_telco_file` | passed | 0.02 |
| test_data_real | `test_treatments_map_to_real_columns[support_bundle-5517-2044]` | passed | 0.00 |
| test_data_real | `test_treatments_map_to_real_columns[contract_incentive-7043-3168]` | passed | 0.00 |
| test_data_real | `test_treatments_map_to_real_columns[autopay-7043-3066]` | passed | 0.01 |
| test_data_real | `test_treatment_defining_features_are_excluded_from_covariates` | passed | 0.04 |
| test_data_real | `test_split_is_stratified_and_stable` | passed | 0.02 |
| test_data_real | `test_features_are_deterministic_and_numeric` | passed | 0.06 |
| test_data_real | `test_clean_rejects_unknown_category` | passed | 0.01 |
| test_data_real | `test_offer_catalogue_is_complete` | passed | 0.00 |
| test_decisioning_units | `test_economics_discount_cost_scales_with_stay_probability` | passed | 0.00 |
| test_decisioning_units | `test_optimizer_respects_constraints_and_dominates_greedy_on_its_objective` | passed | 0.18 |
| test_decisioning_units | `test_all_strategies_stay_within_budget[random]` | passed | 0.01 |
| test_decisioning_units | `test_all_strategies_stay_within_budget[churn_risk]` | passed | 0.01 |
| test_decisioning_units | `test_all_strategies_stay_within_budget[uplift_greedy]` | passed | 0.01 |
| test_decisioning_units | `test_all_strategies_stay_within_budget[uplift_optimal]` | passed | 0.08 |
| test_decisioning_units | `test_optimizer_empty_without_budget` | passed | 0.01 |
| test_decisioning_units | `test_dr_policy_evaluation_matches_planted_effects` | passed | 0.01 |
| test_decisioning_units | `test_twin_simulation_power_and_null` | passed | 0.61 |
| test_decisioning_units | `test_analyze_real_experiment_and_validation` | passed | 0.04 |
| test_decisioning_units | `test_sample_size_matches_textbook` | passed | 0.00 |
| test_decisioning_units | `test_segments_including_not_eligible` | passed | 0.00 |

<details><summary>Raw pytest output</summary>

```
......................................                                   [100%]
============================== warnings summary ===============================
tests/test_api.py::test_health_and_offers
  C:\Users\jaswa\Downloads\churnshield\churnshield\.venv\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
    from starlette.testclient import TestClient as TestClient  # noqa

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=============================== tests coverage ================================
_______________ coverage: platform win32, python 3.14.3-final-0 _______________

Name                                    Stmts   Miss  Cover
-----------------------------------------------------------
src\churnshield\__init__.py                 0      0   100%
src\churnshield\abtest.py                  75      4    95%
src\churnshield\api\__init__.py             0      0   100%
src\churnshield\api\main.py               162     34    79%
src\churnshield\api\schemas.py             71      0   100%
src\churnshield\causal.py                  67      2    97%
src\churnshield\churn_model.py             45     24    47%
src\churnshield\config.py                  36      0   100%
src\churnshield\crosscheck.py              64     10    84%
src\churnshield\dashboard\__init__.py       0      0   100%
src\churnshield\dashboard\app.py          214    214     0%
src\churnshield\data_prep.py               70      1    99%
src\churnshield\db.py                      66     32    52%
src\churnshield\economics.py               15      0   100%
src\churnshield\optimizer.py               62      3    95%
src\churnshield\pipeline.py               199    166    17%
src\churnshield\reporting.py              138    138     0%
src\churnshield\repository.py              10      0   100%
src\churnshield\scoring.py                 44      0   100%
src\churnshield\treatments.py              28      2    93%
src\churnshield\uplift.py                  80     13    84%
-----------------------------------------------------------
TOTAL                                    1446    643    56%
Coverage XML written to file C:\Users\jaswa\Downloads\churnshield\churnshield\reports\coverage.xml
38 passed, 1 warning in 21.15s
```
</details>
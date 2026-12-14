# ChurnShield API

Base URL `http://localhost:8000` · OpenAPI UI at `/docs` · JSON payloads.

## Score a customer — `POST /score`
```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d '{
  "gender":"Female","senior_citizen":0,"partner":"No","dependents":"No","tenure":5,
  "phone_service":"Yes","multiple_lines":"No","internet_service":"Fiber optic",
  "online_security":"No","online_backup":"No","device_protection":"No","tech_support":"No",
  "streaming_tv":"Yes","streaming_movies":"No","contract":"Month-to-month","paperless_billing":"Yes",
  "payment_method":"Electronic check","monthly_charges":84.5}'
```
Returns `p_churn`, `segment`, `best_offer`, `best_uplift`, `best_net`, a `recommendation`, and `offers[]` - one entry per offer
(`support_bundle`, `contract_incentive`, `autopay`) with `eligible`, a plain-language `reason`
(already has the service / no comparable customers in the data / offer failed validation / no internet), `uplift`
(predicted reduction in churn probability), `est_gain`, `est_cost`, `est_net`.
Invalid category values -> `422`.

## Optimise a campaign — `POST /optimize`
| Field | Default | Meaning |
|---|---|---|
| `budget` | required | total expected cost allowed |
| `strategy` | `uplift_optimal` | `random`, `churn_risk`, `uplift_greedy`, `uplift_optimal` |
| `max_customers` | none | contact-capacity cap |
| `min_roi` | 0 | minimum expected `net/cost` per assignment |
| `split` | `test` | `test`, `train` or `all` customers |
| `compare` / `evaluate` | true | also run the other strategies / doubly-robust off-policy evaluation on held-out data |
| `persist` | false | store run + assignments in PostgreSQL (`run_id` returned) |

Returns `estimated` (n, cost, gain, net, ROI), `dr_evaluation` (held-out net value with 95% bootstrap CI),
`offer_mix`, `comparison[]`, `assignments[]`.

## Experiments
* `POST /experiments/simulate` `{"strategy":"uplift_optimal","budget":10000,"n_sims":200,"seed":42}` - digital-twin
  simulation built from effects estimated on the real data: churn rates, `p_value`, `incremental_net_revenue` + bootstrap CI,
  `empirical_power`, replication statistics.
* `POST /experiments/analyze` - analyse a **real** campaign:
  `{"rows":[{"customer_id":"7590-VHVEG","group":"treatment","churned":0,"offer_id":"autopay"}, ...],"persist":false}`
  (>= 10 rows; both groups required; treatment rows need `offer_id`). CLI equivalent:
  `python -m churnshield.pipeline analyze-experiment results.csv`.
* `GET /experiments/sample-size?p_control=0.25&p_treatment=0.20&power=0.8` -> customers per arm (about 1,094).

## Reporting
`GET /summary?split=test` · `GET /metrics` (churn PR curve, causal diagnostics, uplift Qini curves, EconML/CausalML cross-check)
· `GET /customers?segment=Persuadable&limit=50` · `GET /customers/{id}` · `GET /strategy-comparison` · `GET /optimize/runs`
· `GET /optimize/runs/{id}/assignments` · `GET /experiments` · `GET /offers` · `GET /health`

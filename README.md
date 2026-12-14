# 🛡️ ChurnShield — Telecom Retention Decisioning Platform

Predict who will churn, estimate **which customers a retention action actually helps** (uplift modelling),
assign offers under a budget (MILP), and measure incremental revenue with A/B experiments — served through
**FastAPI + PostgreSQL** with a **Streamlit** campaign dashboard.

> **Data policy: only the supplied IBM Telco dataset is used. There is no synthetic data in the modelling pipeline.**
> That dataset has no record of retention offers or campaign outcomes, so ChurnShield learns offer effects from
> **real customer states already in the file** — e.g. customers who *have* Tech Support vs comparable customers who don't
> — using observational causal inference (doubly-robust estimation with overlap checks). This is weaker evidence than a
> randomised trial; the results below show both what the data supports and what it doesn't.

![architecture](docs/architecture.png)

## Run it (results are saved automatically)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # includes econml + causalml for the cross-check
docker compose up -d db                    # PostgreSQL 16 (or set DATABASE_URL to any PostgreSQL 14+)
export PYTHONPATH=src                      # Windows PowerShell: $env:PYTHONPATH="src"
python -m churnshield.pipeline run-all     # ≈1 min: load → causal diagnostics → train → cross-check → score
                                           #         → optimise → A/B → report → run the test-suite
uvicorn churnshield.api.main:app --port 8000 &
streamlit run src/churnshield/dashboard/app.py
```
Or everything in Docker: `docker compose up --build` (dashboard :8501, API docs :8000/docs).
`make all` / `make test` / `make results` are shortcuts (see `Makefile`).

**Every `run-all` saves to `./reports/`:**

| File | Contents |
|---|---|
| `RESULTS.md` | the full results write-up (all tables below, regenerated from your run) |
| `TEST_REPORT.md`, `test_results.xml`, `coverage.xml`, `test_output.txt` | test results per test, pass/fail, coverage |
| `metrics.json`, `run_info.json` | all metrics; library versions, seed, timing |
| `figures/*.png` | PR curve, Qini curves per offer, naive-vs-adjusted effects, overlap, budget curve, A/B, cross-check, segments |
| `tables/*.csv` | customer scores, per-offer scores, causal effects, uplift validation, EconML/CausalML cross-check, strategy comparison, campaign plans, A/B results |

Models are saved to `models/`, everything else (scores, plans, runs, experiments) is also in PostgreSQL.

## What the real data says (reference run, seed 42, held-out 20% = 1,409 customers)

**Churn model** (LightGBM): PR-AUC **0.657** vs 0.265 prevalence baseline (logistic regression 0.654), ROC-AUC 0.847,
top-20% risk decile: 66.5% precision / 50% recall / 2.5× lift.

**Do the offers work? Naive vs confounding-adjusted effect on churn probability** (all 7,043 customers, cross-fitted)

| Offer (real state used) | Naive gap | Adjusted (doubly robust, 95% CI) | Verdict |
|---|---|---|---|
| Support bundle (`TechSupport = Yes`) | −26.5 pts | **−7.7** (−10.2, −5.3) | real protective effect |
| Contract commitment (1/2-year vs month-to-month) | −36.0 pts | **−18.2** (−20.5, −15.9) | real effect, but **40% of customers lack comparable counterparts** |
| Autopay enrolment | −18.7 pts | **−2.0** (−4.0, +0.1) | **no reliable effect — the naive gap was confounding** |

The autopay result is the most useful lesson: a naive analysis would have recommended it. It fails the validation gate
(ranking must beat chance in cross-validation *and* on held-out customers), so it is **never recommended**.
Offers are also only scored where comparable treated/untreated customers exist (propensity within 0.05–0.95).

**Uplift models** (held-out doubly-robust Qini; T-/X-Learner on LightGBM, plus a DR-learner)

| Offer | T | X | DR | churn-risk ranking | Top-20% est. uplift vs overall |
|---|---|---|---|---|---|
| Contract commitment | 0.037 | 0.035 | 0.042 | 0.041 | 0.44 vs 0.16 |
| Support bundle | 0.002 | 0.006 | 0.000 | 0.024 | 0.10 vs 0.10 |
| Autopay (not validated) | 0.005 | 0.007 | 0.004 | −0.007 | −0.01 vs −0.02 |

Honest reading: for the contract offer the models find strong heterogeneity (top-20% benefit ≈ 3× average), **but plain
churn-risk ranking is about as good at ordering customers**; for the support bundle the models add little beyond
average benefit. Most of the value comes from choosing the right *offer*, respecting costs, and refusing
unsupported offers — not from a dramatically better ranking.

**Cross-check against EconML 0.17 and CausalML** (same data, same LightGBM base learners): our T- and X-Learners
reproduce CausalML's rankings exactly (Spearman 1.000) and EconML's closely (X-Learner 0.96–0.98, T-Learner 0.87–0.94
for the support and contract offers). For the contract offer every implementation lands at a Qini of 0.034–0.042; for the
support bundle and autopay all implementations sit near zero (−0.005…0.010), consistent with our conclusion that
ranking adds little there. See `reports/tables/crosscheck_econml_causalml.csv`.

**Budget 10,000 — doubly-robust off-policy estimate on held-out customers (95% bootstrap CI)**

| Strategy | Customers | Estimated net value | ROI |
|---|---|---|---|
| Churn-risk targeting (default offer to likeliest churners) | 110 | −2,291 (−10.9k, +6.1k) | −23% |
| Random eligible | 253 | +5,566 (−7.3k, +18.8k) | +56% |
| Uplift, greedy by ROI | 379 | +18,768 (+0.9k, +44.6k) | +188% |
| Uplift + MILP optimiser | 350 | **+19,231** (+2.4k, +48.7k) | +192% |

Uplift targeting has the best estimates, and the two uplift strategies are the only ones whose intervals exclude zero, but **the intervals are wide and overlap** (1,409 held-out customers, individual-level effects are noisy), so "uplift
beats random" is a point estimate, not a significant result. "Uplift beats churn-risk targeting" is clearer: the latter
hands expensive commitment discounts to the highest-risk customers regardless of response.
With contact caps the MILP beats greedy by up to 11% on the model's own objective; held-out differences (−5.7k…+6.9k)
are well inside the noise (`make study`).

**A/B framework** — two modes: (1) `analyze-experiment` / `POST /experiments/analyze` analyse a **real** campaign
(churn z-test, bootstrap CI on incremental net revenue, ROI); (2) a **digital-twin simulation** (milestone 5) draws
outcomes from effects estimated on the real data by an independent doubly-robust learner. The twin tests experiment
*design* — sample size, power (e.g. 75% for the MILP plan with ≈350 customers), noise in the revenue estimate — it cannot
confirm that the effects are real; only a randomised pilot can.

## Limitations (please present these)
* **Observational causal estimates.** Valid only if the covariates capture everything driving both the offer-state and
  churn (e.g. unobserved satisfaction would bias results). Reverse causality is possible (e.g. customers about to leave
  avoid long contracts). Treat effects as hypotheses to confirm in a randomised pilot.
* **Offers are proxies.** Tech support / contract / autopay are real states, but the data has no discount or campaign
  information; offer costs, margin and horizon are assumptions in `config.py`, and full take-up is assumed.
* **Weak overlap for the contract offer** (40% of customers have propensity outside 0.05–0.95); those customers are
  "Not Eligible" for it.
* **Small evaluation set:** policy-value intervals are wide.
* The A/B twin is a simulation; its conclusions are conditional on the estimated effects.

## How it works
| Milestone | Where |
|---|---|
| 1. Prepare dataset | `data_prep.py` (cleaning, stratified split, features) → PostgreSQL; `treatments.py` maps offers to real columns |
| 2. Churn model + PR-AUC | `churn_model.py` (LightGBM, early stopping, LogReg + prevalence baselines) |
| 3. Uplift (T-/X-Learner) | `uplift.py` (+ DR-learner), `causal.py` (propensity, cross-fitting, doubly-robust scores/Qini), `crosscheck.py` (EconML, CausalML) |
| 4. Offer optimisation | `optimizer.py`, PuLP/CBC MILP: one offer per customer, budget, optional contact cap & ROI floor; baselines random / churn-risk / greedy; off-policy evaluation |
| 5. A/B framework | `abtest.py`: real-experiment analysis + digital-twin simulation, z-test, bootstrap CI, power, sample size |
| 6. Deployment + dashboard | `api/main.py` (FastAPI), `dashboard/app.py` (Streamlit), `docker-compose.yml` |

`economics.py`: `value = monthly_charges × 12 × 50%`; `gain = uplift × value`; `cost = fixed + P(stay|offer) × discount × monthly_charges × months`;
`net = gain − cost`. Offers: support bundle (cost 20), contract commitment (10% off for 12 months + 5), autopay credit (5).

## API
`POST /score` · `GET /customers[/{id}]` · `POST /optimize` · `POST /experiments/simulate` · `POST /experiments/analyze` ·
`GET /experiments/sample-size` · `GET /metrics` · `/summary` · `/strategy-comparison` · `/optimize/runs` · `/experiments` · `/offers` · `/health`
— examples in [`docs/API.md`](docs/API.md), interactive docs at `/docs`.

## Tests
`python -m pytest -q` (38 tests; or `make test` to also save `reports/TEST_REPORT.md`). They pin the pipeline to the real
file (7,043 customers, 1,869 churners, exact treated counts), check eligibility/validation rules and the optimiser's
constraints, and verify the estimators on tiny **synthetic arrays with a planted effect** (unit-test fixtures only):
doubly-robust estimation recovers the effect under confounding where the naive difference does not; EconML/CausalML agree
with our learners; API tests run against PostgreSQL.

## Layout
```
src/churnshield/  config, db, repository, data_prep, treatments, causal, churn_model, uplift, crosscheck, economics,
                  scoring, optimizer, abtest, pipeline, reporting, api/, dashboard/
sql/  schema.sql  tests/  docs/ (architecture, API, presentation outline)  scripts/  reports/ (saved results)
```

---

## Windows quick start (PowerShell)

**Demo video:** _add the link here after recording_

1. **Prerequisites:** Python 3.11 or 3.12 and PostgreSQL 16 (native install or Docker).
2. **Create the environment**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   If `causalml` fails to build, remove the `econml` and `causalml` lines from `requirements.txt` and rerun. The project then skips the cross-check.
3. **Create the database once** (native PostgreSQL; use the `postgres` password you set at install):
   ```powershell
   $psql = "C:\Program Files\PostgreSQL\16\bin\psql.exe"
   & $psql -U postgres -c "CREATE USER churnshield WITH PASSWORD 'churnshield';"
   & $psql -U postgres -c "CREATE DATABASE churnshield OWNER churnshield;"
   ```
   With Docker instead: `docker compose up -d db`.
4. **Check the connection**
   ```powershell
   $env:PYTHONPATH = "src"
   python -c "from churnshield import db; print('DB reachable:', db.db_available())"
   ```
5. **Run everything (about 1 minute).** This also runs the tests and saves all results to `reports/`:
   ```powershell
   python -m churnshield.pipeline run-all
   ```
6. **Start the API and the dashboard** in two separate terminals (each needs the venv and `$env:PYTHONPATH = "src"`):
   ```powershell
   uvicorn churnshield.api.main:app --port 8000
   streamlit run src\churnshield\dashboard\app.py
   ```
   Dashboard: http://localhost:8501 � API docs: http://localhost:8000/docs
7. **Results** are in `reports\` (`RESULTS.md`, `TEST_REPORT.md`, `figures\`, `tables\`).

Troubleshooting: if the database connection fails, set
`$env:DATABASE_URL = "postgresql+psycopg2://USER:PASSWORD@localhost:5432/churnshield"`
with your own credentials.

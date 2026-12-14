-- ChurnShield PostgreSQL schema (idempotent). Only REAL data from the IBM Telco file is stored.

CREATE TABLE IF NOT EXISTS customers (
    customer_id       TEXT PRIMARY KEY,
    gender            TEXT,
    senior_citizen    SMALLINT,
    partner           TEXT,
    dependents        TEXT,
    tenure            INTEGER,
    phone_service     TEXT,
    multiple_lines    TEXT,
    internet_service  TEXT,
    online_security   TEXT,
    online_backup     TEXT,
    device_protection TEXT,
    tech_support      TEXT,
    streaming_tv      TEXT,
    streaming_movies  TEXT,
    contract          TEXT,
    paperless_billing TEXT,
    payment_method    TEXT,
    monthly_charges   NUMERIC(8,2),
    total_charges     NUMERIC(10,2),
    churn             SMALLINT,
    split             TEXT CHECK (split IN ('train','test'))
);

CREATE TABLE IF NOT EXISTS offers (
    offer_id           TEXT PRIMARY KEY,
    name               TEXT NOT NULL,
    description        TEXT,
    observed_treatment TEXT,                 -- the real dataset state the effect is learned from
    fixed_cost         NUMERIC(8,2) NOT NULL,
    discount_pct       NUMERIC(5,4) NOT NULL,
    discount_months    INTEGER NOT NULL,
    requires_internet  BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS model_scores (
    customer_id     TEXT PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    split           TEXT,
    p_churn         DOUBLE PRECISION NOT NULL,
    n_eligible      INTEGER NOT NULL,
    best_offer      TEXT NOT NULL,
    best_uplift     DOUBLE PRECISION,
    best_net        DOUBLE PRECISION,
    segment         TEXT NOT NULL,
    scored_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per customer x offer for customers in the offer's population.
CREATE TABLE IF NOT EXISTS offer_scores (
    customer_id   TEXT NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    offer_id      TEXT NOT NULL REFERENCES offers(offer_id),
    treated       BOOLEAN NOT NULL,          -- already in the treated state (real column)
    propensity    DOUBLE PRECISION,
    has_support   BOOLEAN,                   -- comparable treated/untreated customers exist (positivity)
    validated     BOOLEAN,                   -- offer passed the held-out validation gate
    eligible      BOOLEAN NOT NULL,
    uplift        DOUBLE PRECISION,          -- predicted reduction in churn probability
    est_gain      DOUBLE PRECISION,
    est_cost      DOUBLE PRECISION,
    est_net       DOUBLE PRECISION,
    PRIMARY KEY (customer_id, offer_id)
);

-- Held-out (test) doubly-robust evaluation signals; used to evaluate policies and parameterise the A/B twin.
CREATE TABLE IF NOT EXISTS causal_eval (
    customer_id    TEXT NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    offer_id       TEXT NOT NULL REFERENCES offers(offer_id),
    treated        BOOLEAN NOT NULL,
    propensity     DOUBLE PRECISION NOT NULL,
    mu0            DOUBLE PRECISION NOT NULL,   -- P(churn | untreated), cross-fitted on train
    phi_retention  DOUBLE PRECISION NOT NULL,   -- doubly-robust per-customer retention effect
    twin_uplift    DOUBLE PRECISION NOT NULL,   -- independent DR-learner CATE (used by the A/B twin)
    PRIMARY KEY (customer_id, offer_id)
);

CREATE TABLE IF NOT EXISTS model_runs (
    run_id     BIGSERIAL PRIMARY KEY,
    stage      TEXT NOT NULL,
    name       TEXT NOT NULL,
    metrics    JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS optimization_runs (
    run_id        BIGSERIAL PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    strategy      TEXT NOT NULL,
    split         TEXT NOT NULL,
    budget        NUMERIC(12,2) NOT NULL,
    max_customers INTEGER,
    min_roi       DOUBLE PRECISION NOT NULL DEFAULT 0,
    n_targeted    INTEGER NOT NULL,
    est_cost      DOUBLE PRECISION NOT NULL,
    est_gain      DOUBLE PRECISION NOT NULL,
    est_net       DOUBLE PRECISION NOT NULL,
    est_roi       DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS optimization_assignments (
    run_id      BIGINT NOT NULL REFERENCES optimization_runs(run_id) ON DELETE CASCADE,
    customer_id TEXT   NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    offer_id    TEXT   NOT NULL REFERENCES offers(offer_id),
    uplift      DOUBLE PRECISION,
    est_gain    DOUBLE PRECISION,
    est_cost    DOUBLE PRECISION,
    est_net     DOUBLE PRECISION,
    PRIMARY KEY (run_id, customer_id)
);

-- Strategy x budget sweep. dr_* = off-policy estimates from held-out data (doubly-robust), est_* = model beliefs.
CREATE TABLE IF NOT EXISTS strategy_comparison (
    id                 BIGSERIAL PRIMARY KEY,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    strategy           TEXT NOT NULL,
    budget             NUMERIC(12,2) NOT NULL,
    n_targeted         INTEGER NOT NULL,
    est_cost           DOUBLE PRECISION,
    est_net            DOUBLE PRECISION,
    dr_cost            DOUBLE PRECISION,
    dr_gain            DOUBLE PRECISION,
    dr_net             DOUBLE PRECISION,
    dr_net_ci_low      DOUBLE PRECISION,
    dr_net_ci_high     DOUBLE PRECISION,
    dr_roi             DOUBLE PRECISION,
    dr_incremental_retained DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS ab_experiments (
    experiment_id        BIGSERIAL PRIMARY KEY,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    source               TEXT NOT NULL DEFAULT 'twin_simulation',   -- or 'real_experiment'
    strategy             TEXT NOT NULL,
    budget               NUMERIC(12,2),
    seed                 INTEGER,
    n_targeted           INTEGER NOT NULL,
    n_treatment          INTEGER NOT NULL,
    n_control            INTEGER NOT NULL,
    churn_rate_treatment DOUBLE PRECISION,
    churn_rate_control   DOUBLE PRECISION,
    abs_churn_reduction  DOUBLE PRECISION,
    p_value              DOUBLE PRECISION,
    incremental_net_revenue          DOUBLE PRECISION,
    incremental_net_revenue_ci_low   DOUBLE PRECISION,
    incremental_net_revenue_ci_high  DOUBLE PRECISION,
    projected_rollout_net_revenue    DOUBLE PRECISION,
    campaign_cost        DOUBLE PRECISION,
    roi                  DOUBLE PRECISION,
    empirical_power      DOUBLE PRECISION,
    n_sims               INTEGER,
    sim_mean_net_revenue DOUBLE PRECISION,
    sim_sd_net_revenue   DOUBLE PRECISION,
    sim_prob_positive_revenue DOUBLE PRECISION
);

CREATE INDEX IF NOT EXISTS idx_scores_split_segment ON model_scores (split, segment);
CREATE INDEX IF NOT EXISTS idx_offer_scores_eligible ON offer_scores (offer_id) WHERE eligible;
CREATE INDEX IF NOT EXISTS idx_customers_split ON customers (split);

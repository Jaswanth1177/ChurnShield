"""Central configuration: paths, database URL, business assumptions, offer catalogue.

DATA POLICY: ChurnShield uses ONLY the supplied IBM Telco dataset. There is no synthetic data in the
modelling pipeline. Retention "offers" are mapped to real, observed customer states in that file
(see treatments.py) and their effects are estimated with observational causal inference.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(os.getenv("CHURNSHIELD_HOME", Path(__file__).resolve().parents[2]))
DATA_RAW = Path(os.getenv("CHURNSHIELD_DATA", ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"))
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
SQL_DIR = ROOT / "sql"

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://churnshield:churnshield@localhost:5432/churnshield",
)
API_URL = os.getenv("API_URL", "http://localhost:8000")

SEED = int(os.getenv("CHURNSHIELD_SEED", "42"))
TEST_SIZE = 0.20

# ----------------------------------------------------------------------------
# Business model (ASSUMPTIONS - the dataset contains no prices or costs of offers)
# ----------------------------------------------------------------------------
# Value of retaining a customer = monthly_charges * HORIZON_MONTHS * GROSS_MARGIN
HORIZON_MONTHS = 12
GROSS_MARGIN = 0.50
DEFAULT_BUDGET = float(os.getenv("CHURNSHIELD_BUDGET", "10000"))


@dataclass(frozen=True)
class Offer:
    offer_id: str
    name: str
    description: str
    observed_treatment: str    # the real column / state in the dataset the effect is learned from
    fixed_cost: float          # incurred for every customer who is given the offer
    discount_pct: float        # share of monthly bill waived ...
    discount_months: int       # ... for this many months, paid only by customers who stay
    requires_internet: bool


OFFERS: dict[str, Offer] = {
    "support_bundle": Offer(
        "support_bundle", "Free tech-support bundle (upgrade)",
        "3 months of free Tech Support for internet customers who do not have it.",
        observed_treatment="tech_support == 'Yes'", fixed_cost=20.0, discount_pct=0.0, discount_months=0,
        requires_internet=True),
    "contract_incentive": Offer(
        "contract_incentive", "Contract-commitment discount",
        "10% off for 12 months in exchange for moving from month-to-month to a 1/2-year contract.",
        observed_treatment="contract in ('One year','Two year')", fixed_cost=5.0, discount_pct=0.10,
        discount_months=12, requires_internet=False),
    "autopay": Offer(
        "autopay", "Autopay enrolment credit",
        "One-off bill credit for switching from cheque/e-check to automatic payment.",
        observed_treatment="payment_method contains 'automatic'", fixed_cost=5.0, discount_pct=0.0,
        discount_months=0, requires_internet=False),
}
OFFER_IDS = list(OFFERS)
DEFAULT_OFFER = "contract_incentive"        # what a plain churn-risk campaign would hand out

# ----------------------------------------------------------------------------
# Causal-inference settings
# ----------------------------------------------------------------------------
PROPENSITY_CLIP = (0.05, 0.95)   # positivity guard: offers are only scored where comparable customers exist

# ----------------------------------------------------------------------------
# Segmentation thresholds (uplift = reduction in churn probability)
# ----------------------------------------------------------------------------
PERSUADABLE_MIN_UPLIFT = 0.05
SLEEPING_DOG_MAX_UPLIFT = -0.01
LOST_CAUSE_MIN_RISK = 0.30
SEGMENTS = ["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog", "Not Eligible"]

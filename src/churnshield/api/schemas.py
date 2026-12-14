"""Pydantic request / response models for the ChurnShield API."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

YesNo = Literal["Yes", "No"]
YesNoNoNet = Literal["Yes", "No", "No internet service"]
Strategy = Literal["random", "churn_risk", "uplift_greedy", "uplift_optimal"]


class CustomerIn(BaseModel):
    """A customer record in the same vocabulary as the IBM Telco dataset (snake_case)."""
    customer_id: Optional[str] = None
    gender: Literal["Female", "Male"]
    senior_citizen: Literal[0, 1] = 0
    partner: YesNo
    dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="months with the operator")
    phone_service: YesNo
    multiple_lines: Literal["No phone service", "No", "Yes"]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    online_security: YesNoNoNet
    online_backup: YesNoNoNet
    device_protection: YesNoNoNet
    tech_support: YesNoNoNet
    streaming_tv: YesNoNoNet
    streaming_movies: YesNoNoNet
    contract: Literal["Month-to-month", "One year", "Two year"]
    paperless_billing: YesNo
    payment_method: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    monthly_charges: float = Field(gt=0)
    total_charges: Optional[float] = Field(default=None, ge=0)

    model_config = {"json_schema_extra": {"example": {
        "gender": "Female", "senior_citizen": 0, "partner": "No", "dependents": "No", "tenure": 5,
        "phone_service": "Yes", "multiple_lines": "No", "internet_service": "Fiber optic",
        "online_security": "No", "online_backup": "No", "device_protection": "No", "tech_support": "No",
        "streaming_tv": "Yes", "streaming_movies": "No", "contract": "Month-to-month",
        "paperless_billing": "Yes", "payment_method": "Electronic check", "monthly_charges": 84.5,
        "total_charges": 410.0}}}


class OfferDecision(BaseModel):
    offer_id: str
    name: str
    eligible: bool
    reason: str
    uplift: Optional[float] = None
    est_gain: Optional[float] = None
    est_cost: Optional[float] = None
    est_net: Optional[float] = None


class Decision(BaseModel):
    customer_id: Optional[str] = None
    p_churn: float
    segment: str
    n_eligible: int
    best_offer: str
    best_uplift: float
    best_net: float
    offers: list[OfferDecision]
    recommendation: str


class OptimizeRequest(BaseModel):
    budget: float = Field(gt=0, examples=[10000])
    strategy: Strategy = "uplift_optimal"
    max_customers: Optional[int] = Field(default=None, gt=0, description="cap on customers contacted")
    min_roi: float = Field(default=0.0, ge=0, description="minimum expected ROI (net/cost) per assignment")
    split: Literal["test", "train", "all"] = "test"
    persist: bool = False
    compare: bool = True
    evaluate: bool = Field(default=True, description="doubly-robust off-policy evaluation on held-out data")
    max_rows: int = Field(default=500, gt=0, le=10000)


class ExperimentRequest(BaseModel):
    strategy: Strategy = "uplift_optimal"
    budget: float = Field(gt=0, examples=[10000])
    n_sims: int = Field(default=200, ge=10, le=2000)
    seed: int = 42
    persist: bool = False


class ExperimentRow(BaseModel):
    customer_id: str
    group: Literal["treatment", "control"]
    churned: Literal[0, 1]
    offer_id: Optional[str] = None


class AnalyzeRequest(BaseModel):
    rows: list[ExperimentRow] = Field(min_length=10)
    persist: bool = False

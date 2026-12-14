"""Cleaning, train/test split and feature engineering for the IBM Telco dataset."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

# Known category levels (used to guarantee identical feature columns at training and inference time
# and to validate API payloads).
LEVELS: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "partner": ["Yes", "No"],
    "dependents": ["Yes", "No"],
    "phone_service": ["Yes", "No"],
    "paperless_billing": ["Yes", "No"],
    "multiple_lines": ["No phone service", "No", "Yes"],
    "internet_service": ["DSL", "Fiber optic", "No"],
    "online_security": ["Yes", "No", "No internet service"],
    "online_backup": ["Yes", "No", "No internet service"],
    "device_protection": ["Yes", "No", "No internet service"],
    "tech_support": ["Yes", "No", "No internet service"],
    "streaming_tv": ["Yes", "No", "No internet service"],
    "streaming_movies": ["Yes", "No", "No internet service"],
    "contract": ["Month-to-month", "One year", "Two year"],
    "payment_method": [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)",
    ],
}

YES_NO_COLS = [
    "partner", "dependents", "phone_service", "paperless_billing", "online_security",
    "online_backup", "device_protection", "tech_support", "streaming_tv", "streaming_movies",
]
ADDON_COLS = [
    "online_security", "online_backup", "device_protection", "tech_support",
    "streaming_tv", "streaming_movies",
]
ONEHOT_COLS = ["internet_service", "contract", "payment_method", "multiple_lines"]

CUSTOMER_COLUMNS = [
    "customer_id", "gender", "senior_citizen", "partner", "dependents", "tenure", "phone_service",
    "multiple_lines", "internet_service", "online_security", "online_backup", "device_protection",
    "tech_support", "streaming_tv", "streaming_movies", "contract", "paperless_billing",
    "payment_method", "monthly_charges", "total_charges",
]


def to_snake(name: str) -> str:
    if name == "customerID":
        return "customer_id"
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return s.lower()


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def load_raw(path=config.DATA_RAW) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a tidy frame with snake_case columns and a binary `churn` label."""
    df = raw.copy()
    df.columns = [to_snake(c) for c in df.columns]
    # 11 blank TotalCharges values: all are brand-new customers (tenure == 0) -> 0.0
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
    blank = df["total_charges"].isna()
    df.loc[blank, "total_charges"] = 0.0
    if "churn" in df.columns:
        df["churn"] = (df["churn"] == "Yes").astype(int)
    df["senior_citizen"] = df["senior_citizen"].astype(int)
    df["tenure"] = df["tenure"].astype(int)
    for col, levels in LEVELS.items():
        bad = set(df[col].unique()) - set(levels)
        if bad:
            raise ValueError(f"Unexpected levels in {col}: {bad}")
    if df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer_id values")
    return df


def add_split(df: pd.DataFrame, seed: int = config.SEED, test_size: float = config.TEST_SIZE) -> pd.DataFrame:
    """Stratified (on churn) train/test assignment; persisted so every stage uses the same split."""
    df = df.copy()
    train_idx, _ = train_test_split(df.index, test_size=test_size, stratify=df["churn"], random_state=seed)
    df["split"] = "test"
    df.loc[train_idx, "split"] = "train"
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric feature matrix. Deterministic columns (independent of the data passed in)."""
    X = pd.DataFrame(index=df.index)
    X["senior_citizen"] = df["senior_citizen"].astype(int)
    X["gender_male"] = (df["gender"] == "Male").astype(int)
    for c in YES_NO_COLS:
        X[c] = (df[c] == "Yes").astype(int)
    X["tenure"] = df["tenure"].astype(float)
    X["monthly_charges"] = df["monthly_charges"].astype(float)
    X["total_charges"] = df["total_charges"].astype(float)
    for col in ONEHOT_COLS:
        for lv in LEVELS[col]:
            X[f"{col}__{_slug(lv)}"] = (df[col] == lv).astype(int)
    # engineered
    X["has_internet"] = (df["internet_service"] != "No").astype(int)
    X["num_addons"] = sum((df[c] == "Yes").astype(int) for c in ADDON_COLS)
    X["autopay"] = df["payment_method"].str.contains("automatic").astype(int)
    safe_tenure = df["tenure"].clip(lower=1)
    avg_spend = df["total_charges"] / safe_tenure
    X["price_drift"] = np.where(df["tenure"] > 0, df["monthly_charges"] - avg_spend, 0.0)
    X["is_new_customer"] = (df["tenure"] <= 6).astype(int)
    X["charge_per_addon"] = df["monthly_charges"] / (1 + X["num_addons"])
    return X.astype(float)


def normalize_payload(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare API payloads (no churn label; total_charges optional)."""
    df = df.copy()
    if "total_charges" not in df.columns or df["total_charges"].isna().any():
        approx = df["tenure"] * df["monthly_charges"]
        df["total_charges"] = df.get("total_charges", pd.Series(np.nan, index=df.index)).fillna(approx)
    return df

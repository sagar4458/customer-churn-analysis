"""
Feature engineering — all transformations live here so train and inference
stay perfectly consistent.  Import `build_pipeline` to get an unfitted
sklearn ColumnTransformer ready to be fit on training data.

Changes from v1:
  - OrdinalEncoder → OneHotEncoder for nominal categoricals
    (internet_service, contract, payment_method have no natural order)
  - Added 5 business-meaningful interaction / derived features
  - `get_feature_names_after_transform` helper to build correct SHAP labels
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ── Column groups ─────────────────────────────────────────────────────────────

NUMERIC_COLS = [
    "tenure_months", "monthly_charges", "total_charges",
    # derived
    "add_on_count", "arpu_per_tenure",
    "premium_service_count", "charge_per_service",
]

BINARY_COLS = [
    "senior_citizen", "partner", "dependents",
    "phone_service", "multiple_lines",
    "online_security", "online_backup", "device_protection",
    "tech_support", "streaming_tv", "streaming_movies",
    "paperless_billing",
    # derived binary flags
    "long_contract", "auto_pay",
    "fiber_mtm_risk", "high_charge_new_customer",
]

# Nominal categoricals — OneHotEncoded (no natural order)
CATEGORICAL_COLS = ["internet_service", "contract", "payment_method"]

TARGET_COL = "churn"
DROP_COLS  = ["customer_id"]


# ── Feature engineering ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add domain-informed derived columns to df.
    Safe to call on both train and inference rows.
    """
    out = df.copy()

    # ── Original 4 ────────────────────────────────────────────────────────────

    add_on_cols = [
        "online_security", "online_backup", "device_protection",
        "tech_support", "streaming_tv", "streaming_movies",
    ]
    out["add_on_count"] = out[add_on_cols].sum(axis=1)

    # Loyalty-adjusted ARPU — high value for new high-bill customers → risk
    out["arpu_per_tenure"] = (
        out["monthly_charges"] / (out["tenure_months"] + 1)
    )

    out["long_contract"] = (out["contract"] == "Two year").astype(int)

    auto_pay_methods = {"Bank transfer (automatic)", "Credit card (automatic)"}
    out["auto_pay"] = out["payment_method"].isin(auto_pay_methods).astype(int)

    # ── New interaction features ───────────────────────────────────────────────

    # 1. Fiber optic + Month-to-month = known highest-churn combo
    out["fiber_mtm_risk"] = (
        (out["internet_service"] == "Fiber optic")
        & (out["contract"] == "Month-to-month")
    ).astype(int)

    # 2. Premium (security/support) services used — stickiness signal
    premium_cols = ["online_security", "online_backup", "device_protection", "tech_support"]
    out["premium_service_count"] = out[premium_cols].sum(axis=1)

    # 3. High monthly charge AND brand-new customer → churn hotspot
    out["high_charge_new_customer"] = (
        (out["monthly_charges"] > 65) & (out["tenure_months"] < 12)
    ).astype(int)

    # 4. Charge per add-on service (value perception)
    out["charge_per_service"] = (
        out["monthly_charges"] / (out["add_on_count"] + 1)
    )

    return out


# ── Pipeline builder ──────────────────────────────────────────────────────────

def build_pipeline() -> ColumnTransformer:
    """Return an unfitted ColumnTransformer ready to fit on training data."""

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
    ])

    bin_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
    ])

    # OneHotEncoder — correct for nominal categoricals with no order
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            drop="if_binary",          # drop redundant column when only 2 cats
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe,  NUMERIC_COLS),
            ("bin", bin_pipe,  BINARY_COLS),
            ("cat", cat_pipe,  CATEGORICAL_COLS),
        ],
        remainder="drop",
    )

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """
    Return the feature names in the order produced by the fitted
    ColumnTransformer.  Works after `.fit()` has been called.
    """
    names: list[str] = []

    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            # Pipeline wrapping encoder
            names.extend(
                [str(n) for n in transformer.get_feature_names_out(cols)]
            )
        else:
            names.extend(cols)

    return names


def load_raw(path: str | None = None) -> pd.DataFrame:
    from pathlib import Path
    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "customers.csv"
    return pd.read_csv(path)

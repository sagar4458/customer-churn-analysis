from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT    = Path(__file__).resolve().parent.parent
OUT_CSV = ROOT / "data" / "customers.csv"

MIRROR_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)


def download_and_preprocess() -> pd.DataFrame:
    """Download the Telco dataset and normalise it to the project schema."""
    print(f"  Downloading from:\n    {MIRROR_URL}")
    raw = pd.read_csv(MIRROR_URL)
    print(f"  Downloaded {len(raw):,} rows × {len(raw.columns)} columns")

    df = pd.DataFrame()

    # ── IDs ──────────────────────────────────────────────────────────────────
    df["customer_id"] = raw["customerID"]

    # ── Demographics ─────────────────────────────────────────────────────────
    df["tenure_months"]  = raw["tenure"].astype(int)
    df["senior_citizen"] = raw["SeniorCitizen"].astype(int)          # already 0/1
    df["partner"]        = (raw["Partner"] == "Yes").astype(int)
    df["dependents"]     = (raw["Dependents"] == "Yes").astype(int)

    # ── Phone ────────────────────────────────────────────────────────────────
    df["phone_service"]  = (raw["PhoneService"] == "Yes").astype(int)
    # "No phone service" → 0
    df["multiple_lines"] = (raw["MultipleLines"] == "Yes").astype(int)

    # ── Internet ─────────────────────────────────────────────────────────────
    # Map "No" → "None" to stay consistent with synthetic-data vocabulary
    df["internet_service"] = raw["InternetService"].replace({"No": "None"})

    # Add-on services: "No internet service" or "No" → 0, "Yes" → 1
    def _binary_service(col: str) -> pd.Series:
        return (raw[col] == "Yes").astype(int)

    df["online_security"]    = _binary_service("OnlineSecurity")
    df["online_backup"]      = _binary_service("OnlineBackup")
    df["device_protection"]  = _binary_service("DeviceProtection")
    df["tech_support"]       = _binary_service("TechSupport")
    df["streaming_tv"]       = _binary_service("StreamingTV")
    df["streaming_movies"]   = _binary_service("StreamingMovies")

    # ── Contract & Billing ───────────────────────────────────────────────────
    df["contract"]          = raw["Contract"]          # Month-to-month / One year / Two year
    df["paperless_billing"] = (raw["PaperlessBilling"] == "Yes").astype(int)
    df["payment_method"]    = raw["PaymentMethod"]

    # ── Charges ──────────────────────────────────────────────────────────────
    df["monthly_charges"] = raw["MonthlyCharges"].astype(float).round(2)

    # TotalCharges has a few blank strings for new customers (tenure=0)
    total = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    # Fill with monthly_charges for brand-new accounts
    total = total.fillna(df["monthly_charges"])
    df["total_charges"] = total.round(2)

    # ── Target ───────────────────────────────────────────────────────────────
    df["churn"] = (raw["Churn"] == "Yes").astype(int)

    churn_rate = df["churn"].mean()
    print(f"  Churn rate : {churn_rate:.1%}")
    print(f"  Schema     : {list(df.columns)}")

    return df


def main():
    try:
        df = download_and_preprocess()
    except Exception as exc:
        print(f"\n  ERROR: Could not download dataset — {exc}")
        print("  Check your internet connection or download manually from:")
        print(f"    {MIRROR_URL}")
        sys.exit(1)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n  Saved → {OUT_CSV}  ({len(df):,} rows)")


if __name__ == "__main__":
    main()

"""
Generates a realistic synthetic telecom customer dataset.
Run this if you don't have real data — it mimics real-world patterns.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(seed=42)


def generate_dataset(n_customers: int = 5000) -> pd.DataFrame:
    # --- Demographic & Account ---
    tenure_months = RNG.integers(1, 73, n_customers)
    senior_citizen = RNG.choice([0, 1], n_customers, p=[0.84, 0.16])
    partner = RNG.choice([0, 1], n_customers, p=[0.52, 0.48])
    dependents = RNG.choice([0, 1], n_customers, p=[0.70, 0.30])

    # --- Services ---
    phone_service = RNG.choice([0, 1], n_customers, p=[0.10, 0.90])
    multiple_lines = np.where(
        phone_service == 0, 0, RNG.choice([0, 1], n_customers, p=[0.54, 0.46])
    )
    internet_service = RNG.choice(
        ["None", "DSL", "Fiber optic"], n_customers, p=[0.22, 0.35, 0.43]
    )
    online_security = np.where(
        internet_service == "None", 0, RNG.choice([0, 1], n_customers, p=[0.58, 0.42])
    )
    online_backup = np.where(
        internet_service == "None", 0, RNG.choice([0, 1], n_customers, p=[0.55, 0.45])
    )
    device_protection = np.where(
        internet_service == "None", 0, RNG.choice([0, 1], n_customers, p=[0.56, 0.44])
    )
    tech_support = np.where(
        internet_service == "None", 0, RNG.choice([0, 1], n_customers, p=[0.59, 0.41])
    )
    streaming_tv = np.where(
        internet_service == "None", 0, RNG.choice([0, 1], n_customers, p=[0.55, 0.45])
    )
    streaming_movies = np.where(
        internet_service == "None", 0, RNG.choice([0, 1], n_customers, p=[0.55, 0.45])
    )

    # --- Contract & Billing ---
    contract = RNG.choice(
        ["Month-to-month", "One year", "Two year"],
        n_customers,
        p=[0.55, 0.21, 0.24],
    )
    paperless_billing = RNG.choice([0, 1], n_customers, p=[0.41, 0.59])
    payment_method = RNG.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        n_customers,
        p=[0.34, 0.22, 0.22, 0.22],
    )

    # Monthly charges depend on services
    base_charge = 20.0
    fiber_surcharge = np.where(internet_service == "Fiber optic", 35, 0)
    dsl_surcharge = np.where(internet_service == "DSL", 15, 0)
    extras = (
        multiple_lines * 10
        + online_security * 7
        + online_backup * 7
        + device_protection * 7
        + tech_support * 7
        + streaming_tv * 8
        + streaming_movies * 8
    )
    monthly_charges = (
        base_charge + fiber_surcharge + dsl_surcharge + extras
        + RNG.normal(0, 3, n_customers)
    ).clip(18, 120)
    total_charges = monthly_charges * tenure_months + RNG.normal(0, 20, n_customers)

    # --- Churn label (realistic correlations) ---
    churn_score = (
        -2.5
        + 0.03 * (monthly_charges - 50)
        - 0.04 * tenure_months
        + 1.2 * (contract == "Month-to-month").astype(float)
        - 0.6 * (contract == "Two year").astype(float)
        + 0.8 * (internet_service == "Fiber optic").astype(float)
        - 0.5 * online_security
        - 0.4 * tech_support
        + 0.5 * (payment_method == "Electronic check").astype(float)
        + 0.3 * senior_citizen
        - 0.3 * partner
        + RNG.normal(0, 0.5, n_customers)
    )
    churn_prob = 1 / (1 + np.exp(-churn_score))
    churn = (RNG.random(n_customers) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, n_customers + 1)],
            "tenure_months": tenure_months,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "phone_service": phone_service,
            "multiple_lines": multiple_lines,
            "internet_service": internet_service,
            "online_security": online_security,
            "online_backup": online_backup,
            "device_protection": device_protection,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies,
            "contract": contract,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges.round(2),
            "total_charges": total_charges.round(2),
            "churn": churn,
        }
    )

    return df


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent.parent / "data" / "customers.csv"
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    churn_rate = df["churn"].mean()
    print(f"Dataset saved → {out_path}")
    print(f"  Rows       : {len(df):,}")
    print(f"  Churn rate : {churn_rate:.1%}")

"""
Inference helpers — loaded once at app startup, reused for every request.

v2 changes:
  - Handles post-OneHotEncoder feature names from metadata
  - SHAP values extracted cleanly from XGBoost TreeExplainer
  - predict() returns calibrated human-readable feature names via LABEL_MAP
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT   = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

# Human-readable labels for SHAP output shown in the UI
LABEL_MAP: dict[str, str] = {
    # Numeric
    "tenure_months":             "Tenure (months)",
    "monthly_charges":           "Monthly Bill ($)",
    "total_charges":             "Total Billed ($)",
    "add_on_count":              "Add-on Services Count",
    "arpu_per_tenure":           "Revenue per Tenure Month",
    "premium_service_count":     "Premium Services Used",
    "charge_per_service":        "Charge per Service",
    # Binary
    "senior_citizen":            "Senior Citizen",
    "partner":                   "Has Partner",
    "dependents":                "Has Dependents",
    "phone_service":             "Phone Service",
    "multiple_lines":            "Multiple Lines",
    "online_security":           "Online Security",
    "online_backup":             "Online Backup",
    "device_protection":         "Device Protection",
    "tech_support":              "Tech Support",
    "streaming_tv":              "Streaming TV",
    "streaming_movies":          "Streaming Movies",
    "paperless_billing":         "Paperless Billing",
    "long_contract":             "Long-Term Contract",
    "auto_pay":                  "Auto-Pay Enabled",
    "fiber_mtm_risk":            "Fiber + Month-to-Month Risk",
    "high_charge_new_customer":  "High Bill / New Customer",
    # OHE categoricals
    "cat__internet_service_DSL":              "Internet: DSL",
    "cat__internet_service_Fiber optic":      "Internet: Fiber Optic",
    "cat__internet_service_None":             "Internet: None",
    "cat__contract_Month-to-month":           "Contract: Month-to-Month",
    "cat__contract_One year":                 "Contract: One Year",
    "cat__contract_Two year":                 "Contract: Two Year",
    "cat__payment_method_Electronic check":   "Payment: Electronic Check",
    "cat__payment_method_Mailed check":       "Payment: Mailed Check",
    "cat__payment_method_Bank transfer (automatic)": "Payment: Bank Transfer",
    "cat__payment_method_Credit card (automatic)":   "Payment: Credit Card",
}


def _human(name: str) -> str:
    """Return a human-readable label for a feature name."""
    # Strip sklearn transformer prefix if present (e.g. num__tenure_months)
    clean = name.split("__")[-1] if "__" in name else name
    return LABEL_MAP.get(name, LABEL_MAP.get(clean, clean.replace("_", " ").title()))


class ChurnPredictor:
    """Thin wrapper around the trained XGBoost pipeline + SHAP explainer."""

    def __init__(self):
        self.pipeline     = joblib.load(MODELS / "pipeline.pkl")
        self.explainer    = joblib.load(MODELS / "shap_explainer.pkl")
        self.preprocessor = joblib.load(MODELS / "preprocessor.pkl")

        with open(MODELS / "metadata.json") as f:
            self.meta = json.load(f)

        self.feature_cols      = self.meta["feature_cols"]
        self.all_feature_names = self.meta["all_feature_names"]

    # ── Core predict ──────────────────────────────────────────────────────────

    def predict(self, customer: dict[str, Any]) -> dict[str, Any]:
        """Return churn probability + top SHAP drivers for one customer."""
        from features import engineer_features

        row = pd.DataFrame([customer])
        row = engineer_features(row)
        X   = row[self.feature_cols]

        prob      = float(self.pipeline.predict_proba(X)[0, 1])
        label     = int(prob >= 0.5)
        risk_tier = _risk_tier(prob)

        # SHAP
        X_transformed = self.preprocessor.transform(X)
        shap_vals     = self.explainer.shap_values(X_transformed, check_additivity=False)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif hasattr(shap_vals, "ndim") and shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]

        shap_vals = np.array(shap_vals).flatten()

        # Align lengths (safety guard)
        names = self.all_feature_names
        min_len = min(len(names), len(shap_vals))
        names     = names[:min_len]
        shap_vals = shap_vals[:min_len]

        drivers = sorted(
            [
                {
                    "feature": _human(name),
                    "feature_raw": name,
                    "shap": round(float(val), 4),
                }
                for name, val in zip(names, shap_vals)
            ],
            key=lambda d: abs(d["shap"]),
            reverse=True,
        )[:8]

        return {
            "churn_probability": round(prob, 4),
            "churn_label":       label,
            "risk_tier":         risk_tier,
            "top_drivers":       drivers,
        }

    # ── Batch predict ─────────────────────────────────────────────────────────

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        from features import engineer_features
        df = engineer_features(df.copy())
        X  = df[self.feature_cols]

        probs  = self.pipeline.predict_proba(X)[:, 1]
        labels = (probs >= 0.5).astype(int)

        df["churn_probability"] = probs.round(4)
        df["churn_label"]       = labels
        df["risk_tier"]         = [_risk_tier(p) for p in probs]
        return df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


# Singleton
_predictor: ChurnPredictor | None = None


def get_predictor() -> ChurnPredictor:
    global _predictor
    if _predictor is None:
        _predictor = ChurnPredictor()
    return _predictor

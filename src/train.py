"""
Train the churn prediction model.

Usage:
    python src/train.py [--trials N] [--no-tune]

What it does:
  1.  Downloads real Telco data if customers.csv is missing or synthetic
  2.  Engineers features (v2 — richer feature set)
  3.  Tunes XGBoost hyperparameters with Optuna (default 40 trials)
  4.  Fits final model on full training set
  5.  Evaluates on held-out test split (classification report, ROC-AUC,
      PR-AUC, F1, confusion matrix)
  6.  Computes SHAP values
  7.  Saves pipeline + preprocessor + SHAP explainer + metadata to models/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT   = Path(__file__).resolve().parent.parent
DATA   = ROOT / "data" / "customers.csv"
MODELS = ROOT / "models"

sys.path.insert(0, str(ROOT / "src"))


# ── Helpers ───────────────────────────────────────────────────────────────────

def _banner(msg: str) -> None:
    width = 64
    print("\n" + "─" * width)
    print(f"  {msg}")
    print("─" * width)


def _is_synthetic(csv_path: Path) -> bool:
    """Heuristic: real Telco data has customer IDs like '7590-VHVEG'."""
    try:
        row = pd.read_csv(csv_path, nrows=1)
        cid = str(row["customer_id"].iloc[0])
        return cid.startswith("CUST-")
    except Exception:
        return False


# ── Optuna objective ──────────────────────────────────────────────────────────

def _objective(trial: optuna.Trial, X_tr, y_tr, scale_pos_weight: float) -> float:
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 200, 800),
        "max_depth":         trial.suggest_int("max_depth", 3, 8),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
        "gamma":             trial.suggest_float("gamma", 0.0, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1.0, 8.0),
        "scale_pos_weight":  scale_pos_weight,
        "eval_metric":       "aucpr",
        "use_label_encoder": False,
        "random_state":      42,
        "n_jobs":            -1,
    }

    model = XGBClassifier(**params)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
    return float(scores.mean())


# ── Main ──────────────────────────────────────────────────────────────────────

def train(n_trials: int = 40, skip_tuning: bool = False) -> None:
    t0 = time.time()

    # 1 ── Data ----------------------------------------------------------------
    _banner("Loading data")

    need_download = not DATA.exists() or _is_synthetic(DATA)
    if need_download:
        print("  Real dataset not found — downloading IBM Telco Churn dataset …")
        from download_data import main as dl_main
        dl_main()

    df = pd.read_csv(DATA)
    print(f"  Rows: {len(df):,}  |  Churn rate: {df['churn'].mean():.1%}")

    # 2 ── Feature engineering -------------------------------------------------
    _banner("Engineering features")
    from features import (
        BINARY_COLS,
        CATEGORICAL_COLS,
        NUMERIC_COLS,
        build_pipeline,
        engineer_features,
        get_feature_names,
    )

    df = engineer_features(df)

    feature_cols = NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS
    X = df[feature_cols]
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")
    print(f"  Features: {len(feature_cols)}")

    # 3 ── Preprocessor --------------------------------------------------------
    _banner("Building preprocessor")
    preprocessor = build_pipeline()
    X_train_t = preprocessor.fit_transform(X_train, y_train)
    X_test_t  = preprocessor.transform(X_test)

    all_feature_names = get_feature_names(preprocessor)
    print(f"  Post-transform features: {len(all_feature_names)}")

    # scale_pos_weight = negatives / positives (handles class imbalance)
    neg, pos  = int((y_train == 0).sum()), int((y_train == 1).sum())
    scale_pos = round(neg / pos, 2)
    print(f"  scale_pos_weight: {scale_pos:.2f}  (neg={neg:,}  pos={pos:,})")

    # 4 ── Hyperparameter tuning -----------------------------------------------
    if skip_tuning:
        _banner("Skipping Optuna — using default params")
        best_params = {
            "n_estimators": 400, "max_depth": 5, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3,
            "gamma": 0.1, "reg_alpha": 0.5, "reg_lambda": 2.0,
        }
    else:
        _banner(f"Optuna hyperparameter tuning ({n_trials} trials)")
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(
            lambda trial: _objective(trial, X_train_t, y_train, scale_pos),
            n_trials=n_trials,
            show_progress_bar=True,
        )
        best_params = study.best_params
        print(f"\n  Best CV ROC-AUC : {study.best_value:.4f}")
        print(f"  Best params     : {best_params}")

    # 5 ── Final model ---------------------------------------------------------
    _banner("Fitting final model")

    model = XGBClassifier(
        **best_params,
        scale_pos_weight = scale_pos,
        eval_metric      = "aucpr",
        use_label_encoder= False,
        random_state     = 42,
        n_jobs           = -1,
    )
    model.fit(
        X_train_t, y_train,
        eval_set=[(X_test_t, y_test)],
        verbose=False,
    )

    # Wrap in full pipeline for clean inference
    full_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model",        model),
    ])

    # 6 ── Evaluation ----------------------------------------------------------
    _banner("Test set evaluation")
    y_pred  = model.predict(X_test_t)
    y_proba = model.predict_proba(X_test_t)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc  = average_precision_score(y_test, y_proba)
    f1      = f1_score(y_test, y_pred)
    cm      = confusion_matrix(y_test, y_pred).tolist()

    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print(f"  PR-AUC   : {pr_auc:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))
    print(f"  Confusion matrix:\n  {np.array(cm)}")

    # CV on final params (informational)
    cv_scores = cross_val_score(
        model, X_train_t, y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="roc_auc", n_jobs=-1,
    )
    print(f"\n  5-fold CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 7 ── SHAP ----------------------------------------------------------------
    _banner("Computing SHAP values")

    bg_idx = np.random.default_rng(42).choice(
        len(X_train_t), size=min(500, len(X_train_t)), replace=False
    )
    background = X_train_t[bg_idx]

    explainer = shap.TreeExplainer(
        model,
        data=background,
        feature_perturbation="interventional",
    )

    shap_sample_idx = np.random.default_rng(42).choice(
        len(X_test_t), size=min(400, len(X_test_t)), replace=False
    )
    shap_values = explainer.shap_values(
        X_test_t[shap_sample_idx],
        check_additivity=False,
    )

    # Handle both list-form and ndarray-form shap outputs
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif hasattr(shap_values, "ndim") and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    mean_shap = np.abs(shap_values).mean(axis=0)

    # Guard: if OHE expanded columns, truncate/pad to match names list
    n_names = len(all_feature_names)
    n_shap  = len(mean_shap)
    if n_shap != n_names:
        print(f"  ⚠ SHAP dim mismatch ({n_shap} vs {n_names}) — truncating to min")
        min_len         = min(n_names, n_shap)
        all_feature_names = all_feature_names[:min_len]
        mean_shap         = mean_shap[:min_len]

    importance_dict = dict(zip(all_feature_names, mean_shap.tolist()))
    sorted_importance = dict(
        sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    )

    print("  Top 10 features by mean |SHAP|:")
    for feat, val in list(sorted_importance.items())[:10]:
        bar = "█" * int(val * 500)
        print(f"    {feat:<35} {val:.4f}  {bar}")

    # 8 ── Persist -------------------------------------------------------------
    _banner("Saving artifacts")
    MODELS.mkdir(parents=True, exist_ok=True)

    joblib.dump(full_pipeline, MODELS / "pipeline.pkl")
    joblib.dump(explainer,     MODELS / "shap_explainer.pkl")
    joblib.dump(preprocessor,  MODELS / "preprocessor.pkl")

    meta = {
        "feature_cols":        feature_cols,
        "all_feature_names":   all_feature_names,
        "roc_auc":             round(roc_auc, 4),
        "pr_auc":              round(pr_auc, 4),
        "f1_score":            round(f1, 4),
        "confusion_matrix":    cm,
        "cv_roc_auc_mean":     round(float(cv_scores.mean()), 4),
        "cv_roc_auc_std":      round(float(cv_scores.std()), 4),
        "churn_rate":          round(float(y.mean()), 4),
        "n_train":             int(len(X_train)),
        "n_test":              int(len(X_test)),
        "n_features_raw":      len(feature_cols),
        "n_features_encoded":  len(all_feature_names),
        "best_params":         best_params,
        "shap_importance":     sorted_importance,
    }
    with open(MODELS / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n  All artifacts saved to {MODELS}/")
    print(f"  Total training time: {elapsed:.1f}s\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ChurnIQ model")
    parser.add_argument("--trials",   type=int,  default=40,    help="Optuna trials (default 40)")
    parser.add_argument("--no-tune",  action="store_true",       help="Skip tuning, use default params")
    args = parser.parse_args()

    train(n_trials=args.trials, skip_tuning=args.no_tune)

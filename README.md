# ChurnIQ

A telecom customer churn prediction tool I built to learn how ML models can be made explainable and actually useful — not just a notebook that spits out an accuracy number.

The idea is simple: given a customer's profile (contract type, services, billing, tenure), the model tells you how likely they are to churn, and *why* — using SHAP to break down which factors pushed the score up or down.

---

## Background

Started this as a side project to get hands-on with the full ML pipeline — data → features → training → serving. The v1 used a Random Forest on synthetic data which honestly felt fake. v2 switched to XGBoost with real IBM Telco data and Optuna tuning, which made a noticeable difference in how the predictions feel.

---

## Results

Trained on the real IBM Telco Customer Churn dataset (~7,043 customers, 26.5% churn rate), split into 5,634 training / 1,409 test rows.

| Metric | Score |
|---|---|
| ROC-AUC | 0.847 |
| PR-AUC | 0.660 |
| F1 Score | 0.639 |
| 5-fold CV ROC-AUC | 0.850 ± 0.011 |

The tight gap between the single test-set ROC-AUC (0.847) and the 5-fold cross-validated mean (0.850 ± 0.011) is a good sign — the model isn't overfitting to one lucky split, and performance stays stable across folds.

**Confusion matrix (test set, 1,409 customers):**

| | Predicted: No Churn | Predicted: Churn |
|---|---|---|
| **Actual: No Churn** | 759 | 276 |
| **Actual: Churn** | 69 | 305 |

**Top features by mean \|SHAP\| value:**
1. `arpu_per_tenure` (average revenue per user, normalized by tenure)
2. `contract_Month-to-month`
3. `long_contract` (derived flag)
4. `fiber_mtm_risk` (fiber + month-to-month interaction)
5. `monthly_charges`

Unsurprisingly, contract length and billing behavior dominate the churn signal — customers on month-to-month contracts with high per-tenure revenue are the highest-risk segment, which lines up with how churn actually plays out in subscription businesses.

Hyperparameters were tuned via Optuna (40 trials): the final model uses 437 estimators, max depth 3, and a low learning rate (~0.0165) — a wide, shallow, slow-learning ensemble, which tends to generalize better than a few deep trees on tabular data like this.

---

## Screenshots

**Single Customer — Churn Dashboard**
![Customer churn dashboard](screenshots/customer%20churn%20dashboard.png)

**Single Customer — SHAP Breakdown**
![Customer churn dashboard 2](screenshots/customer%20churn%20dashboard_2.png)

**Batch CSV Analysis** — upload a CSV, get risk distribution across all customers
![Batch CSV Analysis](screenshots/Batch%20CSV%20Analysis.png)

**Model Insights** — global feature importance ranked by mean |SHAP|
![Model insights](screenshots/model%20insights.png)

---

## Project structure

```
churn_project/
├── src/
│   ├── download_data.py   # pulls the real IBM Telco dataset from GitHub
│   ├── generate_data.py   # synthetic data fallback (kept for reference)
│   ├── features.py        # feature engineering + sklearn ColumnTransformer
│   ├── train.py           # XGBoost training with Optuna tuning
│   └── predict.py         # inference wrapper used by the web app
├── app/
│   ├── main.py            # FastAPI backend
│   ├── templates/
│   │   └── index.html     # single-page dashboard
│   └── static/
│       ├── css/style.css
│       └── js/app.js
├── data/                  # customers.csv lands here after download
├── models/                # trained model + SHAP explainer saved here
├── screenshots/           # app screenshots used in this README
├── run.bat                # one-click setup for Windows
└── requirements.txt
```

---

## Getting started

### Install

```bash
pip install -r requirements.txt
```

### Train the model

This downloads the real Telco dataset (~7k rows), runs Optuna for 40 trials to tune hyperparameters, fits the final XGBoost model, and saves everything to `models/`.

```bash
python src/train.py
```

Takes about 3–5 minutes with tuning. If you just want to verify things work quickly:

```bash
python src/train.py --no-tune
```

That skips Optuna and uses sensible defaults — done in ~30 seconds.

### Start the app

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**

Or on Windows, just double-click `run.bat` — it handles all three steps.

---

## What the app does

**Single customer** — fill out the form (tenure, contract, services, billing) and hit analyse. You get a churn probability gauge, a risk tier (Low / Medium / High), the top 8 factors driving that score with SHAP bars, and a plain-English recommendation.

**Batch CSV** — upload a CSV of customers, get back a risk breakdown table with a donut chart showing the distribution.

**Model insights** — see ROC-AUC, PR-AUC, F1, the confusion matrix, and global feature importance ranked by mean |SHAP|.

---

## Bringing your own data

Drop your CSV at `data/customers.csv` and re-run training. It needs these columns:

```
customer_id, tenure_months, senior_citizen (0/1), partner (0/1), dependents (0/1),
phone_service (0/1), multiple_lines (0/1),
internet_service (None / DSL / Fiber optic),
online_security, online_backup, device_protection,
tech_support, streaming_tv, streaming_movies  (all 0/1),
contract (Month-to-month / One year / Two year),
paperless_billing (0/1),
payment_method (Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic)),
monthly_charges (float), total_charges (float),
churn (0/1)  ← only needed for training
```

---

## Stack

- **XGBoost** — gradient boosting, handles imbalanced classes via `scale_pos_weight`
- **Optuna** — Bayesian hyperparameter search
- **SHAP** — TreeExplainer for fast, exact feature attribution
- **scikit-learn** — preprocessing pipeline (StandardScaler + OneHotEncoder)
- **FastAPI + Uvicorn** — async backend, easy to deploy
- **Vanilla JS + CSS** — no npm, no build step

---

## API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/` | The dashboard |
| `GET` | `/api/health` | Check if model is loaded |
| `GET` | `/api/metadata` | Model stats + SHAP importance |
| `POST` | `/api/predict` | Single prediction (JSON) |
| `POST` | `/api/predict-csv` | Batch prediction (CSV upload) |

---

## Notes

- The `generate_data.py` file is still there if you want to experiment with synthetic data — it wasn't deleted, just not the default anymore.
- Model artifacts are large (~30MB for the SHAP explainer) so they're gitignored by default.
- For anything beyond local use, stick it behind nginx with `--workers 4`. The app is stateless so it scales fine.

---

## Author

**Gullinkala Mouli Sagar**
[GitHub](https://github.com/sagar4458) · [LinkedIn](https://www.linkedin.com/in/g-mouli-sagar-389621205/)

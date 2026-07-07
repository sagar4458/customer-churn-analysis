"""
FastAPI application — Customer Churn Intelligence Platform.

Run with:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

ROOT    = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

app = FastAPI(
    title="ChurnIQ",
    description="Predict and explain customer churn with XGBoost + SHAP",
    version="2.0.0",
)

BASE_DIR = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# ── Lazy-load predictor ───────────────────────────────────────────────────────

_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        from predict import ChurnPredictor
        _predictor = ChurnPredictor()
    return _predictor


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/health")
async def health():
    meta_path = ROOT / "models" / "metadata.json"
    if not meta_path.exists():
        return JSONResponse({"status": "no_model", "message": "Run python src/train.py first"}, status_code=503)
    return {"status": "ok"}


@app.get("/api/metadata")
async def metadata():
    meta_path = ROOT / "models" / "metadata.json"
    if not meta_path.exists():
        raise HTTPException(status_code=503, detail="Model not trained yet. Run: python src/train.py")
    with open(meta_path) as f:
        return json.load(f)


@app.post("/api/predict")
async def predict(request: Request):
    try:
        body = await request.json()
        predictor = get_predictor()
        result = predictor.predict(body)
        return JSONResponse(result)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not found. Run: python src/train.py")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/api/predict-csv")
async def predict_csv(file: UploadFile = File(...)):
    if not (file.filename or "").endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        required = ["tenure_months", "monthly_charges", "contract", "internet_service", "payment_method"]
        missing  = [c for c in required if c not in df.columns]
        if missing:
            raise HTTPException(status_code=422, detail=f"Missing columns: {missing}")

        if "customer_id" not in df.columns:
            df.insert(0, "customer_id", [f"ROW-{i+1:04d}" for i in range(len(df))])

        predictor  = get_predictor()
        result_df  = predictor.predict_batch(df)

        summary = {
            "total_customers": len(result_df),
            "high_risk":       int((result_df["risk_tier"] == "High").sum()),
            "medium_risk":     int((result_df["risk_tier"] == "Medium").sum()),
            "low_risk":        int((result_df["risk_tier"] == "Low").sum()),
            "avg_churn_prob":  round(float(result_df["churn_probability"].mean()), 4),
            "rows": result_df[[
                "customer_id", "churn_probability", "risk_tier",
                "tenure_months", "monthly_charges", "contract"
            ]].head(100).to_dict(orient="records"),
        }
        return JSONResponse(summary)

    except HTTPException:
        raise
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not found. Run: python src/train.py")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch error: {str(e)}")

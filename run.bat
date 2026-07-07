@echo off
title ChurnIQ Setup
echo.
echo  ================================================
echo   ChurnIQ -- Customer Churn Intelligence Platform
echo  ================================================
echo.

:: Step 1 - Install dependencies
echo  [1/3] Installing dependencies...
pip install xgboost==2.0.3 optuna==3.6.1 --quiet
if errorlevel 1 (
    echo  ERROR: pip install failed. Make sure Python is installed.
    pause
    exit /b 1
)
echo  Done.
echo.

:: Step 2 - Download real data + train model
echo  [2/3] Downloading real Telco dataset and training model...
echo        This will take 3-6 minutes (Optuna tuning 40 trials).
echo        Use --no-tune flag to skip tuning and train in ~30 seconds.
echo.
cd /d "%~dp0"
python src/train.py
if errorlevel 1 (
    echo  ERROR: Training failed. Check the output above for details.
    pause
    exit /b 1
)
echo.

:: Step 3 - Launch server
echo  [3/3] Starting server at http://localhost:8000
echo        Press Ctrl+C to stop.
echo.
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
pause

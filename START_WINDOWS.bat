@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.13 -m venv .venv
  if errorlevel 1 python -m venv .venv
  if not exist .venv\Scripts\python.exe (echo Install Python 3.13 or use an existing isolated environment. & pause & exit /b 1)
)
.venv\Scripts\python.exe -c "import fastapi, uvicorn, numpy, pandas, scipy, sklearn, h5py, joblib, lightgbm, xgboost" >nul 2>&1
if errorlevel 1 .venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
if errorlevel 1 (echo Dependency installation failed. Check internet and Python version. & pause & exit /b 1)
echo Open http://127.0.0.1:8000 in Chrome. Swagger: http://127.0.0.1:8000/docs
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
pause

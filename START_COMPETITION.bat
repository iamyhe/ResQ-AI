@echo off
setlocal
cd /d "%~dp0"
echo ResQ AI - YRM Competition
if not exist .venv\Scripts\python.exe (
  py -3.13 -m venv .venv
  if errorlevel 1 python -m venv .venv
  if not exist .venv\Scripts\python.exe (echo Install Python 3.13 64-bit. & pause & exit /b 1)
)
.venv\Scripts\python.exe -c "import fastapi, uvicorn, numpy, pandas, scipy, sklearn, h5py, joblib, lightgbm, xgboost, tzdata; assert sklearn.__version__=='1.8.0' and scipy.__version__=='1.17.0'" >nul 2>&1
if errorlevel 1 .venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
if errorlevel 1 (echo Dependency setup failed. Check internet and Python version. & pause & exit /b 1)
echo Open http://127.0.0.1:8011 - Competition
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8011
pause

@echo off
setlocal
cd /d "%~dp0"
if not exist ".runtime\Scripts\python.exe" (
  py -3.13 -m venv .runtime
  if errorlevel 1 goto fail
)
set "PY=.runtime\Scripts\python.exe"
"%PY%" -c "import importlib.metadata as m; assert [m.version(k) for k in ('numpy','pandas','torch')]==['2.3.5','2.2.3','2.10.0+cpu']" 2>nul
if errorlevel 1 (
  "%PY%" -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock
  if errorlevel 1 goto fail
)
"%PY%" -B -m scripts.simulate --mode base --profile normal
if errorlevel 1 goto fail
"%PY%" -B -m scripts.simulate --mode replan --profile large
if errorlevel 1 goto fail
echo Done. See the two output folders in runs.
if not defined STAGE61_BATCH pause
exit /b 0
:fail
echo Stage 61 failed. See README.md and the error above.
if not defined STAGE61_BATCH pause
exit /b 1

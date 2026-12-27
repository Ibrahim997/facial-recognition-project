@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto problem
)
if not exist ".venv\iris-setup-ok" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto problem
  echo Installed> ".venv\iris-setup-ok"
)
echo Open http://127.0.0.1:8000 after startup. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto problem
exit /b 0
:problem
echo Setup failed. Check that Python 3.12 and the py launcher are installed and port 8000 is free.
pause
exit /b 1

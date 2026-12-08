@echo off
rem InspectAI launcher (Windows). Creates .venv on first run, then starts the dashboard.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [InspectAI] Creating virtual environment...
    py -3.11 -m venv .venv || python -m venv .venv
    if errorlevel 1 ( echo [InspectAI] Could not create .venv - is Python 3.11 installed? & exit /b 1 )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 ( echo [InspectAI] Dependency installation failed. & exit /b 1 )
)
if /I "%~1"=="cli" (
    ".venv\Scripts\python.exe" main.py %2 %3 %4 %5 %6 %7 %8 %9
    exit /b %errorlevel%
)
if /I "%~1"=="test" (
    ".venv\Scripts\python.exe" -m pytest --junitxml=outputs/reports/test_results.xml %2 %3 %4 %5
    exit /b %errorlevel%
)
if /I "%~1"=="site" (
    echo [InspectAI] Live dashboard: http://localhost:8600   ^(rebuild with: python tools\build_live_site.py^)
    ".venv\Scripts\python.exe" -m http.server 8600 --bind 127.0.0.1 --directory site
    exit /b %errorlevel%
)
".venv\Scripts\python.exe" -m streamlit run dashboard\app.py

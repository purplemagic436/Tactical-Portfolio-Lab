@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    set PYTHON_CMD=py -3
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set PYTHON_CMD=python
    ) else (
        echo Python 3.11+ was not found on this PC.
        echo Install Python from https://www.python.org/downloads/ and check "Add Python to PATH".
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating local virtual environment...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo Installing dependencies from requirements.txt...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies.
        pause
        exit /b 1
    )
)

if not exist "sim_database.sqlite" if not exist "sim_csvs" (
    echo First-time local setup: building personal research backfills in sim_csvs\...
    ".venv\Scripts\python.exe" build_sim_csvs.py
    if errorlevel 1 (
        echo Warning: backfill build encountered an error; continuing with live data.
    )
)

echo Launching Tactical Portfolio Lab...
".venv\Scripts\python.exe" -m streamlit run main.py
pause

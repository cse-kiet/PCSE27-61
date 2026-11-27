@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==================================================
echo Starting Social Media Depression Detection...
echo ==================================================

:: 1. Check if virtual environment exists and is healthy
if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found. Setting up...
    goto SETUP_VENV
)

:: Test that existing venv actually works (e.g. not invalidated by moving folder or Python update)
"venv\Scripts\python.exe" -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo Existing virtual environment is invalid or points to a moved/missing Python path.
    echo Rebuilding virtual environment to restore compatibility...
    rmdir /s /q venv
    goto SETUP_VENV
)
goto ACTIVATE_VENV

:SETUP_VENV
set "PY_CMD="
where python >nul 2>&1
if not errorlevel 1 (
    set "PY_CMD=python"
) else (
    where py >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=py"
    )
)

if "%PY_CMD%"=="" (
    echo.
    echo ERROR: Python is not installed or not in your PATH.
    echo Please install Python - version 3.10 to 3.12 recommended - from https://www.python.org/
    echo Make sure to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo Creating virtual environment using %PY_CMD%...
%PY_CMD% -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment.
    pause
    exit /b 1
)

echo Activating environment and installing required packages...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul 2>&1
if exist "requirements.txt" (
    pip install -r requirements.txt
)
goto START_APP

:ACTIVATE_VENV
echo Activating virtual environment...
call venv\Scripts\activate.bat

:START_APP
:: Check if port 5000 is already in use
netstat -ano | findstr :5000 | findstr LISTENING >nul 2>&1
if not errorlevel 1 (
    echo NOTE: Port 5000 is already in use by an active process.
    echo Opening browser to existing service at http://127.0.0.1:5000/ ...
    start http://127.0.0.1:5000/
)

echo.
echo ==================================================
echo Initializing ML models ^& clinical screening engine...
echo Please wait 15-20 seconds for modules to load.
echo ==================================================
echo.

:: Launch background health check to open browser only when app is responsive
start /b powershell -ExecutionPolicy Bypass -WindowStyle Hidden -Command "$url = 'http://127.0.0.1:5000/'; for ($i = 0; $i -lt 45; $i++) { Start-Sleep -Seconds 1; try { $res = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 1; if ($res.StatusCode -eq 200) { break } } catch {} }; Start-Process $url" >nul 2>&1

:: Run application
venv\Scripts\python.exe app.py
if errorlevel 1 (
    echo.
    echo ERROR: Application stopped or failed to start.
)

pause

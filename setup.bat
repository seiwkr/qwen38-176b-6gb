@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10+ not found on PATH. Install Python first.
    if "%NOPAUSE%"=="" pause
    exit /b 1
)

python -c "import jinja2, numpy" >nul 2>nul
if errorlevel 1 (
    echo [1/2] Installing required Python packages (jinja2, numpy)...
    python -m pip install jinja2 numpy
    if errorlevel 1 (
        echo [ERROR] pip install failed.
        if "%NOPAUSE%"=="" pause
        exit /b 1
    )
) else (
    echo [1/2] Python packages (jinja2, numpy) already installed.
)

echo [2/2] Downloading Sync-Strata engine, Sync-XS model, and Vision components...
python -X utf8 "%~dp0scripts\download_sync_xs.py" %*
set RC=%ERRORLEVEL%
if %RC% neq 0 (
    echo [ERROR] Download failed with exit code %RC%. Re-run setup.bat to resume.
) else (
    echo.
    echo Setup complete! Run start.bat to launch the server.
)
if "%NOPAUSE%"=="" pause
exit /b %RC%

@echo off
setlocal
cd /d "%~dp0"

set PSARGS=
:parse
if "%~1"=="" goto run
if /I "%~1"=="check" (
    set PSARGS=%PSARGS% -CheckOnly
) else if /I "%~1"=="reconfigure" (
    set PSARGS=%PSARGS% -Reconfigure
) else (
    set PSARGS=%PSARGS% -CudaArch %~1
)
shift
goto parse

:run
where pwsh >nul 2>nul && (set SH=pwsh) || (set SH=powershell)
%SH% -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build_engine.ps1"%PSARGS%
set RC=%ERRORLEVEL%
if "%NOPAUSE%"=="" pause
exit /b %RC%

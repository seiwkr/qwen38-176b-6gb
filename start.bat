@echo off
setlocal
cd /d "%~dp0"

rem ==========================================================================
rem  Sync-XS 6GB Launcher - Default Settings (ASCII only for cmd.exe CP932)
rem  Edit the "set" lines below to change double-click launch defaults.
rem  CLI args (e.g. "start.bat 256k uncensored") override these defaults.
rem ==========================================================================

rem Context length: 32768 (32k) / 65536 (64k, default) / 131072 (128k) / 262144 (256k)
set MAXCONTEXT=65536

rem Uncensored / refusal reduction (Strata control vector): 0 = OFF (default) / 1 = ON
set UNCENSORED=0

rem Default thinking level for API requests without one: empty (auto) / none / low / medium / high
set THINKING=

rem Fast prefill (layer-major): 1 = ON (default) / 0 = OFF
set FASTPREFILL=1

rem Background mode: 0 = Foreground (default, close window or Ctrl+C to stop) / 1 = Background
set BG=0

rem Expert profile path (leave empty for default workload profile)
set PROFILE=

rem --------------------------------------------------------------------------
rem  CLI arguments (override defaults above):
rem    start.bat                  Start with defaults above
rem    start.bat 32k / 64k / 128k / 256k   Override context length
rem    start.bat uncensored       Force refusal reduction ON
rem    start.bat censored         Force refusal reduction OFF
rem    start.bat nothink          Default thinking OFF (none)
rem    start.bat think-low / think-medium / think-high   Default thinking level
rem    start.bat bg / fg          Background / Foreground mode
rem    start.bat status           Check server status
rem    start.bat stop             Stop running server
rem ==========================================================================

set ACTION=start

for %%A in (%*) do (
    if /I "%%~A"=="stop"       set ACTION=stop
    if /I "%%~A"=="status"     set ACTION=status
    if /I "%%~A"=="32k"        set MAXCONTEXT=32768
    if /I "%%~A"=="64k"        set MAXCONTEXT=65536
    if /I "%%~A"=="128k"       set MAXCONTEXT=131072
    if /I "%%~A"=="256k"       set MAXCONTEXT=262144
    if /I "%%~A"=="bg"         set BG=1
    if /I "%%~A"=="fg"         set BG=0
    if /I "%%~A"=="uncensored"   set UNCENSORED=1
    if /I "%%~A"=="censored"     set UNCENSORED=0
    if /I "%%~A"=="nothink"      set THINKING=none
    if /I "%%~A"=="think-none"   set THINKING=none
    if /I "%%~A"=="think-low"    set THINKING=low
    if /I "%%~A"=="think"        set THINKING=medium
    if /I "%%~A"=="think-med"    set THINKING=medium
    if /I "%%~A"=="think-medium" set THINKING=medium
    if /I "%%~A"=="think-high"   set THINKING=high
)

where pwsh >nul 2>nul && (set SH=pwsh) || (set SH=powershell)
set EXTRA_ARGS=
if "%BG%"=="1" set EXTRA_ARGS=%EXTRA_ARGS% -Background
if "%UNCENSORED%"=="1" set EXTRA_ARGS=%EXTRA_ARGS% -Uncensored
if not "%THINKING%"=="" set EXTRA_ARGS=%EXTRA_ARGS% -Thinking "%THINKING%"
if not "%PROFILE%"=="" set EXTRA_ARGS=%EXTRA_ARGS% -Profile "%PROFILE%"

%SH% -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_server.ps1" -Action %ACTION% -MaxContext %MAXCONTEXT% -FastPrefill %FASTPREFILL% %EXTRA_ARGS%
set RC=%ERRORLEVEL%
if "%NOPAUSE%"=="" (
    if not "%ACTION%"=="start" (
        pause
    ) else if "%BG%"=="1" (
        pause
    ) else if not "%RC%"=="0" (
        pause
    )
)
exit /b %RC%

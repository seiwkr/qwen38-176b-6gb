# ab_lenient.ps1 - lenient verification (STRATA_LENIENT_M / STRATA_LENIENT_TAU): chat tokens/window + 7-question suite per setting.
# usage: pwsh scripts\ab_lenient.ps1 -SettingsCsv 1:0.5,2:0.5,2:0.3,3:0.2 -Runs 2
# a setting is "M:TAU" (M=1 is the baseline = off)
param([string]$SettingsCsv = '1:0.5,2:0.5,2:0.3,3:0.2', [int]$Runs = 2)
$Settings = $SettingsCsv.Split(',')
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:NOPAUSE = '1'
foreach ($s in $Settings) {
    $m, $tau = $s.Split(':')
    & .\run_user_fast.bat stop *> $null
    Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep 5
    $env:STRATA_LENIENT_M = $m; $env:STRATA_LENIENT_TAU = $tau
    $null = Start-Job -ScriptBlock { param($r) Set-Location $r; $env:NOPAUSE='1'; & .\run_user_fast.bat *> $null } -ArgumentList $root
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) { Start-Sleep 10; try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).loaded) { $ok = $true; break } } catch {} }
    if (-not $ok) { Write-Output "lenient=$s : server did not start"; continue }
    Write-Output "=== lenient m=$m tau=$tau ==="
    python scripts\chat_breakdown.py
    python scripts\chat_summary.py "m$m-tau$tau"
    Push-Location scripts
    python run_suite_p1024.py "len_m${m}_t$tau" $Runs
    Pop-Location
}
& .\run_user_fast.bat stop *> $null
Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
Write-Output "ALL DONE"

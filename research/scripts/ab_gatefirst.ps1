# ab_gatefirst.ps1 - STRATA_GATE_FIRST=f (real gate-first CPU expert kernel: up rows only for the gate-ranked top f).
# Per setting: restart the server (STRATA_QL_LAG=1), chat_breakdown (5 chat questions), then the 7-question suite N times,
# then stop the server (so the exit-time [gatefirst] stats print) and save the engine-log lines that matter to results/.
# f=0 means baseline (env unset).
# usage: pwsh scripts\ab_gatefirst.ps1 -Fracs 0,0.5,0.4 -Runs 3
param([double[]]$Fracs = @(0, 0.5, 0.4), [int]$Runs = 3)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:NOPAUSE = '1'
$log = Join-Path $root 'sync_strata_lab\sync_xs_8080.engine.log'
$names = 'STRATA_GATE_FIRST','STRATA_ACT_TOPK','STRATA_ACT_TOPK_GATE','STRATA_QL_LAG'
foreach ($f in $Fracs) {
    & .\run_user_fast.bat stop *> $null
    Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep 5
    foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
    $env:STRATA_QL_LAG = '1'
    if ($f -gt 0) { $env:STRATA_GATE_FIRST = "$f" }
    $off = if (Test-Path $log) { (Get-Item $log).Length } else { 0 }   # the engine log appends across restarts: keep only this run's part
    $null = Start-Job -ScriptBlock { param($r) Set-Location $r; $env:NOPAUSE='1'; & .\run_user_fast.bat *> $null } -ArgumentList $root
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) { Start-Sleep 10; try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).loaded) { $ok = $true; break } } catch {} }
    if (-not $ok) { Write-Output "gatefirst=$f : server did not start"; continue }
    Write-Output "=== gatefirst=$f ==="
    python scripts\chat_breakdown.py
    Push-Location scripts
    python run_suite_p1024.py "gatefirst$f" $Runs
    Pop-Location
    & .\run_user_fast.bat stop *> $null
    Start-Sleep 8
    $keep = Join-Path $root "results/ab_gatefirst_f$f.enginelog.txt"
    $fs = [IO.File]::Open($log, 'Open', 'Read', 'ReadWrite'); $null = $fs.Seek($off, 'Begin')
    $txt = (New-Object IO.StreamReader($fs, [Text.Encoding]::UTF8)).ReadToEnd(); $fs.Close()
    $txt -split "`n" | Where-Object { $_ -match 'decode timing|ql lag|\[gatefirst\]|\[gatek\]|strata serve: (prompt|decode expert)' } |
        ForEach-Object { $_.Substring(0, [Math]::Min(700, $_.Length)) } | Set-Content $keep -Encoding utf8
    Write-Output "saved $keep"
}
& .\run_user_fast.bat stop *> $null
Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
Write-Output "ALL DONE"

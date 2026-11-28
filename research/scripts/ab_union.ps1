# ab_union.ps1 - STRATA_ROUTE_UNION=<margin> (window-union routing in the engine; ranks 4-9 by default).
# Per setting: restart the server, 5 chat questions (chat_breakdown), then the 7-question suite N times, then stop the server.
# margin 0 = baseline (env unset).   usage: pwsh scripts\ab_union.ps1 -Margins 0,1.5,3 -Runs 2
param([double[]]$Margins = @(0, 1.5, 3), [int]$Runs = 2, [string]$Ranks = '')
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:NOPAUSE = '1'
$log = Join-Path $root 'sync_strata_lab\sync_xs_8080.engine.log'
$names = 'STRATA_ROUTE_UNION','STRATA_ROUTE_UNION_RANKS','STRATA_QL_LAG','STRATA_DUMP_X'
foreach ($m in $Margins) {
    & .\run_user_fast.bat stop *> $null
    Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep 5
    foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
    $env:STRATA_QL_LAG = '1'
    if ($m -gt 0) { $env:STRATA_ROUTE_UNION = "$m" }
    if ($m -gt 0 -and $Ranks) { $env:STRATA_ROUTE_UNION_RANKS = $Ranks }
    $off = if (Test-Path $log) { (Get-Item $log).Length } else { 0 }
    $null = Start-Job -ScriptBlock { param($r) Set-Location $r; $env:NOPAUSE = '1'; & .\run_user_fast.bat *> $null } -ArgumentList $root
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) { Start-Sleep 10; try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).loaded) { $ok = $true; break } } catch {} }
    if (-not $ok) { Write-Output "union=$m : server did not start"; continue }
    Write-Output "=== union margin=$m ranks=$Ranks ==="
    python scripts\chat_breakdown.py
    Push-Location scripts
    python run_suite_p1024.py "union$m" $Runs
    Pop-Location
    & .\run_user_fast.bat stop *> $null
    Start-Sleep 8
    $keep = Join-Path $root "results/ab_union_m$m.enginelog.txt"
    $fs = [IO.File]::Open($log, 'Open', 'Read', 'ReadWrite'); $null = $fs.Seek($off, 'Begin')
    $txt = (New-Object IO.StreamReader($fs, [Text.Encoding]::UTF8)).ReadToEnd(); $fs.Close()
    $txt -split "`n" | Where-Object { $_ -match 'decode timing|ql lag|route.union|ROUTE_UNION|strata serve: (prompt|decode expert)' } |
        ForEach-Object { $_.Substring(0, [Math]::Min(700, $_.Length)) } | Set-Content $keep -Encoding utf8
    Write-Output "saved $keep"
}
& .\run_user_fast.bat stop *> $null
Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
Write-Output "ALL DONE"

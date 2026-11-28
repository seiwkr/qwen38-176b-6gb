# ab_gatek.ps1 - gate-ranked (gate-first) top-k of the SwiGLU activation on CPU experts (STRATA_ACT_TOPK + STRATA_ACT_TOPK_GATE=1)
# 7-question suite per fraction.  f=0 means baseline (no env).
# usage: pwsh scripts\ab_gatek.ps1 -Fracs 0,0.5,0.4,0.3,0.2 -Runs 3
param([double[]]$Fracs = @(0, 0.5, 0.4, 0.3, 0.2), [int]$Runs = 3)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:NOPAUSE = '1'
foreach ($f in $Fracs) {
    & .\run_user_fast.bat stop *> $null
    Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep 5
    if ($f -gt 0) { $env:STRATA_ACT_TOPK = "$f"; $env:STRATA_ACT_TOPK_GATE = '1' }
    else { Remove-Item Env:STRATA_ACT_TOPK -ErrorAction SilentlyContinue; Remove-Item Env:STRATA_ACT_TOPK_GATE -ErrorAction SilentlyContinue }
    $null = Start-Job -ScriptBlock { param($r) Set-Location $r; $env:NOPAUSE='1'; & .\run_user_fast.bat *> $null } -ArgumentList $root
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) { Start-Sleep 10; try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).loaded) { $ok = $true; break } } catch {} }
    if (-not $ok) { Write-Output "gatek=$f : server did not start"; continue }
    Write-Output "=== gatek=$f ==="
    Push-Location scripts
    python run_suite_p1024.py "gatek$f" $Runs
    Pop-Location
}
& .\run_user_fast.bat stop *> $null
Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
Remove-Item Env:STRATA_ACT_TOPK -ErrorAction SilentlyContinue; Remove-Item Env:STRATA_ACT_TOPK_GATE -ErrorAction SilentlyContinue
Write-Output "ALL DONE"

# ab_topk.ps1 - oracle top-k of the SwiGLU activation on CPU experts (STRATA_ACT_TOPK): 7-question suite per fraction.
# usage: pwsh scripts\ab_topk.ps1 -Fracs 0,0.5,0.3,0.15 -Runs 2
param([double[]]$Fracs = @(0, 0.5, 0.3, 0.15), [int]$Runs = 2)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:NOPAUSE = '1'
foreach ($f in $Fracs) {
    & .\run_user_fast.bat stop *> $null
    Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep 5
    if ($f -gt 0) { $env:STRATA_ACT_TOPK = "$f" } else { Remove-Item Env:STRATA_ACT_TOPK -ErrorAction SilentlyContinue }
    $null = Start-Job -ScriptBlock { param($r) Set-Location $r; $env:NOPAUSE='1'; & .\run_user_fast.bat *> $null } -ArgumentList $root
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) { Start-Sleep 10; try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).loaded) { $ok = $true; break } } catch {} }
    if (-not $ok) { Write-Output "topk=$f : server did not start"; continue }
    Write-Output "=== topk=$f ==="
    Push-Location scripts
    python run_suite_p1024.py "topk$f" $Runs
    Pop-Location
}
& .\run_user_fast.bat stop *> $null
Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
Write-Output "ALL DONE"

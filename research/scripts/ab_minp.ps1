# ab_minp.ps1 - MINP (how sure the MTP drafter must be to extend a window) with the lenient default.
# usage: pwsh scripts\ab_minp.ps1 -Runs 2
param([int]$Runs = 2)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:NOPAUSE = '1'
$cfgs = @(
  @{ n='minp0.7'; mp='0.7' },
  @{ n='minp0.5'; mp='0.5' },
  @{ n='minp0.3'; mp='0.3' },
  @{ n='minp0.15'; mp='0.15' }
)
foreach ($c in $cfgs) {
  & .\run_user_fast.bat stop *> $null
  Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep 5
  $env:MINP = $c.mp
  $null = Start-Job -ScriptBlock { param($r) Set-Location $r; $env:NOPAUSE='1'; & .\run_user_fast.bat *> $null } -ArgumentList $root
  $ok = $false
  for ($i = 0; $i -lt 60; $i++) { Start-Sleep 10; try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).loaded) { $ok = $true; break } } catch {} }
  if (-not $ok) { Write-Output "$($c.n) : server did not start"; continue }
  Write-Output "=== $($c.n) ==="
  python scripts\chat_breakdown.py
  Push-Location scripts
  python run_suite_p1024.py $c.n $Runs
  Pop-Location
}
& .\run_user_fast.bat stop *> $null
Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
Remove-Item Env:MINP -ErrorAction SilentlyContinue
Write-Output "ALL DONE"

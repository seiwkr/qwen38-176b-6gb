# ab_reads.ps1 - fewer expert reads per window (TAILSKIP / SPECRANK) combined with lenient verification (M=3 tau=0.2).
# usage: pwsh scripts\ab_reads.ps1 -Runs 2
param([int]$Runs = 2)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:NOPAUSE = '1'
$cfgs = @(
  @{ n='ts4_sr2'; ts='4'; sr='2' },
  @{ n='ts3_sr2'; ts='3'; sr='2' },
  @{ n='ts4_sr1'; ts='4'; sr='1' },
  @{ n='ts3_sr1'; ts='3'; sr='1' },
  @{ n='ts2_sr1'; ts='2'; sr='1' }
)
foreach ($c in $cfgs) {
  & .\run_user_fast.bat stop *> $null
  Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep 5
  $env:TAILSKIP = $c.ts; $env:SPECRANK = $c.sr
  $env:STRATA_LENIENT_M = '3'; $env:STRATA_LENIENT_TAU = '0.2'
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
Remove-Item Env:TAILSKIP,Env:SPECRANK,Env:STRATA_LENIENT_M,Env:STRATA_LENIENT_TAU -ErrorAction SilentlyContinue
Write-Output "ALL DONE"

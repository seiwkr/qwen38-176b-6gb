# ab_envs.ps1 - env-only A/B from docs/DESIGN_overlap_stage.md section 6 (chat breakdown + ql lag per setting).
param([string[]]$Only = @())
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:NOPAUSE = '1'
$cfgs = [ordered]@{
  base  = @{}
  pl1   = @{ STRATA_QL_PCIE_LAYER = '1' }
  la    = @{ STRATA_LOOKAHEAD_STATS = '1' }
  pred2 = @{ STRATA_QL_PREDICT_STATS = '2' }
  fw2   = @{ STRATA_FUSE_WAIT = '2' }
}
$names = 'STRATA_QL_PCIE_LAYER','STRATA_LOOKAHEAD_STATS','STRATA_QL_PREDICT_STATS','STRATA_FUSE_WAIT','STRATA_QL_LAG'
foreach ($k in $cfgs.Keys) {
  if ($Only.Count -and $Only -notcontains $k) { continue }
  & .\run_user_fast.bat stop *> $null
  Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep 5
  foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
  $env:STRATA_QL_LAG = '1'
  foreach ($e in $cfgs[$k].GetEnumerator()) { Set-Item "Env:$($e.Key)" $e.Value }
  $null = Start-Job -ScriptBlock { param($r) Set-Location $r; $env:NOPAUSE='1'; & .\run_user_fast.bat *> $null } -ArgumentList $root
  $ok = $false
  for ($i = 0; $i -lt 60; $i++) { Start-Sleep 10; try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).loaded) { $ok = $true; break } } catch {} }
  if (-not $ok) { Write-Output "$k : server did not start"; continue }
  Write-Output "=== $k ==="
  python scripts\chat_breakdown.py
  Select-String sync_strata_lab\sync_xs_8080.engine.log -Pattern 'ql lag|lookahead stats|ql predict' | Select-Object -Last 5 | ForEach-Object { $_.Line.Substring(0, [Math]::Min(600, $_.Line.Length)) }
}
& .\run_user_fast.bat stop *> $null
Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
Write-Output "ALL DONE"

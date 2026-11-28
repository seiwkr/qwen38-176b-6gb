# ab_env.ps1 - generic A/B over environment settings of the fast server.
# usage: pwsh -File scripts\ab_env.ps1 -Name mtpfull -Settings 'base|STRATA_MTP_FULL_HEAD=1' -Runs 2
#   -Settings: '|'-separated; each is 'base' (nothing set) or 'K=V;K2=V2'.  Per setting: restart, chat_breakdown, 7-question suite xRuns.
param([string]$Name = 'ab', [string]$Settings = 'base', [int]$Runs = 2)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:NOPAUSE = '1'
$log = Join-Path $root 'sync_strata_lab\sync_xs_8080.engine.log'
$out = Join-Path $root "results\ab_$Name.log"
function Clear-Lab { Get-ChildItem Env: | Where-Object { $_.Name -like 'STRATA_*' } | ForEach-Object { Remove-Item "Env:$($_.Name)" -ErrorAction SilentlyContinue } }
foreach ($s in ($Settings -split '\|')) {
    & .\run_user_fast.bat stop *> $null
    Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep 5
    Clear-Lab
    $env:STRATA_QL_LAG = '1'
    if ($s -ne 'base') { foreach ($kv in ($s -split ';')) { $k, $v = $kv -split '=', 2; Set-Item "Env:$k" $v } }
    $null = Start-Job -ScriptBlock { param($r) Set-Location $r; $env:NOPAUSE = '1'; & .\run_user_fast.bat *> $null } -ArgumentList $root
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) { Start-Sleep 10; try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).loaded) { $ok = $true; break } } catch {} }
    "=== $s ok=$ok ===" | Tee-Object -FilePath $out -Append
    if (-not $ok) { continue }
    python scripts\chat_breakdown.py 2>&1 | Tee-Object -FilePath $out -Append
    Push-Location scripts
    python run_suite_p1024.py "$Name" $Runs 2>&1 | Tee-Object -FilePath $out -Append
    Pop-Location
}
& .\run_user_fast.bat stop *> $null
Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
Clear-Lab
"ALL DONE" | Tee-Object -FilePath $out -Append

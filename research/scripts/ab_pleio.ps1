# ab_pleio.ps1 - A/B of --ple-io (design note docs/DESIGN_overlap_stage.md section 6): chat breakdown + 7-question suite per setting.
# usage: pwsh scripts\ab_pleio.ps1 -Modes direct,mmap -Runs 2
param([string[]]$Modes = @('direct', 'mmap'), [int]$Runs = 2)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:NOPAUSE = '1'
foreach ($m in $Modes) {
    & .\run_user_fast.bat stop *> $null
    Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep 5
    $env:PLE_IO = $m
    $env:STRATA_QL_LAG = '1'
    $null = Start-Job -ScriptBlock { param($r) Set-Location $r; $env:NOPAUSE='1'; & .\run_user_fast.bat *> $null } -ArgumentList $root
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) { Start-Sleep 10; try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 3).loaded) { $ok = $true; break } } catch {} }
    if (-not $ok) { Write-Output "ple-io=$m : server did not start"; continue }
    Write-Output "=== ple-io=$m ==="
    python scripts\chat_breakdown.py
    Push-Location scripts
    python run_suite_p1024.py "pleio_$m" $Runs
    Pop-Location
    Select-String sync_strata_lab\sync_xs_8080.engine.log -Pattern 'decode timing' | Select-Object -Last 6 | ForEach-Object { $_.Line.Substring(0, [Math]::Min(420, $_.Line.Length)) }
}
& .\run_user_fast.bat stop *> $null
Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force
Remove-Item Env:PLE_IO -ErrorAction SilentlyContinue
Write-Output "ALL DONE"

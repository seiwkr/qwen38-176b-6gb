$Root = '.'; Set-Location $Root
$shell = if (Get-Command pwsh -ErrorAction SilentlyContinue) {'pwsh'} else {'powershell'}
$p = Start-Process $shell -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\start_sync_xs_fast.ps1') -WindowStyle Hidden -RedirectStandardOutput logs\final.out -RedirectStandardError logs\final.err -PassThru
Set-Content logs\run_user_fast.pid $p.Id -Encoding ascii
$d = (Get-Date).AddSeconds(420); $ok = $false
while ((Get-Date) -lt $d) { try { $h = Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 2; if ($h.loaded) { $ok = $true; break } } catch {}; Start-Sleep 3 }
if (-not $ok) { 'NOT READY' | Out-File logs\suite_final.txt; exit 1 }
$env:PYTHONIOENCODING = 'utf-8'; Set-Location "$Root\scripts"
python run_suite_p1024.py final 4 *> ..\logs\suite_final.txt

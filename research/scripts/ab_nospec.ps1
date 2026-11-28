$Root = '.'; Set-Location $Root
.\run_user_fast.ps1 -Action stop | Out-Null; Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep 3
$shell = if (Get-Command pwsh -ErrorAction SilentlyContinue) {'pwsh'} else {'powershell'}
$p = Start-Process $shell -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\start_sync_xs_fast.ps1','-NoSpec') -WindowStyle Hidden -RedirectStandardOutput logs\nospec.out -RedirectStandardError logs\nospec.err -PassThru
Set-Content logs\run_user_fast.pid $p.Id -Encoding ascii
$d = (Get-Date).AddSeconds(420); $ok = $false
while ((Get-Date) -lt $d) { try { $h = Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 2; if ($h.loaded) { $ok = $true; break } } catch {}; Start-Sleep 3 }
if (-not $ok) { 'NOT READY' | Out-File logs\replay_nospec.txt; exit 1 }
$env:PYTHONIOENCODING = 'utf-8'; Set-Location "$Root\scripts"
python replay_ctx.py 6 *> ..\logs\replay_nospec.txt
'done' | Add-Content ..\logs\replay_nospec.txt

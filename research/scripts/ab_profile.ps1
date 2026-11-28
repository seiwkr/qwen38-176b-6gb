# ab_profile.ps1 <tag> <cache> <reserve> <profile-or-empty> <runs>: restart the fast server with those settings, wait for it, run the suite N times
param([string]$Tag, [int]$Cache, [int]$Reserve, [string]$Profile = '', [int]$Runs = 2)
$Root = '.'; Set-Location $Root
.\run_user_fast.ps1 -Action stop | Out-Null; Get-Process strata -ErrorAction SilentlyContinue | Stop-Process -Force; Start-Sleep 3
$shell = if (Get-Command pwsh -ErrorAction SilentlyContinue) {'pwsh'} else {'powershell'}
$a = @('-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\start_sync_xs_fast.ps1','-ExpertCache',$Cache,'-VramReserveMiB',$Reserve)
if ($Profile) { $a += @('-Profile', $Profile) }
$p = Start-Process $shell -ArgumentList $a -WindowStyle Hidden -RedirectStandardOutput "logs\ab_$Tag.out" -RedirectStandardError "logs\ab_$Tag.err" -PassThru
Set-Content logs\run_user_fast.pid $p.Id -Encoding ascii
$d = (Get-Date).AddSeconds(420); $ok = $false
while ((Get-Date) -lt $d) { try { $h = Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 2; if ($h.loaded) { $ok = $true; break } } catch {}; Start-Sleep 3 }
if (-not $ok) { "NOT READY $Tag" | Out-File "logs\suite_$Tag.txt"; exit 1 }
$env:PYTHONIOENCODING = 'utf-8'
Set-Location "$Root\scripts"
python run_suite_n.py $Tag $Runs *> "..\logs\suite_$Tag.txt"

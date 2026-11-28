# ab_puzzle.ps1 <tag> <cache> <reserve> <profile> <extra switches...>: restart the fast server, then run the puzzle 6 times
param([string]$Tag, [int]$Cache, [int]$Reserve, [string]$Profile, [string[]]$Extra = @())
$Root = '.'; Set-Location $Root
.\run_user_fast.ps1 -Action stop | Out-Null; Get-Process strata -ErrorAction SilentlyContinue | % { try { Stop-Process -Id $_.Id -Force -ErrorAction Stop } catch {} }; Start-Sleep 3
$shell = if (Get-Command pwsh -ErrorAction SilentlyContinue) {'pwsh'} else {'powershell'}
$a = @('-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\start_sync_xs_fast.ps1','-ExpertCache',$Cache,'-VramReserveMiB',$Reserve,'-Profile',$Profile) + $Extra
$p = Start-Process $shell -ArgumentList $a -WindowStyle Hidden -RedirectStandardOutput "logs\pz_$Tag.out" -RedirectStandardError "logs\pz_$Tag.err" -PassThru
Set-Content logs\run_user_fast.pid $p.Id -Encoding ascii
$d = (Get-Date).AddSeconds(420); $ok = $false
while ((Get-Date) -lt $d) { try { $h = Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 2; if ($h.loaded) { $ok = $true; break } } catch {}; Start-Sleep 3 }
if (-not $ok) { "NOT READY $Tag" | Out-File "logs\puzzle_$Tag.txt"; exit 1 }
$env:PYTHONIOENCODING = 'utf-8'; Set-Location "$Root\scripts"
python puzzle_n.py $Tag 6 *> "..\logs\puzzle_$Tag.txt"
"done" | Add-Content "..\logs\puzzle_$Tag.txt"

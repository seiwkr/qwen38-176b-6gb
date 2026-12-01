# stops the server on 8080 only if an ancestor is our q.sh / cond.sh bash; exit 1 if the port stays busy
$all = Get-CimInstance Win32_Process
$c = Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue
foreach ($o in ($c.OwningProcess | Select-Object -Unique)) {
  $p = $o; $mine = $false
  for ($i = 0; $i -lt 8 -and $p; $i++) { $q = $all | Where-Object { $_.ProcessId -eq $p }; if (-not $q) { break }
    if ("$($q.CommandLine)" -match 'q\d?\.sh|cond\.sh|start_sync_xs_fast\.ps1.*-ResidentBudgetGiB 9 ?') { $mine = $true; break }; $p = $q.ParentProcessId }
  if (-not $mine) { "NOT MINE: pid $o, left running"; exit 2 }
  $kids = @($all | Where-Object { $_.ParentProcessId -eq $o })
  foreach ($k in $kids) { Stop-Process -Id $k.ProcessId -Force -ErrorAction SilentlyContinue }
  Stop-Process -Id $o -Force -ErrorAction SilentlyContinue
}
for ($i = 0; $i -lt 20; $i++) { if (-not (Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue) -and -not (Get-Process strata -ErrorAction SilentlyContinue)) { exit 0 }; Start-Sleep 1 }
"PORT/ENGINE STILL BUSY"; exit 1

#!/bin/bash
# usage: cond.sh name budget  (extra env exported by the caller)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
powershell.exe -NoProfile -File scripts/start_server.ps1 -Action stop >/dev/null 2>&1; sleep 4
NAME=$1; B=$2; shift 2
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/start_server.ps1 -Action start -MaxContext 32768 -FastPrefill 1 -ResidentBudgetGiB $B -Background > "/tmp/start_$NAME.txt" 2>&1 < /dev/null
for i in $(seq 60); do curl -s -m 3 -H "Authorization: Bearer local" http://127.0.0.1:8080/v1/models | grep -q loaded && break; sleep 5; done
F=$(powershell.exe -NoProfile -c "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)" | tr -d '\r')
echo "[$NAME] budget $B freeRAM ${F}MB : $(python "$ROOT/research/scripts/ab_speed_probe.py" 2>&1 | tail -1)"
grep -E "complement ready" sync_strata_lab/sync_xs_8080.engine.log | tail -1 | grep -oE "resident [0-9.]+ GiB, pinned [0-9.]+ GiB"

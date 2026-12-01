#!/bin/bash
# q.sh name ps1args...   aborts (no measurement) unless OUR new server is the one answering
SP="$ROOT/research/scripts"
cd $ROOT
pwsh.exe -NoProfile -File "$SP/stop_own_server.ps1" || { echo "ABORT $1: could not stop"; exit 1; }
N=$1; shift; rm -f /tmp/q_$N.txt
pwsh.exe -NoProfile -ExecutionPolicy Bypass -File scripts/start_sync_xs_fast.ps1 -MaxContext 32768 -Port 8080 -FastPrefill -ResidentBudgetGiB 9 "$@" > /tmp/q_$N.txt 2>&1 < /dev/null &
for i in $(seq 60); do grep -aq "already in use" /tmp/q_$N.txt 2>/dev/null && { echo "ABORT $N: port busy"; exit 1; }; grep -aq "^ready:" /tmp/q_$N.txt 2>/dev/null && break; sleep 5; done
grep -aq "^ready:" /tmp/q_$N.txt || { echo "ABORT $N: not ready"; exit 1; }
grep -aE "Fast config|Hardware" /tmp/q_$N.txt | cut -c1-120
PYTHONIOENCODING=utf8 python $SP/noprompt_quality_probe.py $ROOT/results/q2_$N.jsonl none,low 6 > $ROOT/results/q2_$N.out 2>&1; echo "done $N"

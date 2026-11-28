"""bench_swe_lite.py - the SWE-bench Lite part of the local benchmark (separate from the 7-question suite).
Runs each listed instance with scripts/swe_one.py (thinking ON, oracle-localised prompt) against the running server and prints one
JSON line per instance plus a summary.  Needs the server on :8080 (run_user_fast.bat).  Add instances to INSTANCES only after
their repo checkout and test runner exist in swe_one.py (today: sympy__sympy-20212 only)."""
import json, subprocess, sys, os
INSTANCES = ["sympy__sympy-20212"]
here = os.path.dirname(os.path.abspath(__file__))
rows = []
for iid in INSTANCES:
    p = subprocess.run([sys.executable, os.path.join(here, "swe_one.py"), iid, "think"], capture_output=True, text=True, timeout=1800)
    last = [l for l in p.stdout.splitlines() if l.startswith("{")][-1]
    r = json.loads(last); rows.append(r); print(last, flush=True)
print(json.dumps({"swe_lite_resolved": f"{sum(r['resolved'] for r in rows)}/{len(rows)}",
                  "total_s": round(sum(r['total_s'] for r in rows), 1)}))

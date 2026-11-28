"""select_swe5.py - Inspect SWE-bench Lite SymPy instances and check which commits are available or easy to fetch."""
import json, os, re, subprocess

ROOT = r"."
SW = os.path.join(ROOT, "data", "swebench")
REPO = os.path.join(SW, "repos", "sympy-20212")

d = json.load(open(os.path.join(SW, "lite.json"), encoding="utf-8"))
sym = [
    x for x in d
    if x["repo"] == "sympy/sympy"
    and len(x["patch"]) < 700
    and x["patch"].count("diff --git") == 1
]
print(f"Total small single-file sympy instances: {len(sym)}")
for x in sym[-15:]:
    m = re.search(r"^--- a/(\S+)\n\+\+\+ b/\S+\n@@ -(\d+)", x["patch"], re.M)
    fpath = m.group(1) if m else "?"
    f2p = json.loads(x["FAIL_TO_PASS"]) if isinstance(x["FAIL_TO_PASS"], str) else x["FAIL_TO_PASS"]
    print(f"  {x['instance_id']:22s} base={x['base_commit']} patch={len(x['patch']):3d}B file={fpath:38s} f2p={f2p[:2]}")

# Check git remote / shallow status of sympy-20212
for cmd in [["git", "remote", "-v"], ["git", "log", "--oneline", "-n", "3"]]:
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    print("CMD:", " ".join(cmd), "->", p.stdout.strip())

"""swe_one.py - solve ONE SWE-bench Lite instance with the local server, oracle-localised (research TODO E).
The prompt = the issue + the ~120 lines of the file around the gold patch's first hunk (oracle localisation: the file and the
region are given; the model must produce the edit).  The model answers with SEARCH/REPLACE blocks; they are applied to a clean
checkout, the instance's test patch is applied, and FAIL_TO_PASS (+ a few PASS_TO_PASS) are run.  Times: prefill, generation, tests."""
import json, os, re, subprocess, sys, time, urllib.request
ROOT = r"."
SW = os.path.join(ROOT, "data", "swebench")
iid = sys.argv[1] if len(sys.argv) > 1 else "sympy__sympy-20212"
think = len(sys.argv) > 2 and sys.argv[2] == "think"
inst = [x for x in json.load(open(os.path.join(SW, "lite.json"), encoding="utf-8")) if x["instance_id"] == iid][0]
repo = os.path.join(SW, "repos", iid.replace("__", "-").split("-", 1)[1] if False else "sympy-20212")
def sh(*a, **k): return subprocess.run(a, cwd=repo, capture_output=True, text=True, **k)
sh("git", "checkout", "-q", "--", "."); sh("git", "clean", "-fdq")
m = re.search(r"^--- a/(\S+)\n\+\+\+ b/\S+\n@@ -(\d+)", inst["patch"], re.M)
path, line = m.group(1), int(m.group(2))
src = open(os.path.join(repo, path), encoding="utf-8").read().split("\n")
lo, hi = max(0, line - 60), min(len(src), line + 60)
excerpt = "\n".join(f"{i+1:5d}| {src[i]}" for i in range(lo, hi))
prompt = f"""次の GitHub issue を修正してください。

## Issue
{inst['problem_statement'].strip()}

## 修正対象のファイル `{path}`（{lo+1}〜{hi} 行目。行番号と `| ` は含めずに書くこと）
```
{excerpt}
```

## 出力形式
修正は、次の形式の編集ブロックだけで答えてください。説明は不要です。SEARCH は元のコードと一字一句同じにし、数行で十分です。
<<<<<<< SEARCH
（元のコードの数行）
=======
（置き換えた数行）
>>>>>>> REPLACE
"""
body = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": int(os.environ.get("SWE_MAXTOK", 1500 if think else 500)), "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": think}}
body.update(json.loads(os.environ.get("SWE_EXTRA", "{}")))   # e.g. {"frequency_penalty": 0.3}
t0 = time.time()
# streaming + harness-side stop: cut the generation at the first complete SEARCH/REPLACE block in the CONTENT (after the thinking).
# The model often keeps repeating the block (research note 9-37); a weight edit for this does not work, the harness can.
body["stream"] = True
resp = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                              {"Content-Type": "application/json"}), timeout=1500)
content, reasoning, ntok, t_first, cut = "", "", 0, None, False
for raw in resp:
    line = raw.decode("utf-8", "replace").strip()
    if not line.startswith("data:") or line == "data: [DONE]": continue
    try: ch = json.loads(line[5:])
    except Exception: continue
    for c in ch.get("choices", []):
        dl = c.get("delta") or {}
        if dl.get("reasoning_content"): reasoning += dl["reasoning_content"]; ntok += 1
        if dl.get("content"): content += dl["content"]; ntok += 1
        if t_first is None and (dl.get("content") or dl.get("reasoning_content")): t_first = time.time() - t0
    if ">>>>>>> REPLACE" in content: cut = True; break
resp.close()
t_llm = time.time() - t0
out = content
print(f"streamed {ntok} chunks (~tokens) in {t_llm:.1f}s (first token after {t_first or 0:.1f}s); cut at first complete block: {cut}; thinking chars {len(reasoning)}")
d = {"usage": {"completion_tokens": ntok}, "timings": {"prompt_n": 0, "prompt_ms": (t_first or 0) * 1000, "prompt_per_second": 0,
                                                       "predicted_ms": (t_llm - (t_first or 0)) * 1000, "predicted_per_second": ntok / max(t_llm - (t_first or 0), 1e-6)}}
tm = d["timings"]
print("--- model output ---" + chr(10) + out[-1500:] + chr(10) + "--------------------")
blocks = re.findall(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE", out, re.S)
fp = os.path.join(repo, path); text = open(fp, encoding="utf-8").read(); applied = 0
for s, r in blocks:
    if s in text: text = text.replace(s, r, 1); applied += 1
    else: print("SEARCH block not found verbatim:", s[:80].replace("\n", "\n"))
open(fp, "w", encoding="utf-8", newline="\n").write(text)
t1 = time.time()
sh("git", "apply", "--whitespace=nowarn", os.path.join(SW, "sympy-20212.test.patch"))
env = dict(os.environ, PYTHONPATH=os.path.join(SW, "libs"))
code = ("import sys\nsys.path.insert(0,'.')\nimport sympy.core.tests.test_power as t\n"
        "t.test_zero(); print('F2P test_zero: PASS')\n")
p = subprocess.run([sys.executable, "-c", code], cwd=repo, env=env, capture_output=True, text=True)
f2p = p.returncode == 0
print(p.stdout.strip() or p.stderr.strip().splitlines()[-1])
pp = subprocess.run([sys.executable, "-c", "import sys\nsys.path.insert(0,'.')\nimport sympy.core.tests.test_power as t\n"
                     "n=0\nfor k,v in sorted(vars(t).items()):\n  if k.startswith('test_') and k!='test_zero':\n    v(); n+=1\nprint('P2P ok:',n)"],
                    cwd=repo, env=env, capture_output=True, text=True, timeout=600)
p2p = pp.returncode == 0
print(pp.stdout.strip() or pp.stderr.strip().splitlines()[-1])
t_test = time.time() - t1
total = time.time() - t0
print(json.dumps({"instance": iid, "applied_blocks": applied, "F2P": f2p, "P2P": p2p, "resolved": bool(applied and f2p and p2p),
                  "llm_s": round(t_llm, 1), "test_s": round(t_test, 1), "total_s": round(total, 1), "thinking": think}))
sh("git", "checkout", "-q", "--", "."); sh("git", "clean", "-fdq")

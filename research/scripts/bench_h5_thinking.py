"""bench_h5_thinking.py - H5 controlled benchmark: reasoning_effort (low/medium) and reasoning_budget_tokens vs xhigh baseline.

Pre-registered protocol (RESEARCH_NOTE §9-38 / §9-41):
  - Task: SWE-bench Lite sympy__sympy-20212 (oracle-localised, same prompt & harness stop as swe_one.py)
  - Sampling: temperature=0.6, top_p=0.95 (standard from §9-35/9-36), max_tokens=4000
  - Repeats: N=4 per condition (rule 2: >=4 repeats)
  - Conditions:
      base      : default (reasoning_effort unset -> xhigh, no budget)
      low       : reasoning_effort="low"
      medium    : reasoning_effort="medium"
      budget512 : default effort + reasoning_budget_tokens=512
      budget256 : default effort + reasoning_budget_tokens=256
  - Records prefill_s, gen_s, test_s, total_s, reasoning_chunks, content_chunks, resolved (F2P & P2P).
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request

ROOT = r"."
SW = os.path.join(ROOT, "data", "swebench")


def sh(repo, *a, **k):
    return subprocess.run(a, cwd=repo, capture_output=True, text=True, **k)


def build_prompt(iid):
    inst = [x for x in json.load(open(os.path.join(SW, "lite.json"), encoding="utf-8")) if x["instance_id"] == iid][0]
    repo = os.path.join(SW, "repos", "sympy-20212")
    sh(repo, "git", "checkout", "-q", "--", ".")
    sh(repo, "git", "clean", "-fdq")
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
    return repo, path, prompt


def run_once(repo, path, prompt, extra_body, port=8080):
    sh(repo, "git", "checkout", "-q", "--", ".")
    sh(repo, "git", "clean", "-fdq")
    body = {
        "model": "x",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4000,
        "temperature": 0.6,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": True},
        "stream": True,
    }
    body.update(extra_body)

    t0 = time.time()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    resp = urllib.request.urlopen(req, timeout=900)
    content, reasoning = "", ""
    r_chunks, c_chunks = 0, 0
    t_first, t_think_end, cut = None, None, False
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        try:
            ch = json.loads(line[5:])
        except Exception:
            continue
        for c in ch.get("choices", []):
            dl = c.get("delta") or {}
            rc = dl.get("reasoning_content")
            ct = dl.get("content")
            if rc:
                if t_first is None:
                    t_first = time.time() - t0
                reasoning += rc
                r_chunks += 1
            if ct:
                if t_first is None:
                    t_first = time.time() - t0
                if t_think_end is None:
                    t_think_end = time.time() - t0
                content += ct
                c_chunks += 1
        if ">>>>>>> REPLACE" in content:
            cut = True
            break
    resp.close()
    t_llm = time.time() - t0
    prefill_s = t_first or 0.0
    gen_s = max(t_llm - prefill_s, 1e-6)
    tot_chunks = r_chunks + c_chunks

    blocks = re.findall(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE", content, re.S)
    fp = os.path.join(repo, path)
    text = open(fp, encoding="utf-8").read()
    applied = 0
    for s, r in blocks:
        if s in text:
            text = text.replace(s, r, 1)
            applied += 1
    open(fp, "w", encoding="utf-8", newline="\n").write(text)

    t1 = time.time()
    sh(repo, "git", "apply", "--whitespace=nowarn", os.path.join(SW, "sympy-20212.test.patch"))
    env = dict(os.environ, PYTHONPATH=os.path.join(SW, "libs"))
    p = subprocess.run(
        [sys.executable, "-c", "import sys; sys.path.insert(0,'.'); import sympy.core.tests.test_power as t; t.test_zero()"],
        cwd=repo, env=env, capture_output=True, text=True, timeout=120,
    )
    f2p = (p.returncode == 0)
    pp = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0,'.'); import sympy.core.tests.test_power as t\n"
         "for k,v in sorted(vars(t).items()):\n"
         "  if k.startswith('test_') and k!='test_zero': v()"],
        cwd=repo, env=env, capture_output=True, text=True, timeout=300,
    )
    p2p = (pp.returncode == 0)
    t_test = time.time() - t1
    sh(repo, "git", "checkout", "-q", "--", ".")
    sh(repo, "git", "clean", "-fdq")

    return dict(
        applied=applied,
        f2p=f2p,
        p2p=p2p,
        resolved=bool(applied and f2p and p2p),
        cut=cut,
        r_chunks=r_chunks,
        c_chunks=c_chunks,
        tot_chunks=tot_chunks,
        r_chars=len(reasoning),
        prefill_s=round(prefill_s, 2),
        gen_s=round(gen_s, 2),
        test_s=round(t_test, 2),
        total_s=round(t_llm + t_test, 2),
        tok_s=round(tot_chunks / gen_s, 1),
    ), reasoning, content


CONDITIONS = {
    "base": {},
    "medium": {"reasoning_effort": "medium"},
    "low": {"reasoning_effort": "low"},
    "budget1024": {"reasoning_budget_tokens": 1024},
    "budget768": {"reasoning_budget_tokens": 768},
    "budget512": {"reasoning_budget_tokens": 512},
    "budget256": {"reasoning_budget_tokens": 256},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="base,medium,low,budget512,budget256")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "h5_swe_ab.jsonl"))
    ap.add_argument("--traces", default=os.path.join(ROOT, "results", "h5_traces.txt"))
    a = ap.parse_args()

    repo, path, prompt = build_prompt("sympy__sympy-20212")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    trace_f = open(a.traces, "w", encoding="utf-8")

    for cname in a.conds.split(","):
        extra = CONDITIONS[cname]
        recs = []
        print(f"\n=== Condition: {cname} ({extra}) x{a.runs} ===", flush=True)
        for i in range(1, a.runs + 1):
            rec, reasoning, content = run_once(repo, path, prompt, extra, port=a.port)
            rec["cond"] = cname
            rec["run"] = i
            recs.append(rec)
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i == 1:
                trace_f.write(f"================ {cname} (run 1, r_chunks={rec['r_chunks']}, resolved={rec['resolved']}) ================\n")
                trace_f.write(reasoning[:4000] + ("\n...[truncated]...\n" + reasoning[-1000:] if len(reasoning) > 5000 else "") + "\n--- CONTENT ---\n" + content[:1000] + "\n\n")
                trace_f.flush()
            print(
                f"  run {i}: resolved={rec['resolved']} (app={rec['applied']} f2p={rec['f2p']} cut={rec['cut']}) "
                f"think={rec['r_chunks']}t/{rec['r_chars']}ch ans={rec['c_chunks']}t "
                f"prefill={rec['prefill_s']}s gen={rec['gen_s']}s total={rec['total_s']}s ({rec['tok_s']} tok/s)",
                flush=True,
            )
        n_ok = sum(r["resolved"] for r in recs)
        avg_r = sum(r["r_chunks"] for r in recs) / len(recs)
        avg_g = sum(r["gen_s"] for r in recs) / len(recs)
        avg_t = sum(r["total_s"] for r in recs) / len(recs)
        print(f"  SUMMARY {cname}: {n_ok}/{len(recs)} resolved | mean think={avg_r:.0f}t | mean gen={avg_g:.1f}s | mean total={avg_t:.1f}s", flush=True)

    trace_f.close()


if __name__ == "__main__":
    main()

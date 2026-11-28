"""bench_d3_swe5.py - 5-task SWE-bench Lite (SymPy) + D3 test-time compute benchmark.

Compares on 5 pure-Python SymPy instances (oracle-localised, T=0.6, top_p=0.95):
  1. base_1        : default xhigh thinking, 1 attempt
  2. budget768_1   : reasoning_budget_tokens=768, 1 attempt
  3. budget768_bo3 : reasoning_budget_tokens=768, up to 3 attempts selected by unit-test execution (early stop on PASS)

Usage:
  python scripts/bench_d3_swe5.py --verify-gold
  python scripts/bench_d3_swe5.py --modes budget768_bo3,base_1 --port 8080
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request

ROOT = r"."
SW = os.path.join(ROOT, "data", "swebench")
REPO = os.path.join(SW, "repos", "sympy-20212")

INSTANCES = [
    "sympy__sympy-20212",
    "sympy__sympy-21614",
    "sympy__sympy-22005",
    "sympy__sympy-23262",
    "sympy__sympy-24213",
]


def sh(*a, **k):
    return subprocess.run(a, cwd=REPO, capture_output=True, text=True, **k)


def load_instances():
    by_id = {x["instance_id"]: x for x in json.load(open(os.path.join(SW, "lite.json"), encoding="utf-8"))}
    return [by_id[i] for i in INSTANCES]


def checkout_clean(commit):
    sh("git", "checkout", "-f", "-q", commit)
    sh("git", "clean", "-fdq")


def test_file_from_patch(test_patch):
    m = re.search(r"^\+\+\+ b/(\S+)", test_patch, re.M)
    return m.group(1)


def run_tests(inst):
    """Apply inst['test_patch'] and run FAIL_TO_PASS functions from the modified test file."""
    tp = os.path.join(SW, "_tmp_test.patch")
    with open(tp, "w", encoding="utf-8", newline="\n") as f:
        f.write(inst["test_patch"])
    ap = sh("git", "apply", "--whitespace=nowarn", tp)
    if ap.returncode != 0:
        return False, f"test_patch apply failed: {ap.stderr[:120]}"
    tfile = test_file_from_patch(inst["test_patch"])
    mod = tfile[:-3].replace("/", ".")
    f2p = json.loads(inst["FAIL_TO_PASS"]) if isinstance(inst["FAIL_TO_PASS"], str) else inst["FAIL_TO_PASS"]
    env = dict(os.environ, PYTHONPATH=os.path.join(SW, "libs"))
    code = (
        f"import sys; sys.path.insert(0, '.')\n"
        f"import {mod} as t\n"
        f"for fn in {f2p!r}:\n"
        f"    getattr(t, fn)()\n"
        f"print('F2P_OK', len({f2p!r}))\n"
    )
    p = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=180)
    ok = (p.returncode == 0)
    if ok:
        msg = p.stdout.strip() or "F2P_OK"
    else:
        lines = (p.stderr.strip() or p.stdout.strip()).splitlines()
        msg = "\n".join(lines[-15:]) if lines else f"rc={p.returncode}"
    return ok, msg


def collect_sibling_signatures(target_path, excerpt):
    """General repo symbol lookup (no gold leakage): scan sibling .py files in the same package for classes
    whose lowercase name appears in the excerpt (e.g. get_dimension_system -> DimensionSystem) and list their public defs."""
    pkg_dir = os.path.dirname(os.path.join(REPO, target_path))
    low_ex = excerpt.lower().replace("_", "")
    notes = []
    if not os.path.isdir(pkg_dir):
        return ""
    for fn in sorted(os.listdir(pkg_dir)):
        if not fn.endswith(".py") or fn.startswith("test_"):
            continue
        fp = os.path.join(pkg_dir, fn)
        if os.path.normpath(fp) == os.path.normpath(os.path.join(REPO, target_path)):
            continue
        try:
            txt = open(fp, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        for cm in re.finditer(r"^class\s+(\w+)\b[^:]*:", txt, re.M):
            cname = cm.group(1)
            if len(cname) >= 6 and cname.lower() in low_ex:
                # collect public def signatures in this class block
                block = txt[cm.end():cm.end() + 12000]
                nxt = re.search(r"^\S", block, re.M)
                if nxt:
                    block = block[:nxt.start()]
                defs = re.findall(r"^\s{4}def\s+([a-zA-Z][a-zA-Z0-9_]*\([^)]*\)):", block, re.M)
                if defs:
                    notes.append(f"- `{cname}` ({fn}): " + ", ".join(defs[:25]))
    if not notes:
        return ""
    return "\n## 同一パッケージ内の関連クラス定義（自動抽出）\n" + "\n".join(notes[:5]) + "\n"


def verify_gold():
    insts = load_instances()
    for inst in insts:
        iid = inst["instance_id"]
        checkout_clean(inst["base_commit"])
        # 1. Confirm F2P fails BEFORE gold patch
        ok_before, msg_before = run_tests(inst)
        checkout_clean(inst["base_commit"])
        # 2. Apply gold patch and confirm F2P passes
        gp = os.path.join(SW, "_tmp_gold.patch")
        with open(gp, "w", encoding="utf-8", newline="\n") as f:
            f.write(inst["patch"])
        sh("git", "apply", "--whitespace=nowarn", gp)
        t0 = time.time()
        ok_after, msg_after = run_tests(inst)
        dt = time.time() - t0
        checkout_clean(inst["base_commit"])
        print(f"{iid:22s}: before_pass={str(ok_before):5s}  after_gold_pass={str(ok_after):5s} ({dt:.1f}s) | {msg_after[:70]}", flush=True)


def build_prompt(inst):
    checkout_clean(inst["base_commit"])
    m = re.search(r"^--- a/(\S+)\n\+\+\+ b/\S+\n@@ -(\d+)", inst["patch"], re.M)
    path, line = m.group(1), int(m.group(2))
    src = open(os.path.join(REPO, path), encoding="utf-8").read().split("\n")
    lo, hi = max(0, line - 60), min(len(src), line + 60)
    excerpt = "\n".join(f"{i+1:5d}| {src[i]}" for i in range(lo, hi))
    sym_ctx = collect_sibling_signatures(path, excerpt)
    prompt = f"""次の GitHub issue を修正してください。

## Issue
{inst['problem_statement'].strip()}

## 修正対象のファイル `{path}`（{lo+1}〜{hi} 行目。行番号と `| ` は含めずに書くこと）
```
{excerpt}
```
{sym_ctx}
## 出力形式
修正は、次の形式の編集ブロックだけで答えてください。説明は不要です。SEARCH は元のコードと一字一句同じにし、数行で十分です。
<<<<<<< SEARCH
（元のコードの数行）
=======
（置き換えた数行）
>>>>>>> REPLACE
"""
    return path, prompt


def attempt_once(inst, path, messages, extra_body, port=8080):
    checkout_clean(inst["base_commit"])
    body = {
        "model": "x",
        "messages": messages,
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
    t_first, cut = None, False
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
            rc, ct = dl.get("reasoning_content"), dl.get("content")
            if rc:
                if t_first is None: t_first = time.time() - t0
                reasoning += rc; r_chunks += 1
            if ct:
                if t_first is None: t_first = time.time() - t0
                content += ct; c_chunks += 1
        if ">>>>>>> REPLACE" in content:
            cut = True
            break
    resp.close()
    t_llm = time.time() - t0
    prefill_s = t_first or 0.0
    gen_s = max(t_llm - prefill_s, 1e-6)

    blocks = re.findall(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE", content, re.S)
    fp = os.path.join(REPO, path)
    text = open(fp, encoding="utf-8").read()
    applied = 0
    for s, r in blocks:
        if s in text:
            text = text.replace(s, r, 1)
            applied += 1
    open(fp, "w", encoding="utf-8", newline="\n").write(text)

    t1 = time.time()
    if applied > 0:
        ok, msg = run_tests(inst)
    else:
        ok, msg = False, "no SEARCH block applied (make sure SEARCH matches the file verbatim)"
    t_test = time.time() - t1
    checkout_clean(inst["base_commit"])
    return dict(
        applied=applied,
        resolved=bool(applied and ok),
        msg=msg[-900:],
        content=content[-1200:],
        cut=cut,
        r_chunks=r_chunks,
        c_chunks=c_chunks,
        prefill_s=round(prefill_s, 2),
        gen_s=round(gen_s, 2),
        test_s=round(t_test, 2),
        total_s=round(t_llm + t_test, 2),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-gold", action="store_true")
    ap.add_argument("--modes", default="budget768_bo3,base_1")
    ap.add_argument("--only", default="")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "d3_swe5.jsonl"))
    a = ap.parse_args()

    if a.verify_gold:
        verify_gold()
        return

    insts = load_instances()
    if a.only:
        want = set(a.only.split(","))
        insts = [x for x in insts if x["instance_id"] in want]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for mode in a.modes.split(","):
        print(f"\n================ MODE: {mode} ================", flush=True)
        extra = {"reasoning_budget_tokens": 768} if mode.startswith("budget768") else {}
        max_tries = 3 if (mode.endswith("_bo3") or mode.endswith("_fb3")) else 1
        use_fb = mode.endswith("_fb3")
        solved_first, solved_any, tot_time = 0, 0, 0.0
        for inst in insts:
            iid = inst["instance_id"]
            path, prompt = build_prompt(inst)
            messages = [{"role": "user", "content": prompt}]
            tries = []
            task_s = 0.0
            for k in range(1, max_tries + 1):
                r = attempt_once(inst, path, messages, extra, port=a.port)
                last_content = r.pop("content", "")
                r["mode"] = mode; r["instance"] = iid; r["try"] = k
                tries.append(r); task_s += r["total_s"]
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(
                    f"  {iid:20s} try {k}/{max_tries}: resolved={str(r['resolved']):5s} "
                    f"think={r['r_chunks']:4d}t prefill={r['prefill_s']:5.1f}s gen={r['gen_s']:5.1f}s "
                    f"test={r['test_s']:4.1f}s | {r['msg'][:80]}",
                    flush=True,
                )
                if r["resolved"]:
                    break
                if use_fb and k < max_tries:
                    messages = messages + [
                        {"role": "assistant", "content": last_content or "(no valid edit block)"},
                        {"role": "user", "content": f"テストが失敗しました:\n```\n{r['msg']}\n```\n原因を確認し、元のファイルに対する正しい SEARCH/REPLACE ブロックのみを出力してください。"},
                    ]
            if tries[0]["resolved"]: solved_first += 1
            if any(x["resolved"] for x in tries): solved_any += 1
            tot_time += task_s
        print(
            f"SUMMARY {mode}: pass@1={solved_first}/{len(insts)}  "
            f"pass@{max_tries}={solved_any}/{len(insts)}  total_time={tot_time:.1f}s "
            f"(avg {tot_time/len(insts):.1f}s/task)",
            flush=True,
        )


if __name__ == "__main__":
    main()

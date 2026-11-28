#!/usr/bin/env python3
"""
bench_humaneval.py
==================
Runs the full 164-problem OpenAI HumanEval benchmark (Pass@1, greedy T=0.0)
against the local Sync-XS OpenAI-compatible server (http://127.0.0.1:8080/v1).

- Isolated subprocess execution with 5s timeout per problem
- Resumable JSONL output (results/humaneval_sync_xs.jsonl)
- Summary JSON output (results/humaneval_sync_xs_summary.json)
"""
import argparse
import gzip
import json
import re
import subprocess
import sys
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "HumanEval.jsonl.gz"
DEFAULT_OUT = ROOT / "results" / "humaneval_sync_xs.jsonl"
DEFAULT_SUMMARY = ROOT / "results" / "humaneval_sync_xs_summary.json"

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Complete the given Python function accurately. "
    "Output ONLY the complete Python code (including any needed imports and the function definition) "
    "inside a single ```python ... ``` code block, with no extra explanation."
)


def extract_code(text: str, prompt: str, entry_point: str) -> str:
    # Strip any leaked <think>...</think> blocks if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    code = blocks[-1] if blocks else text

    # If the model returned only the indented body without def <entry_point>, prepend prompt
    if not re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.MULTILINE):
        # Ensure proper indentation if body isn't indented
        lines = code.splitlines()
        if lines and not lines[0].startswith((" ", "\t")):
            code = "\n".join(("    " + l if l.strip() else "") for l in lines)
        return prompt + "\n" + code + "\n"

    # If model included def <entry_point>, preserve imports/helpers from prompt if missing
    prompt_header = prompt.split(f"def {entry_point}")[0]
    return prompt_header + "\n" + code + "\n"


def run_test(candidate_code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    script = f"{candidate_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, "ok"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (err[-1] if err else f"exit={proc.returncode}")[:200]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"exec_error: {e}"[:200]


def query_model(base_url: str, model: str, prompt: str, max_tokens: int, temperature: float, timeout_s: int) -> tuple[str, dict, float]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{prompt}```"},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    last_err = None
    for attempt in range(1, 4):
        try:
            t0 = time.perf_counter()
            resp = requests.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, timeout=timeout_s)
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                time.sleep(2 * attempt)
                continue
            data = resp.json()
            elapsed = time.perf_counter() - t0
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            usage = data.get("usage") or {}
            return content, usage, elapsed
        except Exception as e:
            last_err = str(e)
            time.sleep(2 * attempt)
    raise RuntimeError(last_err or "unknown api error")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen3.8-flash-next-sync-xs")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all 164 problems")
    ap.add_argument("--fresh", action="store_true", help="Ignore existing results and start from scratch")
    args = ap.parse_args()

    with gzip.open(args.data, "rt", encoding="utf-8") as f:
        problems = [json.loads(line) for line in f]
    if args.limit > 0:
        problems = problems[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if not args.fresh and args.out.exists():
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[rec["task_id"]] = rec
        print(f"Resuming: {len(done)}/{len(problems)} already completed.", flush=True)
    elif args.fresh and args.out.exists():
        args.out.unlink()

    t_start = time.perf_counter()
    with open(args.out, "a", encoding="utf-8") as fout:
        for idx, prob in enumerate(problems, 1):
            tid = prob["task_id"]
            if tid in done:
                continue
            try:
                raw, usage, elapsed = query_model(
                    args.base_url, args.model, prob["prompt"], args.max_tokens, args.temperature, timeout_s=180
                )
                cand = extract_code(raw, prob["prompt"], prob["entry_point"])
                passed, status = run_test(cand, prob["test"], prob["entry_point"])
                comp_toks = usage.get("completion_tokens", 0)
                tps = round(comp_toks / elapsed, 2) if elapsed > 0 and comp_toks > 0 else 0.0
            except Exception as e:
                passed, status, comp_toks, elapsed, tps = False, f"api_error: {e}"[:200], 0, 0.0, 0.0

            rec = {
                "task_id": tid,
                "passed": passed,
                "status": status,
                "completion_tokens": comp_toks,
                "elapsed_s": round(elapsed, 2),
                "tok_per_s": tps,
            }
            done[tid] = rec
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            n_done = len(done)
            n_pass = sum(1 for r in done.values() if r["passed"])
            if idx % 10 == 0 or idx == len(problems) or not passed:
                mark = "PASS" if passed else f"FAIL ({status})"
                print(
                    f"[{n_done:3d}/{len(problems)}] {tid:<14s} {mark:<35s} "
                    f"{comp_toks:4d}t {elapsed:5.1f}s ({tps:5.1f} tok/s) | running Pass@1: {n_pass}/{n_done} ({100.0*n_pass/n_done:.1f}%)",
                    flush=True,
                )

    total = len(problems)
    ordered = [done[p["task_id"]] for p in problems if p["task_id"] in done]
    n_pass = sum(1 for r in ordered if r["passed"])
    tot_toks = sum(r["completion_tokens"] for r in ordered)
    tot_api_s = sum(r["elapsed_s"] for r in ordered)
    avg_tps = round(tot_toks / tot_api_s, 2) if tot_api_s > 0 else 0.0
    wall_s = round(time.perf_counter() - t_start, 1)

    summary = {
        "benchmark": "HumanEval",
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "total": total,
        "passed": n_pass,
        "pass_at_1_pct": round(100.0 * n_pass / total, 2) if total else 0.0,
        "total_completion_tokens": tot_toks,
        "total_api_seconds": round(tot_api_s, 1),
        "avg_tok_per_s": avg_tps,
        "wall_seconds": wall_s,
        "failed_tasks": [
            {"task_id": r["task_id"], "status": r["status"]} for r in ordered if not r["passed"]
        ],
    }
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== HumanEval SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

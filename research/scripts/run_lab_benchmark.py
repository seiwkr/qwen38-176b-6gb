#!/usr/bin/env python3
"""
run_lab_benchmark.py
====================
AgentLaboratory (`mle-solver`) x `workflow-eval` Automated Experiment Runner.

Architecture (Fast-Fail Funnel):
  - Gate 1 (Throughput Benchmark via `llama-bench.exe`):
    100% non-interactive, zero-warmup (`-r 1 --no-warmup -p 64 -n 32`).
    Measures exact `pp64` (Prefill tok/s) and `tg32` (Decode tok/s) in ~12-45s per run.
  - Gate 2 (3-Bug Code Repair & Unittest Verification via `llama-completion.exe -no-cnv`):
    Feeds the buggy `parse_trade_log` function (3 bugs: whitespace lines, inverted BUY/SELL signs,
    overwriting instead of accumulating per ticker), extracts the generated Python function,
    and executes `unittest` against it (`Exit code 0` + `OK` required to PASS).
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from patch_active_experts import set_active_experts

LLAMA_BENCH = Path(r"llama-bench.exe")
LLAMA_COMPLETION = Path(r"llama-completion.exe")
DEFAULT_MODEL = Path(r".\models\Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf")
RESULTS_LOG = Path(r".\results\lab_results.jsonl")
WORK_DIR = Path(r".\tests\agent_test_sandbox")

GATE2_BUGFIX_PROMPT = (
    "<|im_start|>system\nYou are an expert Python engineer. Output only valid Python code.<|im_end|>\n"
    "<|im_start|>user\nFix all 3 bugs in `parse_trade_log(lines: list[str]) -> dict[str, float]`:\n"
    "1. Ignore empty or whitespace-only lines (`not line.strip()`) and comment lines starting with `#`.\n"
    "2. `BUY` is negative cash flow (`-qty * price`) and `SELL` is positive cash flow (`+qty * price`).\n"
    "3. Accumulate net cash flow per ticker across multiple trades instead of overwriting.\n\n"
    "Buggy code:\n```python\n"
    "def parse_trade_log(lines: list[str]) -> dict[str, float]:\n"
    "    totals = {}\n"
    "    for line in lines:\n"
    "        if not line or line.startswith('#'):\n"
    "            continue\n"
    "        ticker, side, qty, price = line.split(',')\n"
    "        amount = int(qty) * float(price)\n"
    "        if side == 'BUY':\n"
    "            totals[ticker] = amount\n"
    "        elif side == 'SELL':\n"
    "            totals[ticker] = -amount\n"
    "    return totals\n```\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n</think>\n```python\ndef parse_trade_log(lines: list[str]) -> dict[str, float]:\n"
)

UNIT_TEST_HARNESS = '''
import unittest

class TestTradeParser(unittest.TestCase):
    def test_buy_and_sell_accumulation(self):
        lines = [
            "# trade log",
            "",
            "   ",
            "AAPL,BUY,10,100.0",
            "AAPL,SELL,5,120.0",
            "MSFT,SELL,2,250.0",
        ]
        res = parse_trade_log(lines)
        self.assertAlmostEqual(res["AAPL"], -1000.0 + 600.0)
        self.assertAlmostEqual(res["MSFT"], 500.0)

if __name__ == "__main__":
    unittest.main()
'''


def run_gate1_bench(
    model: Path,
    n_cpu_moe: str,
    threads: str,
    n_prompt: int = 64,
    n_gen: int = 32,
    timeout_s: int = 120,
    extra_args: list[str] | None = None
) -> tuple[list[dict], float, bool]:
    cmd = [
        str(LLAMA_BENCH),
        "-m", str(model),
        "-r", "1",
        "--no-warmup",
        "-p", str(n_prompt),
        "-n", str(n_gen),
        "-ngl", "99",
        "-ncmoe", str(n_cpu_moe),
        "-t", str(threads),
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-o", "jsonl",
    ]
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        stdout, stderr = proc.communicate()

    elapsed = round(time.time() - t0, 2)
    rows = []
    for line in (stdout or "").splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                rows.append({
                    "test": f"pp{obj.get('n_prompt')}" if obj.get("n_prompt", 0) > 0 else f"tg{obj.get('n_gen')}",
                    "n_prompt": obj.get("n_prompt"),
                    "n_gen": obj.get("n_gen"),
                    "n_cpu_moe": obj.get("n_cpu_moe"),
                    "threads": obj.get("n_threads"),
                    "avg_ts": round(float(obj.get("avg_ts", 0.0)), 2),
                })
            except Exception:
                pass
    return rows, elapsed, timed_out


def verify_bugfix_code(generated_tail: str) -> tuple[bool, str, str]:
    code_body = "def parse_trade_log(lines: list[str]) -> dict[str, float]:\n" + generated_tail
    if "```" in code_body:
        code_body = code_body.split("```")[0]
    if "<|im_end|>" in code_body:
        code_body = code_body.split("<|im_end|>")[0]
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    test_script = WORK_DIR / "verify_gate2.py"
    test_script.write_text(code_body + "\n\n" + UNIT_TEST_HARNESS, encoding="utf-8")
    res = subprocess.run(["python", str(test_script)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
    passed = (res.returncode == 0 and "OK" in (res.stderr or ""))
    return passed, (res.stderr or res.stdout or "").strip()[-200:], code_body.strip()


def run_gate2_quality(model: Path, n_cpu_moe: int, threads: int, timeout_s: int = 120) -> dict:
    cmd = [
        str(LLAMA_COMPLETION),
        "-m", str(model),
        "-ngl", "99",
        "--n-cpu-moe", str(n_cpu_moe),
        "-c", "1024",
        "-b", "512",
        "-t", str(threads),
        "--flash-attn", "on",
        "--cache-type-k", "q4_0",
        "--cache-type-v", "q4_0",
        "-n", "160",
        "--temp", "0.0",
        "-no-cnv",
        "--special",
        "--no-warmup",
        "--perf",
        "--no-display-prompt",
        "-p", GATE2_BUGFIX_PROMPT,
    ]
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        stdout, stderr = proc.communicate()

    elapsed = round(time.time() - t0, 2)
    out = (stdout or "")
    combined = out + "\n" + (stderr or "")
    p_m = re.search(r"prompt eval time\s*=\s*[\d.]+\s*ms\s*/\s*\d+\s*tokens\s*\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)", combined)
    e_m = re.search(r"eval time\s*=\s*[\d.]+\s*ms\s*/\s*\d+\s*runs\s*\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)", combined)
    prefill_tps = float(p_m.group(1)) if p_m else 0.0
    decode_tps = float(e_m.group(1)) if e_m else 0.0

    if not timed_out:
        passed, ut_log, clean_code = verify_bugfix_code(out)
    else:
        passed, ut_log, clean_code = False, "Timed out", out[:200]

    return {
        "passed": passed,
        "timed_out": timed_out,
        "prefill_tok_s": round(prefill_tps, 2),
        "decode_tok_s": round(decode_tps, 2),
        "wall_s": elapsed,
        "unittest": ut_log,
        "code": clean_code[:450],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", default="Exp-0_Top10")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--n-cpu-moe", default="48")
    ap.add_argument("--threads", default="8")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--gates", type=int, default=2, choices=[1, 2])
    ap.add_argument("--skip-gate1", action="store_true")
    args = ap.parse_args()

    set_active_experts(args.model, args.top_k)
    print(f"\n=== [{args.exp_id}] model={args.model.name} | top_k={args.top_k} | ncmoe={args.n_cpu_moe} | threads={args.threads} ===", flush=True)

    rec = {"exp_id": args.exp_id, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": args.model.name, "top_k": args.top_k}
    if not args.skip_gate1:
        rows, wall, to = run_gate1_bench(args.model, args.n_cpu_moe, args.threads, timeout_s=args.timeout)
        print(f"  [Gate 1 Bench] wall={wall}s | timeout={to} | rows={rows}", flush=True)
        rec["gate1_bench"] = rows
        rec["wall_s"] = wall

    if args.gates >= 2:
        g2 = run_gate2_quality(args.model, int(str(args.n_cpu_moe).split(",")[0]), int(str(args.threads).split(",")[0]), timeout_s=args.timeout)
        print(f"  [Gate 2 3-Bug Unittest] PASS={g2['passed']} | Prefill={g2['prefill_tok_s']} tok/s | Decode={g2['decode_tok_s']} tok/s | Wall={g2['wall_s']}s", flush=True)
        print(f"    Unittest: {g2['unittest']!r}", flush=True)
        print(f"    Code:\n{g2['code']}", flush=True)
        rec["gate2_quality"] = g2

    with open(RESULTS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

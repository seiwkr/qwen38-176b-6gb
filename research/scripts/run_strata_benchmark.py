#!/usr/bin/env python3
"""
run_strata_benchmark.py
=======================
AgentLaboratory (`mle-solver`) x `workflow-eval` Benchmark Runner for Strata Engine.

Tests Strata's speculative decoding (`spec`, `lookup-max-t`, `mtp`/`dflash2`) and
dynamic GPU Expert Cache (`expert-cache`) on the 100%-RAM-resident 160E (20.16 GB, Top-8) model.

Safety & Bounded Execution:
  - Hard timeouts on every subprocess and HTTP request (max 120s per step).
  - Always stops the Strata server (`strata launch --stop`) in a `finally` block.
"""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from patch_active_experts import set_active_experts
from run_lab_benchmark import verify_bugfix_code

ROOT_DIR = Path(__file__).resolve().parents[2] if Path(__file__).resolve().parent.parent.name == "research" else Path(__file__).resolve().parent.parent
STRATA_CMD = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Strata" / "terminal" / "current" / "bin" / "strata.cmd"
DEFAULT_MODEL_DIR = ROOT_DIR / "models"
DEFAULT_SHARD1 = DEFAULT_MODEL_DIR / "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf"
RESULTS_LOG = ROOT_DIR / "results" / "lab_results.jsonl"


def run_cmd(args: list[str], timeout_s: int = 120) -> tuple[int, str, float]:
    t0 = time.time()
    proc = subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        code = -1
    return code, (out or ""), round(time.time() - t0, 2)


def test_http_bugfix(port: int = 8080, run_tag: str = "v1") -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    messages = [
        {"role": "system", "content": f"You are an expert Python engineer ({run_tag}). Reply ONLY with the fixed Python function inside a ```python block. Do not include commentary."},
        {"role": "user", "content": (
            "Fix all 3 bugs in `parse_trade_log(lines: list[str]) -> dict[str, float]`:\n"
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
            "    return totals\n```"
        )}
    ]
    payload = {
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 256,
        "reasoning_effort": "low",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = round(time.time() - t0, 2)

    usage = data.get("usage", {})
    timings = data.get("timings", {})
    p_tok = usage.get("prompt_tokens", 0)
    c_tok = usage.get("completion_tokens", 0)
    p_tps = timings.get("prompt_per_second") or 0.0
    c_tps = timings.get("predicted_per_second") or (c_tok / elapsed if elapsed > 0 else 0.0)

    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    m = re.search(r"def parse_trade_log\(lines:[\s\S]*", content)
    tail = m.group(0).split("\n", 1)[1] if m and "\n" in m.group(0) else content
    passed, ut_log, clean_code = verify_bugfix_code(tail)

    return {
        "passed": passed,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "prefill_tok_s": round(float(p_tps), 2),
        "decode_tok_s": round(float(c_tps), 2),
        "effective_wall_tok_s": round(c_tok / elapsed, 2) if elapsed > 0 else 0.0,
        "wall_s": elapsed,
        "unittest": ut_log,
        "timings_raw": timings,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--expert-cache", type=int, default=384, help="Total GPU expert cache slots across 48 layers (48=0.09GiB, 384=0.73GiB, 480=0.91GiB)")
    ap.add_argument("--spec", type=int, default=4, help="Speculative decoding draft depth (e.g. 2, 4, 6)")
    ap.add_argument("--lookup-max-t", type=int, default=65536, help="Prompt lookup max tokens (0 = off, 65536 = on)")
    ap.add_argument("--mtp", default="off", choices=["on", "off"])
    ap.add_argument("--drafting", default="off", choices=["auto", "mtp", "dflash2", "off"])
    ap.add_argument("--context", default="32k")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--shard1", type=Path, default=DEFAULT_SHARD1)
    ap.add_argument("--data-dir", type=str, default="", help="Custom --data-dir for Strata packs")
    ap.add_argument("--expert-profile", type=str, default="", help="Custom STRP expert-profile.bin path")
    ap.add_argument("--vram-reserve-mib", type=int, default=512, help="VRAM safety reserve in MiB to prevent WDDM paging")
    ap.add_argument("--pool-cores", type=str, default="", help="Explicit logical processor list, e.g. 1,2,3,4,5,6,7,8,9,10,11")
    ap.add_argument("--extra-set", nargs="*", default=[], help="Additional --set KEY=VAL items")
    ap.add_argument("--skip-codex-check", action="store_true")
    ap.add_argument("--save-preset", default="")
    args = ap.parse_args()

    set_active_experts(args.shard1, args.top_k)

    # Stop any existing Strata instance first
    run_cmd([str(STRATA_CMD), "launch", "--stop"], timeout_s=30)

    launch_cmd = [
        str(STRATA_CMD), "launch",
        "--model-path", str(args.model_dir),
        "--context", args.context,
        "--kv", "q4_0",
        "--vision", "off",
        "--drafting", args.drafting,
        "--mtp", args.mtp,
        "--set", f"expert-cache={args.expert_cache}",
        "--set", "expert-cache-per-layer=on",
        "--set", f"spec={args.spec}",
        "--set", f"lookup-max-t={args.lookup_max_t}",
        "--set", "kv-grow=on",
        "--set", f"vram-reserve-mib={args.vram_reserve_mib}",
        "--tune", "skip",
        "--access", "local",
        "--port", "8080",
        "--restart",
        "--yes",
        "--no-tui",
    ]
    if args.pool_cores:
        launch_cmd.extend(["--pool-cores", args.pool_cores])
    if args.data_dir:
        launch_cmd.extend(["--data-dir", args.data_dir])
    if args.expert_profile:
        launch_cmd.extend(["--set", f"expert-profile={args.expert_profile}"])
    for kv in args.extra_set:
        launch_cmd.extend(["--set", kv])
    if args.save_preset:
        launch_cmd.extend(["--save-preset", args.save_preset])

    print(f"\n=== Launching Strata [{args.exp_id}] ===", flush=True)
    print("Command:", " ".join(launch_cmd), flush=True)

    try:
        code, launch_out, launch_s = run_cmd(launch_cmd, timeout_s=120)
        print(f"[Strata Launch] exit={code} in {launch_s}s\n{launch_out}", flush=True)
        if code != 0:
            return

        check_out = ""
        if not args.skip_codex_check:
            print("\n--- [Gate 1: `strata connect codex --check`] ---", flush=True)
            c_code, check_out, check_s = run_cmd([str(STRATA_CMD), "connect", "codex", "--check"], timeout_s=90)
            print(f"[Codex Check] exit={c_code} in {check_s}s\n{check_out}", flush=True)

        print("\n--- [Gate 2 (Pass 1 - Cold Cache): 3-Bug `parse_trade_log` Repair + Unittest] ---", flush=True)
        g2_cold = test_http_bugfix(8080, run_tag="v1")
        print(f"[Gate 2 Cold] PASS={g2_cold['passed']} | Decode={g2_cold['decode_tok_s']} tok/s | Prefill={g2_cold['prefill_tok_s']} tok/s | Elapsed={g2_cold['wall_s']}s", flush=True)
        print(f"  Timings: {g2_cold['timings_raw']}", flush=True)

        print("\n--- [Gate 2 (Pass 2 - Warm Cache, Fresh Prompt): 3-Bug `parse_trade_log` Repair + Unittest] ---", flush=True)
        g2 = test_http_bugfix(8080, run_tag="v2")
        print(f"[Gate 2 Warm] PASS={g2['passed']} | Decode={g2['decode_tok_s']} tok/s (Wall={g2['effective_wall_tok_s']} tok/s) | Prefill={g2['prefill_tok_s']} tok/s | Elapsed={g2['wall_s']}s", flush=True)
        print(f"  Timings: {g2['timings_raw']}", flush=True)
        print(f"  Unittest: {g2['unittest']!r}", flush=True)

        rec = {
            "exp_id": args.exp_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "engine": "Strata 0.2.18",
            "model": args.shard1.name,
            "top_k": args.top_k,
            "expert_cache": args.expert_cache,
            "spec": args.spec,
            "lookup_max_t": args.lookup_max_t,
            "launch_s": launch_s,
            "codex_check_out": check_out.strip(),
            "gate2_bugfix": g2,
        }
        with open(RESULTS_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        run_cmd([str(STRATA_CMD), "launch", "--stop"], timeout_s=30)


if __name__ == "__main__":
    main()

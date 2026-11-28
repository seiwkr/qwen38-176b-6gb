#!/usr/bin/env python3
"""
sweep_expert_cache.py
=====================
Boot the Sync-XS 6GB server once per configuration, run the 7-task JP/logic suite,
and record quality, decode speed, VRAM expert-cache hit rate, VRAM headroom and GPU power.

Each configuration is a JSON object of overrides for bench_sync_xs_6gb.build_config plus
"name" and optional "env" (extra engine environment variables).

  python sweep_expert_cache.py --preset cache
  python sweep_expert_cache.py --configs '[{"name":"x","expert_cache":"auto"}]'

Results are appended to cache_sweep_results.jsonl.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from bench_jp_logic_suite import run_suite
from bench_sync_xs_6gb import LAB, SERVE_ROOT, build_config, wait_health

ROOT = Path(__file__).resolve().parent.parent  # repository root
RESULTS = ROOT / "results" / "cache_sweep_results.jsonl"
GOLDEN = dict(
    use_mtp=False, dflash2_pack="", expert_cache="48", vram_reserve_mib=512, max_context=16384,
    kv_format="q4_0", prefill_chunk="256", suffix_draft=2, resident_budget_gib=9, pool_cores="",
    tail_skip_default=7, buffered_file_tier=True, no_hc_q8=False, kv_resident=0, uncensored=False,
)

PRESETS = {
    # how many VRAM slots per layer, and what freeing VRAM buys
    "cache": [
        {"name": "c48_golden"},
        {"name": "c96", "expert_cache": "96"},
        {"name": "c192", "expert_cache": "192"},
        {"name": "c_auto", "expert_cache": "auto"},
        {"name": "c_auto_nohcq8", "expert_cache": "auto", "no_hc_q8": True},
        {"name": "c_auto_nohcq8_res0", "expert_cache": "auto", "no_hc_q8": True, "vram_reserve_mib": 0},
    ],
}


class PowerSampler:
    """Samples GPU board power with nvidia-smi every 500 ms."""

    def __init__(self):
        self.samples: list[float] = []
        self.proc = None
        self.thread = None

    def start(self):
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw,memory.used", "--format=csv,noheader,nounits", "-lms", "500"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                p, m = line.split(",")
                self.samples.append(float(p))
            except ValueError:
                pass

    def stop(self) -> dict:
        if self.proc:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        s = self.samples
        return {"gpu_power_avg_w": round(sum(s) / len(s), 2) if s else None,
                "gpu_power_max_w": max(s) if s else None, "power_samples": len(s)}


def parse_log(text: str) -> dict:
    hits = lookups = 0
    for h, n in re.findall(r"decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)", text):
        hits += int(h)
        lookups += int(n)
    pcie = re.findall(r"(\d+) more read by the GPU over PCIe or from another GPU \(([\d.]+)% of all (\d+) routed\)", text)
    pcie_read = sum(int(a) for a, _, _ in pcie)
    routed = sum(int(c) for _, _, c in pcie)
    slots = re.findall(r"expert cache (\d+) slots, ([\d.]+) GiB of VRAM", text)
    vram_free = re.findall(r"(\d+) MiB of VRAM free with everything loaded", text)
    free_at_start = re.findall(r"only (\d+) MiB of VRAM free at the start of this request", text)
    windows = re.findall(r"decode timing: .*?([\d.]+) ms/window = adapt wait [\d.]+ \+ verify [\d.]+ \(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+)", text)
    lag = re.findall(r"the GPU waited for the CPU rows ([\d.]+).*?for the PCIe share ([\d.]+)", text)
    route_res = [ln.strip() for ln in text.splitlines() if "route-resident" in ln or "residency-biased" in ln]
    tail = re.findall(r"route tail skip: (\d+) missed experts skipped", text)
    return {
        "cache_slots": int(slots[-1][0]) if slots else None,
        "cache_gib": float(slots[-1][1]) if slots else None,
        "vram_free_loaded_mib": int(vram_free[-1]) if vram_free else None,
        "vram_free_min_at_request_mib": min(int(x) for x in free_at_start) if free_at_start else None,
        "hit_rate": round(hits / lookups, 4) if lookups else None,
        "hits": hits, "lookups": lookups,
        "pcie_share_of_routed": round(pcie_read / routed, 4) if routed else None,
        "ms_per_window_last": float(windows[-1][0]) if windows else None,
        "gpu_wait_cpu_rows_ms_last": float(lag[-1][0]) if lag else None,
        "gpu_wait_pcie_ms_last": float(lag[-1][1]) if lag else None,
        "tail_skipped_total": int(tail[-1]) if tail else None,
        "route_resident_lines": route_res[-6:],
    }


E160_ENGINE = Path(os.environ["LOCALAPPDATA"]) / "Strata" / "components" / "engine" / "0.1.64-windows-x86_64-cuda-cuda13"
E160_PACK = ROOT / "strata_data_160e" / "packs" / "coder-iq1_m"
E160_GGUF = ROOT / "models_160e" / "Qwen3.8-Flash-Next-Coder-160E-00001-of-00002.gguf"
E160_PLE = ROOT / "models_160e" / "Qwen3.8-Flash-Next-Coder-160E-00002-of-00002.gguf"


def build_160e_config(port: int, expert_cache: str = "48", resident: bool = True, resident_budget_gib: int = 14,
                      vram_reserve_mib: int = 512, env: dict | None = None, extra_args: list | None = None) -> dict:
    """The 160E pruned Coder pack on the Strata 0.1.64 engine (the launcher's coder-160e-fast args)."""
    args = [
        "--pack", str(E160_PACK), "--native", str(E160_GGUF), "--ple-gguf", str(E160_PLE),
        "--prefill", "auto", "--max-context", "16384", "--kv", "q4_0",
        "--expert-cache", str(expert_cache), "--expert-cache-per-layer",
        "--spec", "4", "--lookup-max-t", "4", "--kv-grow", "--vram-reserve-mib", str(vram_reserve_mib),
        "--expert-profile", str(ROOT / "data" / "profiles" / "expert-profile-160e.bin"),
        "--suffix-draft", "2", "--conversation-cache-mib", "512", "--prompt-cache", "2",
    ]
    if resident:
        args += ["--resident-experts", "--resident-budget-gib", str(resident_budget_gib),
                 "--adapt-async", "1", "--adapt-min-gain", "3"]
    else:
        args += ["--mmap-experts"]
    args += list(extra_args or [])
    return {
        "exe": str(E160_ENGINE / "strata.exe"), "lib_dirs": [str(E160_ENGINE)], "cwd": str(LAB),
        "tokenizer": str(E160_PACK / "tokenizer"), "model_name": "qwen3.8-flash-next-coder-160e",
        "reasoning_close_retry": False, "port": port, "gpu": 0, "gpus_asked": True,
        "args": args, "env": dict(env or {}),
    }


def run_one(cfg_over: dict, port: int, tail_skip: int, suite_kw: dict | None = None) -> dict:
    over = dict(cfg_over)
    name = over.pop("name")
    env = over.pop("env", {})
    ready_timeout = int(over.pop("ready_timeout_s", 300))
    extra_args = over.pop("extra_args", [])   # appended to the engine's arguments (e.g. ["--mtp-q4", "all"])
    drop_args = over.pop("drop_args", [])     # removed from the arguments, with the value that follows each
    bench = over.pop("bench", "suite")        # "copy": bench_copy_edit.py (copy-heavy coding), else the 7-task suite
    exe_override = over.pop("exe", None)      # another strata.exe (its folder holds the DLLs), e.g. the patched build
    if over.pop("base", "syncxs") == "160e":
        cfg = build_160e_config(port, env=env, **over)
    else:
        params = {**GOLDEN, **over}
        cfg_path, _ = build_config(port=port, extra_env=env, **params)
        # keep the user's config / log untouched: write this run's own config and log
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for flag in drop_args:
        if flag in cfg["args"]:
            i = cfg["args"].index(flag)
            del cfg["args"][i:i + 2]
    cfg["args"] += list(extra_args)
    if exe_override:
        cfg["exe"] = str(exe_override)
        cfg["lib_dirs"] = [str(Path(exe_override).parent)]
    log_path = LAB / f"sweep_{name}.engine.log"
    cfg["log"] = str(log_path)
    run_cfg = LAB / f"sweep_{name}.config.json"
    run_cfg.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    if log_path.exists():
        log_path.unlink()

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = str(SERVE_ROOT)
    srv_log = open(LAB / f"sweep_{name}.server.log", "w", encoding="utf-8")
    print(f"\n=== [{name}] starting ({json.dumps(cfg_over, ensure_ascii=False)}) ===", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        [sys.executable, "-m", "serve.server", "--engine", "strata", "--config", str(run_cfg), "--port", str(port)],
        cwd=str(SERVE_ROOT), env=srv_env, stdout=srv_log, stderr=subprocess.STDOUT,
    )
    rec = {"name": name, "overrides": cfg_over, "tail_skip": tail_skip, "suite": suite_kw or {},
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        if not wait_health(port, timeout_s=ready_timeout):
            rec["error"] = f"not ready in {ready_timeout} s (rc={proc.poll()})"
            return rec
        rec["launch_s"] = round(time.time() - t0, 1)
        ps = PowerSampler()
        ps.start()
        try:
            if bench == "copy":   # the copy-heavy coding benchmark (bench_copy_edit.py) instead of the 7-task suite
                import bench_copy_edit
                res = bench_copy_edit.run(port, extra_payload={"strata_tune": {"tail_skip": tail_skip}})
            else:
                res = run_suite(port, extra_payload={"strata_tune": {"tail_skip": tail_skip}}, **(suite_kw or {}))
        finally:
            rec.update(ps.stop())
        rec.update({
            "passed_count": res["passed_count"],
            "avg_fresh_decode_tok_s": res["avg_fresh_decode_tok_s"],
            "code_decode_tok_s": res["code_decode_tok_s"],
            "total_wall_s": res["total_wall_s"],
            "snippets": res.get("snippets"),
            "tasks": {k: {"passed": v["passed"], "decode_tok_s": v["decode_tok_s"], "detail": v["detail"],
                          "completion_tokens": v.get("completion_tokens")}
                      for k, v in res["tasks"].items()},
        })
    except Exception as e:  # keep the sweep going
        rec["error"] = repr(e)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()
        time.sleep(3)
        if log_path.exists():
            rec.update(parse_log(log_path.read_text(encoding="utf-8", errors="replace")))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--configs", help="JSON list of configurations")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--tail-skip", type=int, default=7)
    ap.add_argument("--puzzle-max-tokens", type=int, default=512)
    ap.add_argument("--puzzle-prompt", default="v1", choices=["v1", "v2"])
    args = ap.parse_args()
    configs = json.loads(args.configs) if args.configs else PRESETS[args.preset or "cache"]

    user_cfg = LAB / "sync_xs_6gb_config.json"
    saved = user_cfg.read_text(encoding="utf-8") if user_cfg.exists() else None
    try:
        for c in configs:
            rec = run_one(c, args.port, args.tail_skip,
                          {"puzzle_max_tokens": args.puzzle_max_tokens, "puzzle_prompt": args.puzzle_prompt})
            with open(RESULTS, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            keys = ("passed_count", "avg_fresh_decode_tok_s", "hit_rate", "pcie_share_of_routed", "cache_slots",
                    "vram_free_loaded_mib", "gpu_power_avg_w", "ms_per_window_last", "error")
            print(f"--> [{rec['name']}] " + " | ".join(f"{k}={rec.get(k)}" for k in keys), flush=True)
            for ln in rec.get("route_resident_lines") or []:
                print("    " + ln[:220], flush=True)
    finally:
        if saved is not None:
            user_cfg.write_text(saved, encoding="utf-8")


if __name__ == "__main__":
    main()

"""Benchmark dense_nq_q4k (RMSE-refined Q4_K, -247.5 MiB VRAM) on 256K + 7-question suite (4 runs) + prefill probe."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(r".")
LAB = ROOT / "sync_strata_lab"
SERVE_ROOT = LAB / "engine" / "serve"
FAST_EXE = LAB / "engine_patched" / "bin" / "strata.exe"
DENSE_DIR = Path(os.environ.get("BENCH_DENSE_DIR", str(LAB / "dense_nq_q4k")))
CFG_PATH = LAB / "sync_xs_dense_q4k_256k.json"
OUT_PATH = ROOT / "results" / "dense_q4k_256k_suite.txt"
PORT = 8080

sys.path.insert(0, str(ROOT / "scripts"))
from bench_sync_xs_6gb import build_config


def wait_health(port: int, timeout: float = 150.0) -> bool:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    time.sleep(2.0)
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def main():
    expert_cache = sys.argv[1] if len(sys.argv) > 1 else "auto"
    vram_res = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    runs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    tag = sys.argv[4] if len(sys.argv) > 4 else f"q4k_256k_{expert_cache}"
    head_alias = (sys.argv[5] != "noalias") if len(sys.argv) > 5 else True
    kv_res = int(sys.argv[6]) if len(sys.argv) > 6 else 20480
    hc_q4 = (sys.argv[7] == "hcq4") if len(sys.argv) > 7 else False

    cfg_path, log_path = build_config(
        port=PORT,
        use_mtp=True,
        dflash2_pack="",
        expert_cache=expert_cache,
        vram_reserve_mib=vram_res,
        max_context=262144,
        kv_format="q4_0",
        prefill_chunk="256",
        suffix_draft=2,
        resident_budget_gib=12,
        pool_cores="",
        tail_skip_default=4,
        buffered_file_tier=True,
        no_hc_q8=False,
        extra_env={
            "STRATA_MTP_EXPERTS_HOST": "1",
            "STRATA_ROUTE_TAIL_SKIP_SPEC": "2",
            "STRATA_QL_DENSE_NQ": str(DENSE_DIR),
            "STRATA_PREFILL_LAYER_MAJOR": "1",
            "STRATA_PREFILL_LM_R": "host",
            "STRATA_PREFILL_LM_MARGIN_MIB": "16",
            "STRATA_PREFILL_LM_TOKENS": "2048",
            "STRATA_EOS_BIAS": "-2",
            "STRATA_LENIENT_M": "3",
            "STRATA_LENIENT_TAU": "0.2",
            **({"STRATA_HC_Q4": "1"} if hc_q4 else {}),
            **({"STRATA_ROUTER_Q8": "1"} if os.environ.get("BENCH_ROUTER_Q8") == "1" else {}),
        },
        kv_resident=kv_res,
        uncensored=False,
    )
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    cfg["exe"] = str(FAST_EXE)
    cfg["lib_dirs"] = [str(LAB / "engine_patched" / "bin")]
    cfg["reasoning_budget_tokens"] = 768
    a = cfg["args"]
    if "--kv-grow" in a:
        a.remove("--kv-grow")
    if head_alias:
        for fl in ("--prefill-head-alias", "--short-read", "0"):
            if fl not in a:
                a.append(fl)
    else:
        cfg["env"].pop("STRATA_PREFILL_LAYER_MAJOR", None)
        cfg["env"].pop("STRATA_PREFILL_LM_R", None)
        cfg["env"].pop("STRATA_PREFILL_LM_MARGIN_MIB", None)
        cfg["env"].pop("STRATA_PREFILL_LM_TOKENS", None)
    if "--spec-min-p" in a:
        a[a.index("--spec-min-p") + 1] = "0.7"
    if "--lookup-max-t" in a:
        a[a.index("--lookup-max-t") + 1] = "16"
    a += ["--lookup-chain", "8"]
    prof = LAB / "engine" / "data" / "expert-profile-workload.bin"
    if prof.exists() and "--expert-profile" in a:
        a[a.index("--expert-profile") + 1] = str(prof)
    guard = LAB / "engine" / "data" / "eos_guard.bin"
    if guard.exists():
        cfg["env"]["STRATA_EOS_GUARD"] = str(guard)

    json.dump(cfg, open(CFG_PATH, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Config written: {CFG_PATH} (expert_cache={expert_cache}, vram_res={vram_res})", flush=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(SERVE_ROOT)
    srv_log = ROOT / "results" / f"{tag}_srv.log"
    with open(srv_log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [sys.executable, "-m", "serve.server", "--engine", "strata", "--config", str(CFG_PATH), "--port", str(PORT)],
            cwd=str(SERVE_ROOT),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
        try:
            if not wait_health(PORT, 150.0):
                print("ERROR: server failed to become healthy!", flush=True)
                sys.exit(1)
            print("Server healthy!", flush=True)
            # Run suite
            out_file = ROOT / "results" / f"{tag}_suite.txt"
            r1 = subprocess.run(
                [sys.executable, "-X", "utf8", str(ROOT / "scripts" / "run_suite_p1024.py"), tag, str(runs)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            # Run prefill probe
            r2 = subprocess.run(
                [sys.executable, "-X", "utf8", str(ROOT / "scripts" / "prefill_probe.py"), "4000,24000", "1"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            combined = f"=== SUITE ({tag}, {runs} runs) ===\n{r1.stdout}\n{r1.stderr}\n=== PREFILL PROBE ===\n{r2.stdout}\n{r2.stderr}\n"
            out_file.write_text(combined, encoding="utf-8")
            print(combined, flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            # Also ensure strata.exe is stopped
            subprocess.run(["taskkill", "/F", "/IM", "strata.exe"], capture_output=True)

    # Print key startup lines from engine log
    lp = Path(log_path)
    if lp.exists():
        print("=== ENGINE LOG HIGHLIGHTS ===", flush=True)
        for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
            if any(k in line for k in ("dense_nq", "expert cache", "VRAM", "layer-major", "super-chunk", "KV streaming", "vram-reserve", "auto")):
                print(line, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
bench_sync_xs_6gb.py
====================
Launches Sync-Strata 0.1.4 CUDA 13 engine directly with hiru2005/Sync-XS (512E JP-calibrated)
on RTX 3060 Laptop (6GB VRAM) + 32GB RAM, bypassing the GUI's <8GB refusal, and runs our
7-task JP + Logic + Math + Coding + Context-Cache benchmark for R10 / R7 / R4 in one boot!
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent / "sync_strata_lab"
ENGINE_BIN = LAB / "engine" / "bin" / "strata.exe"
ENGINE_BIN_DIR = LAB / "engine" / "bin"
SERVE_ROOT = LAB / "engine" / "serve"
TEMPLATE_PATH = LAB / "launcher" / "engine-template.json"
PROFILE_PATH = LAB / "engine" / "data" / "expert-profile-upstream.bin"
_CONSENSUS_CVEC = LAB / "engine" / "data" / "Qwen3.8-Flash-Next-consensus-and-cvec.gguf"
_HUIHUI_CVEC = LAB / "engine" / "data" / "Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf"
_BUNDLED_CVEC = LAB / "engine" / "data" / "Qwen3.8-Flash-Next-experimental-speed-projection.gguf"
CVEC_PATH = _CONSENSUS_CVEC if _CONSENSUS_CVEC.exists() else (_HUIHUI_CVEC if _HUIHUI_CVEC.exists() else _BUNDLED_CVEC)

SYNC_XS_DIR = LAB / "models" / "sync-xs-sb"
SYNC_SHARED_DIR = LAB / "models" / "sync-shared"
COMMON_GGUF = SYNC_SHARED_DIR / "native-gguf" / "Qwen3.8-Flash-Next-Sync-common.gguf"
MTP_DIR = SYNC_SHARED_DIR / "mtp-rt"
TOK_DIR = SYNC_SHARED_DIR / "tokenizer"


def build_config(
    port: int,
    use_mtp: bool,
    dflash2_pack: str,
    expert_cache: str,
    vram_reserve_mib: int,
    max_context: int,
    kv_format: str,
    prefill_chunk: str,
    suffix_draft: int,
    resident_budget_gib: int,
    pool_cores: str,
    tail_skip_default: int,
    buffered_file_tier: bool,
    no_hc_q8: bool,
    extra_env: dict[str, str],
    kv_resident: int = 0,
    uncensored: bool = False,
    conversation_cache_mib: int = 2048,
) -> tuple[Path, Path]:
    tpl = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    env = dict(tpl.get("env") or {})
    # Apply AUTO_ENV from sync_launch.py + Windows WDDM DMA flag fix!
    env.update({
        "STRATA_QL_RAM_ROTATE": "1",
        "STRATA_QL_PCIE_AUTO": "1",
        "STRATA_QL_PRIO_CPU": "above",
        "STRATA_QL_RAM_ELASTIC": "1",
        "STRATA_QL_ACTQ_CPU_ROWS": "1",
        "STRATA_QL_FLAGB_SKIP0": "1",
        "STRATA_QL_DMA_GPUFLAG": "0",  # Critical Windows WDDM fix from sync_launch.py L490
        "STRATA_ROUTE_TAIL_SKIP": str(tail_skip_default),
        "STRATA_PARTIAL_PIN_GIB": str(max(4, resident_budget_gib - 3) if resident_budget_gib >= 7 else resident_budget_gib),
        "STRATA_QL_RAM_ELASTIC_LOW_GIB": "2.5",
        "STRATA_QL_RAM_ELASTIC_TARGET_GIB": "4.0",
        "STRATA_QL_RAM_ELASTIC_STEP_GIB": "1.5",
        "STRATA_QL_RAM_ELASTIC_HIGH_GIB": "5.5",
        "STRATA_QL_PCIE_AUTO_STATE": str(LAB / "pcie-share.json"),
    })
    if buffered_file_tier:
        env["STRATA_UNBUFFERED_LOAD"] = "0"
        env["STRATA_QL_KEEP_UNBUFFERED"] = "0"
    if no_hc_q8:
        env["STRATA_HC_Q8"] = "0"
        env["STRATA_QL_HC_I8"] = "0"
    env.update(extra_env)

    args = [
        "--pack", str(SYNC_XS_DIR),
        "--native", str(COMMON_GGUF),
        "--ple-gguf", str(COMMON_GGUF),
        "--expert-profile", str(PROFILE_PATH),
        "--expert-cache", str(expert_cache),
        "--expert-cache-per-layer",
        "--prefill", str(prefill_chunk),
        "--max-context", str(max_context),
        "--kv", kv_format,
        "--vram-reserve-mib", str(vram_reserve_mib),
        "--resident-experts",
        "--resident-budget-gib", str(resident_budget_gib),
        "--conversation-cache-mib", str(conversation_cache_mib),
        "--conversation-cache-min-free-mib", "512",
        "--prompt-cache", "2",
        "--prompt-cache-spread",
        "--pcie-frac", "0.5",
        "--pcie-mode", "dma",
        "--adapt-async", "1",
        "--adapt-min-gain", "3",
        "--suffix-draft", str(suffix_draft),
    ]
    if kv_resident > 0:
        args.extend(["--kv-resident", str(kv_resident)])
    else:
        args.append("--kv-grow")
    if uncensored and CVEC_PATH.exists():
        args.extend([
            "--control-vector-scaled", f"{CVEC_PATH}:1.0",
            "--control-vector-layer-range", "4", "44",
            "--cvec-mode", "project",
            "--cvec-dir", "per-layer",
        ])
    if pool_cores:
        args.extend(["--pool-cores", pool_cores])

    if dflash2_pack:
        args.extend([
            "--draft", "dflash2",
            "--draft-model", dflash2_pack,
            "--mtp-draft-vocab", str(MTP_DIR / "draft_vocab.bin"),
            "--spec", "4",
            "--spec-min-p", "0.5",
            "--lookup-max-t", "0" if suffix_draft == 0 else "4",
        ])
        env.setdefault("STRATA_DF2_HEAD", "native")
    elif use_mtp:
        args.extend([
            "--mtp", str(MTP_DIR),
            "--spec", "4",
            "--mtp-max-t", "4",
            "--spec-min-p", "0.5",
            "--lookup-max-t", "8",
        ])
    else:
        args.extend([
            "--spec", "4",
            "--lookup-max-t", "4",
        ])

    log_path = LAB / f"sync_xs_{port}.engine.log"
    cfg = {
        "exe": str(ENGINE_BIN),
        "lib_dirs": [str(ENGINE_BIN_DIR)],
        "cwd": str(LAB),
        "tokenizer": str(TOK_DIR),
        "log": str(log_path),
        "model_name": "qwen3.8-flash-next-sync-xs",
        "reasoning_close_retry": False,
        "port": port,
        "gpu": 0,
        "gpus_asked": True,
        "args": args,
        "env": env,
    }
    cfg_path = LAB / "sync_xs_6gb_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg_path, log_path


def wait_health(port: int, timeout_s: int = 180) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok" or data.get("ok") is True or "ok" in str(data).lower():
                        return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-prefix", default="Exp-SyncXS")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--dflash2-pack", default="")
    ap.add_argument("--expert-cache", default="48")
    ap.add_argument("--vram-reserve-mib", type=int, default=512)
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--kv", default="q4_0")
    ap.add_argument("--kv-resident", type=int, default=0, help="KV streaming VRAM cells (e.g. 20480 for 256K ctx in 6GB VRAM)")
    ap.add_argument("--uncensored", action="store_true", help="Enable refusal-reduction control vector (layers 4..44)")
    ap.add_argument("--smoke-only", action="store_true", help="Run a single quick JP check + /props verification instead of full suite")
    ap.add_argument("--prefill", default="auto")
    ap.add_argument("--suffix-draft", type=int, default=2)
    ap.add_argument("--resident-budget-gib", type=int, default=16)
    ap.add_argument("--pool-cores", default="")
    ap.add_argument("--tail-skips", default="0,7,4", help="Comma-separated tail_skip values to test (0=R10, 7=R7, 4=R4)")
    ap.add_argument("--buffered-file-tier", action="store_true", help="Use OS page cache for experts outside resident arena")
    ap.add_argument("--no-hc-q8", action="store_true", help="Disable STRATA_HC_Q8 to save ~635 MiB VRAM")
    ap.add_argument("--ram-squeeze", action="store_true", help="Run Sync-Strata memory squeeze before starting")
    ap.add_argument("--env", nargs="*", default=[])
    args = ap.parse_args()

    extra_env = {}
    for item in args.env:
        k, v = item.split("=", 1)
        extra_env[k] = v

    if args.ram_squeeze:
        print("[RAM Squeeze] Running Sync-Strata ramsqueeze...", flush=True)
        sys.path.insert(0, str(LAB / "launcher"))
        try:
            import ramsqueeze
            sq = ramsqueeze.run(mode="trim", say=print)
            print("[RAM Squeeze] Result:", sq, flush=True)
        except Exception as e:
            print("[RAM Squeeze] Skipped/Error:", e, flush=True)

    tail_list = [int(x.strip()) for x in args.tail_skips.split(",") if x.strip()]
    # Must boot with a non-zero tail_skip (e.g. 7) so per-request strata_tune.tail_skip is armed!
    boot_tail_skip = next((t for t in tail_list if t > 0), 7)
    cfg_path, log_path = build_config(
        port=args.port,
        use_mtp=args.mtp,
        dflash2_pack=args.dflash2_pack,
        expert_cache=args.expert_cache,
        vram_reserve_mib=args.vram_reserve_mib,
        max_context=args.max_context,
        kv_format=args.kv,
        prefill_chunk=args.prefill,
        suffix_draft=args.suffix_draft,
        resident_budget_gib=args.resident_budget_gib,
        pool_cores=args.pool_cores,
        tail_skip_default=boot_tail_skip,
        buffered_file_tier=args.buffered_file_tier,
        no_hc_q8=args.no_hc_q8,
        extra_env=extra_env,
        kv_resident=args.kv_resident,
        uncensored=args.uncensored,
    )

    if log_path.exists():
        log_path.unlink()

    srv_cmd = [
        sys.executable, "-m", "serve.server",
        "--engine", "strata",
        "--config", str(cfg_path),
        "--port", str(args.port),
    ]
    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = str(SERVE_ROOT)
    srv_log_path = LAB / f"sync_xs_{args.port}.server.log"
    srv_log_fh = open(srv_log_path, "w", encoding="utf-8")
    print(f"=== Starting Sync-Strata 0.1.4 server ({args.exp_prefix}) ===", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        srv_cmd,
        cwd=str(SERVE_ROOT),
        env=srv_env,
        stdout=srv_log_fh,
        stderr=subprocess.STDOUT,
    )
    try:
        ready = wait_health(args.port, timeout_s=180)
        launch_s = round(time.time() - t0, 2)
        if not ready:
            print(f"[ERROR] Server failed to become ready within 180s (rc={proc.poll()})", flush=True)
            if log_path.exists():
                print("--- Engine log tail ---\n" + log_path.read_text(encoding="utf-8", errors="replace")[-3000:], flush=True)
            return
        print(f"[READY] Sync-Strata server up in {launch_s}s!", flush=True)

        research_scripts = str(Path(__file__).resolve().parent.parent / "research" / "scripts")
        if research_scripts not in sys.path:
            sys.path.insert(0, research_scripts)
        from bench_jp_logic_suite import RESULTS_LOG, chat_call, run_suite

        if args.smoke_only:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/props", timeout=10) as pr:
                props = json.loads(pr.read().decode("utf-8"))
            print("[/props]", json.dumps(props, ensure_ascii=False)[:600], flush=True)
            r = chat_call(
                args.port,
                [{"role": "user", "content": "「262,144トークン対応のローカルLLM」について、自然な日本語で2文だけ紹介してください。"}],
                max_tokens=128,
                extra_payload={"strata_tune": {"tail_skip": tail_list[0]}},
            )
            print(f"[SMOKE] decode={r['decode_tok_s']} tok/s | prefill={r['prefill_tok_s']} tok/s | reply={r['content']}", flush=True)
            return

        for ts in tail_list:
            label = "R10" if ts == 0 else f"R{ts}"
            exp_id = f"{args.exp_prefix}_{label}"
            print(f"\n>>> Running suite [{exp_id}] (strata_tune.tail_skip={ts}) <<<", flush=True)
            res = run_suite(args.port, extra_payload={"strata_tune": {"tail_skip": ts}})
            print(
                f"=== RESULTS [{exp_id}] ===\n"
                f"Quality: {res['passed_count']} (ALL={res['passed_all']}) | "
                f"Fresh Decode avg={res['avg_fresh_decode_tok_s']} tok/s | "
                f"Code Decode={res['code_decode_tok_s']} tok/s | "
                f"CtxCache T1={res['ctx_t1_prompt_ms']}ms -> T2={res['ctx_t2_prompt_ms']}ms (cache_n={res['ctx_t2_cache_n']}) | "
                f"Total={res['total_wall_s']}s",
                flush=True,
            )
            for name, t in res["tasks"].items():
                status = "PASS" if t["passed"] else "FAIL"
                print(
                    f"  [{status}] {name:20s} | prefill={t['prefill_tok_s']:6.1f} t/s ({t['prompt_ms']:6.1f}ms, cache={t['cache_n']:4d}) | "
                    f"decode={t['decode_tok_s']:5.1f} t/s (draft {t['draft_accepted']}/{t['draft_n']}) | wall={t['wall_s']:5.2f}s | {t['detail']}",
                    flush=True,
                )
            rec = {
                "exp_id": exp_id,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "engine": "Sync-Strata 0.1.4",
                "model": "Sync-XS (512E JP)",
                "mtp": args.mtp,
                "dflash2_pack": args.dflash2_pack,
                "tail_skip": ts,
                "launch_s": launch_s,
                **res,
            }
            with open(RESULTS_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log_fh.close()
        if log_path.exists():
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            print("\n--- Engine log summary (first 25 + last 15 lines) ---", flush=True)
            for ln in lines[:25]:
                print(ln, flush=True)
            print("...", flush=True)
            for ln in lines[-15:]:
                print(ln, flush=True)


if __name__ == "__main__":
    main()

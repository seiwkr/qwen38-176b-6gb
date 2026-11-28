#!/usr/bin/env python3
"""
download_sync_xs.py
===================
Downloads Sync-Strata 0.1.4 Windows CUDA 13 engine + hiru2005/Sync-XS (512E JP-calibrated)
+ hiru2005/Sync-shared (native-gguf with full PLE, mtp-rt, tokenizer) using Windows curl.exe
with resume (-C -) and parallel workers.
"""
import argparse
import concurrent.futures
import json
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "sync_strata_lab"

ENGINE_ZIPS = [
    ("engine-0.2.7-win1120.zip", "https://github.com/hiruhiru2005/sync-strata/releases/download/v0.1.4/engine-0.2.7-win1120.zip"),
    ("launcher-0.1.3.zip", "https://github.com/hiruhiru2005/sync-strata/releases/download/v0.1.4/launcher-0.1.3.zip"),
    ("engine-cuda13-0.2.7-win1120.zip", "https://github.com/hiruhiru2005/sync-strata/releases/download/v0.1.4/engine-cuda13-0.2.7-win1120.zip"),
]

SYNC_XS_FILES = [
    "MANIFEST.json",
    "compat-bf16.json",
    "conversions.json",
    "dense_nq.txt",
    "experts_k.txt",
    "hadamard.txt",
    "index.txt",
    "native_experts.txt",
    "r1q2.txt",
    "dense_nq.bin",
    "dense.bin",
    "experts.v2.bin",
]

SYNC_SHARED_FILES = [
    "tokenizer/chat_template.jinja",
    "tokenizer/merges.txt",
    "tokenizer/token_type.json",
    "tokenizer/tokenizer.json",
    "tokenizer/vocab.json",
    "mtp-rt/dense.txt",
    "mtp-rt/draft_vocab.bin",
    "mtp-rt/dense.bin",
    "mtp-rt/experts.bin",
    "native-gguf/Qwen3.8-Flash-Next-Sync-common.gguf",
]


def curl_download(url: str, dest: Path, max_attempts: int = 20) -> tuple[str, int, float]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    last_rc = 0
    last_out = ""
    for attempt in range(1, max_attempts + 1):
        cmd = [
            "curl.exe", "-fSL", "-C", "-",
            "--connect-timeout", "20",
            "--speed-limit", "50000", "--speed-time", "30",
            "-o", str(dest), url,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        last_rc = proc.returncode
        last_out = proc.stdout or ""
        # rc=33 means HTTP 416 Range Not Satisfiable (file already fully downloaded!)
        if last_rc in (0, 33):
            last_rc = 0
            break
        size_mb = dest.stat().st_size / (1024 * 1024) if dest.exists() else 0.0
        print(f"[RETRY {attempt}/{max_attempts}] {dest.name} rc={last_rc} at {size_mb:.1f} MiB...", flush=True)
        time.sleep(3)
    elapsed = round(time.time() - t0, 1)
    size_mb = dest.stat().st_size / (1024 * 1024) if dest.exists() else 0.0
    if last_rc != 0:
        print(f"[ERR] {dest.name} rc={last_rc} ({elapsed}s): {last_out[-300:]}", flush=True)
    else:
        speed = size_mb / elapsed if elapsed > 0 else 0.0
        print(f"[OK]  {dest.name} ({size_mb:.1f} MiB in {elapsed}s)", flush=True)
    return dest.name, last_rc, elapsed


def download_engine():
    zdir = BASE / "zips"
    edir = BASE / "engine"
    ldir = BASE / "launcher"
    zdir.mkdir(parents=True, exist_ok=True)
    for name, url in ENGINE_ZIPS:
        dest = zdir / name
        _, rc, _ = curl_download(url, dest)
        if rc != 0:
            raise RuntimeError(f"Failed downloading {name}")
        target = ldir if name.startswith("launcher") else edir
        target.mkdir(parents=True, exist_ok=True)
        print(f"[UNZIP] {name} -> {target}", flush=True)
        with zipfile.ZipFile(dest, "r") as zf:
            zf.extractall(target)
    print("[DONE] Sync-Strata 0.1.4 CUDA 13 engine extracted!", flush=True)


def download_models(skip_ple_gguf: bool = False, skip_vision: bool = False):
    xs_dir = BASE / "models" / "sync-xs-sb"
    sh_dir = BASE / "models" / "sync-shared"
    jobs = []
    for f in SYNC_XS_FILES:
        jobs.append((f"https://huggingface.co/hiru2005/Sync-XS/resolve/main/{f}", xs_dir / f))
    for f in SYNC_SHARED_FILES:
        if skip_ple_gguf and f.endswith(".gguf"):
            continue
        jobs.append((f"https://huggingface.co/hiru2005/Sync-shared/resolve/main/{f}", sh_dir / f))
    if not skip_vision:
        jobs.append((
            "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/main/mmproj-F16.gguf",
            sh_dir / "vision" / "mmproj-F16.gguf",
        ))

    print(f"Starting parallel download of {len(jobs)} files...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(curl_download, u, p) for u, p in jobs]
        for fut in concurrent.futures.as_completed(futs):
            name, rc, _ = fut.result()
            if rc != 0:
                raise RuntimeError(f"Download failed: {name}")
    print("[DONE] All Sync-XS + Sync-shared files downloaded!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["engine", "models", "all"], default="all")
    ap.add_argument("--skip-ple-gguf", action="store_true")
    args = ap.parse_args()
    if args.stage in ("engine", "all"):
        download_engine()
    if args.stage in ("models", "all"):
        download_models(skip_ple_gguf=args.skip_ple_gguf)


if __name__ == "__main__":
    main()

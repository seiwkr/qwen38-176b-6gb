"""watch_server.py - is the local Sync-XS server frozen?  (research note 9-26)

Every INTERVAL seconds it prints one line and appends a CSV row to logs/watch_server.csv:
  health   /health answer time (ms), or FAIL / SLOW
  cpu%     strata.exe CPU use over the interval          (a frozen engine sits at ~0%)
  gpu%     GPU utilisation, vram MiB                       (nvidia-smi)
  log      bytes the engine log grew in the interval       (a decoding engine writes; a hung one does not)
  probe    every PROBE seconds: a 4-token completion, timed (the only test that proves the whole path works)
and a verdict:
  OK        answering, working or idle
  BUSY      CPU/GPU active, log growing (a request is running)
  STALL?    CPU ~0, GPU ~0, log not growing, health slow or probe failed        -> likely frozen
  DEAD      no strata.exe process
  SERVER-ONLY  the engine is alive but /health fails (Python server hung)
When it decides STALL?/DEAD/SERVER-ONLY it also writes a line in logs/watch_server.alerts.txt and (with --dump) takes a
minidump of strata.exe with procdump if available.  Usage:
    python scripts/watch_server.py [--port 8080] [--interval 5] [--probe 60] [--stall-after 3] [--once]
Stop with Ctrl-C.
"""
import argparse, csv, json, os, subprocess, sys, time, urllib.request
import psutil

ROOT = r"."
ENGINE_LOG_GLOB = os.path.join(ROOT, "sync_strata_lab", "sync_xs_{port}.engine.log")


def http(url, data=None, timeout=5):
    t = time.time()
    try:
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
        return (time.time() - t) * 1000, r.status, body
    except Exception as e:  # noqa: BLE001
        return (time.time() - t) * 1000, None, str(e).encode()


def find_engine():
    for p in psutil.process_iter(["name", "exe"]):
        if p.info["name"] == "strata.exe":
            return p
    return None


def gpu():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout.strip().split(",")
        return int(o[0]), int(o[1])
    except Exception:  # noqa: BLE001
        return -1, -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--interval", type=float, default=5)
    ap.add_argument("--probe", type=float, default=60, help="seconds between probe completions (0 = never)")
    ap.add_argument("--stall-after", type=int, default=3, help="consecutive suspicious intervals before the alert")
    ap.add_argument("--dump", action="store_true", help="procdump the engine on a stall (needs procdump on PATH)")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    log_path = ENGINE_LOG_GLOB.format(port=a.port)
    csv_path = os.path.join(ROOT, "logs", "watch_server.csv")
    alert_path = os.path.join(ROOT, "logs", "watch_server.alerts.txt")
    new = not os.path.exists(csv_path)
    f = open(csv_path, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow(["time", "verdict", "health_ms", "cpu_pct", "gpu_pct", "vram_mib", "log_growth", "probe_ms", "rss_mib"])
    eng = find_engine()
    if eng is not None:
        eng.cpu_percent(None)
    last_size = os.path.getsize(log_path) if os.path.exists(log_path) else 0
    last_probe = 0.0
    bad = 0
    while True:
        t0 = time.time()
        time.sleep(0 if a.once else a.interval)
        if eng is None or not eng.is_running():
            eng = find_engine()
            if eng is not None:
                eng.cpu_percent(None)
        h_ms, h_st, _ = http(f"http://127.0.0.1:{a.port}/health", timeout=5)
        cpu = eng.cpu_percent(None) if eng is not None else -1.0
        rss = (eng.memory_info().rss / 2**20) if eng is not None else -1
        g, vram = gpu()
        size = os.path.getsize(log_path) if os.path.exists(log_path) else 0
        growth, last_size = size - last_size, size
        probe_ms = ""
        if a.probe and time.time() - last_probe >= a.probe and h_st == 200:
            last_probe = time.time()
            body = json.dumps({"model": "x", "messages": [{"role": "user", "content": "1+1="}], "max_tokens": 4,
                               "temperature": 0}).encode()
            p_ms, p_st, _ = http(f"http://127.0.0.1:{a.port}/v1/chat/completions", body, timeout=60)
            probe_ms = f"{p_ms:.0f}" if p_st == 200 else "FAIL"
        health = f"{h_ms:.0f}ms" if h_st == 200 else "FAIL"
        active = cpu > 15 or g > 10 or growth > 0
        if eng is None:
            verdict = "DEAD"
        elif h_st != 200 and not active:
            verdict = "STALL?"
        elif h_st != 200:
            verdict = "SERVER-ONLY" if cpu < 5 else "BUSY"
        elif probe_ms == "FAIL":
            verdict = "STALL?"
        elif h_ms > 3000 and not active:
            verdict = "STALL?"
        else:
            verdict = "BUSY" if active else "OK"
        bad = bad + 1 if verdict in ("STALL?", "DEAD", "SERVER-ONLY") else 0
        line = (f"{time.strftime('%H:%M:%S')} {verdict:11s} health={health:7s} cpu={cpu:5.1f}% gpu={g:3d}% vram={vram}MiB "
                f"log+{growth}B rss={rss:.0f}MiB" + (f" probe={probe_ms}ms" if probe_ms else ""))
        print(line, flush=True)
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), verdict, f"{h_ms:.0f}", f"{cpu:.1f}", g, vram, growth, probe_ms,
                    f"{rss:.0f}"])
        f.flush()
        if bad == a.stall_after:
            with open(alert_path, "a", encoding="utf-8") as al:
                al.write(line + "\n")
            print(f"*** ALERT: {verdict} for {bad} intervals", flush=True)
            if a.dump and eng is not None:
                try:
                    subprocess.run(["procdump", "-accepteula", "-ma", str(eng.pid),
                                    os.path.join(ROOT, "logs", f"strata-stall-{eng.pid}.dmp")], timeout=120)
                except Exception as e:  # noqa: BLE001
                    print("procdump failed:", e)
        if a.once:
            break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)

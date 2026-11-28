#!/usr/bin/env python3
"""
measure_speed.py - measure prefill (prompt reading) and decode (generation) speed of the running
local LLM server (run_user.bat), with and without the conversation cache.

  python scripts\\measure_speed.py                 # default sizes 200, 1000, 4000 tokens
  python scripts\\measure_speed.py --sizes 500 8000 --max-tokens 256

Each size sends a fresh prompt (a random tag at the start, so nothing is reused), then the same
prompt again to show the cached case. Thinking is turned off. Results go to the screen and to
results/speed_results.jsonl.
"""
import argparse
import json
import random
import string
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "speed_results.jsonl"

# about 60 tokens of Japanese technical prose per paragraph
PARAGRAPH = ("分散ストレージのノードは、障害を検知すると自動でリビルドを開始する。夜間はリビルドの帯域を "
             "1,200 MB/s に制限し、昼間の応答時間を守る。二つ以上のノードが同時に停止した場合は、"
             "データ保護のために自動リビルドを止め、管理者の承認を待つ。")


def gpu_state() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        used, total, power = [x.strip() for x in out.strip().split(",")]
        return {"vram_used_mib": int(float(used)), "vram_free_mib": int(float(total)) - int(float(used)),
                "gpu_power_w": float(power)}
    except Exception:
        return {}


def ask(port: int, prompt: str, max_tokens: int) -> dict:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall = time.time() - t0
    t = data.get("timings", {})
    u = data.get("usage", {})
    return {
        "prompt_tokens": u.get("prompt_tokens"),
        "reused_tokens": t.get("cache_n"),
        "prefill_ms": round(float(t.get("prompt_ms") or 0), 1),
        "prefill_tok_s": round(float(t.get("prompt_per_second") or 0), 1),
        "generated_tokens": u.get("completion_tokens"),
        "decode_tok_s": round(float(t.get("predicted_per_second") or 0), 1),
        "wall_s": round(wall, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--sizes", type=int, nargs="+", default=[200, 1000, 4000], help="approximate prompt sizes in tokens")
    ap.add_argument("--max-tokens", type=int, default=200)
    args = ap.parse_args()

    print(f"GPU before: {gpu_state()}")
    print(f"{'size':>6} {'case':<6} {'prompt':>7} {'reused':>7} {'prefill s':>9} {'prefill t/s':>11} "
          f"{'gen':>5} {'decode t/s':>10} {'VRAM free':>9}")
    for size in args.sizes:
        tag = "".join(random.choices(string.ascii_uppercase, k=12))
        body = "\n".join([PARAGRAPH] * max(1, size // 60))
        prompt = f"[{tag}]\n{body}\n\n上の文章の要点を、日本語で 5 行に要約してください。"
        for case in ("fresh", "cached"):
            g = gpu_state()
            r = ask(args.port, prompt, args.max_tokens)
            rec = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "size": size, "case": case, **r, **g}
            with open(RESULTS, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{size:>6} {case:<6} {r['prompt_tokens']:>7} {str(r['reused_tokens']):>7} "
                  f"{r['prefill_ms'] / 1000:>9.1f} {r['prefill_tok_s']:>11.1f} {r['generated_tokens']:>5} "
                  f"{r['decode_tok_s']:>10.1f} {g.get('vram_free_mib', '?'):>9}", flush=True)


if __name__ == "__main__":
    main()

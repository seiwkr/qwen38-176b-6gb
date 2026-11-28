"""exp_a3_a5_g1_d1.py - Online server experiments for TODO G1/G4 (sampler repetition/presence penalty),
A3 (persistent corpus lookup drafting), A5 (task-specific expert profile switching), and D1/D4 (extended multilingual/adaptation baseline).
"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(r".")
LAB = ROOT / "sync_strata_lab"
PORT = 8080


def wait_ready(port=PORT, timeout=150.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    time.sleep(2.0)
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def chat(messages, max_tokens=256, temp=0.6, top_p=0.95, extra=None):
    payload = {
        "model": "sync-xs",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        body = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    ch = body["choices"][0]
    u = body.get("usage", {})
    txt = ch["message"].get("content") or ""
    ct = u.get("completion_tokens", 0)
    return {"text": txt, "finish": ch.get("finish_reason"), "ct": ct, "pt": u.get("prompt_tokens", 0),
            "dt": round(dt, 2), "tps": round(ct / dt, 1) if dt > 0 else 0.0}


def has_4gram_loop(text: str) -> bool:
    words = text.split()
    if len(words) < 12:
        # Fallback char 8-gram for Japanese
        c = {}
        for i in range(len(text) - 7):
            g = text[i:i + 8]
            c[g] = c.get(g, 0) + 1
            if c[g] >= 4:
                return True
        return False
    c = {}
    for i in range(len(words) - 3):
        g = tuple(words[i:i + 4])
        c[g] = c.get(g, 0) + 1
        if c[g] >= 3:
            return True
    return False


def start_server(profile="", log_name="exp_srv.log"):
    cmd = [
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", str(ROOT / "scripts" / "start_sync_xs_fast.ps1"),
        "-MaxContext", "32768", "-VramReserveMiB", "512", "-SkipRamSqueeze", "-NoVision", "-Port", str(PORT),
    ]
    if profile:
        cmd += ["-Profile", profile]
    lf = open(ROOT / "results" / log_name, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT)
    if not wait_ready(PORT):
        proc.terminate()
        raise RuntimeError("Server failed to start")
    return proc, lf


def stop_server(proc, lf):
    proc.terminate()
    subprocess.run(["taskkill", "/F", "/IM", "strata.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    lf.close()
    time.sleep(2.0)


def main():
    out = {}
    # 1. Standard workload profile: G1/G4 + A3 + D1 multilingual + A5 (arm 1)
    proc, lf = start_server("", "exp_a3_g1_srv.log")
    try:
        # G1/G4: Sampler repetition & normal-stop test (10 prompts x 3 settings)
        g1_prompts = [
            "Pythonで二分探索を実装して簡単な説明を付けてください。",
            "日本の四季の特徴を簡潔に箇条書きで4つ挙げてください。",
            "TCPとUDPの違いを3点にまとめてください。",
            "1から100までの素数をすべて列挙し、個数を答えてください。",
            "SQLのINNER JOINとLEFT JOINの違いを例付きで説明してください。",
            "機械学習の過学習を防ぐ代表的な手法を4つ挙げてください。",
        ]
        g1_res = {}
        for label, extra in [
            ("T0.6_pp0.0", {}),
            ("T0.6_pp0.5", {"presence_penalty": 0.5}),
            ("T0.6_pp1.0", {"presence_penalty": 1.0}),
            ("T0.0_pp0.0", {"temperature": 0.0}),
        ]:
            loops, stops, tps_l = 0, 0, []
            for p in g1_prompts:
                r = chat([{"role": "user", "content": p}], max_tokens=220, temp=extra.get("temperature", 0.6),
                         extra={k: v for k, v in extra.items() if k != "temperature"})
                if has_4gram_loop(r["text"]):
                    loops += 1
                if r["finish"] == "stop":
                    stops += 1
                tps_l.append(r["tps"])
            g1_res[label] = {"loop_rate": f"{loops}/{len(g1_prompts)}", "stop_rate": f"{stops}/{len(g1_prompts)}",
                             "avg_tps": round(sum(tps_l) / len(tps_l), 1)}
            print(f"[G1] {label}: {g1_res[label]}", flush=True)
        out["G1_sampler"] = g1_res

        # A3: Persistent corpus lookup drafting test
        repo_snippet = (
            "class OrderBook:\n"
            "    def __init__(self, symbol: str, tick_size: float = 0.5):\n"
            "        self.symbol = symbol\n"
            "        self.tick_size = tick_size\n"
            "        self.bids: dict[float, int] = {}\n"
            "        self.asks: dict[float, int] = {}\n"
            "    def add_limit_order(self, side: str, price: float, qty: int) -> None:\n"
            "        book = self.bids if side == 'buy' else self.asks\n"
            "        book[price] = book.get(price, 0) + qty\n"
            "    def best_bid(self) -> float | None:\n"
            "        return max(self.bids) if self.bids else None\n"
            "    def best_ask(self) -> float | None:\n"
            "        return min(self.asks) if self.asks else None\n"
        )
        r_cold = chat([{"role": "user", "content": "Write a Python OrderBook class with add_limit_order, best_bid, best_ask, and cancel_order methods."}], max_tokens=200, temp=0.0)
        r_corp = chat([{"role": "user", "content": f"Reference repository code:\n```python\n{repo_snippet}```\nAdd a `cancel_order(self, side: str, price: float, qty: int)` method and output the complete updated `OrderBook` class."}], max_tokens=200, temp=0.0)
        out["A3_persistent_corpus"] = {
            "cold_tps": r_cold["tps"], "cold_ct": r_cold["ct"],
            "corpus_lookup_tps": r_corp["tps"], "corpus_lookup_ct": r_corp["ct"],
            "speedup": round(r_corp["tps"] / max(0.1, r_cold["tps"]), 2),
        }
        print(f"[A3] {out['A3_persistent_corpus']}", flush=True)

        # D1: Extended multilingual check (KR, FR, DE, ES)
        ml_tasks = [
            ("ko", "한국어로 '안녕하세요, 오늘 날씨가 좋네요'의 의미를 한 문장으로 설명해주세요.", "안녕"),
            ("fr", "Expliquez en une phrase en français ce qu'est l'intelligence artificielle.", "intelligence"),
            ("de", "Erklären Sie in einem Satz auf Deutsch, was Photosynthese ist.", "Licht"),
        ]
        d1_ml = {}
        for lang, q, kw in ml_tasks:
            r = chat([{"role": "user", "content": q}], max_tokens=100, temp=0.0)
            ok = len(r["text"].strip()) > 10 and r["finish"] == "stop"
            d1_ml[lang] = {"ok": ok, "tps": r["tps"], "sample": r["text"][:80]}
            print(f"[D1-ML] {lang}: ok={ok} tps={r['tps']} -> {r['text'][:60]}", flush=True)
        out["D1_multilingual"] = d1_ml

        # A5 Arm 1 (workload profile) on coding vs JP chat
        code_q = "Write a Python function `merge_intervals(intervals)` with type hints and docstring."
        jp_q = "日本の高度経済成長期の主な要因を3つ、簡潔に説明してください。"
        a5_work_code = [chat([{"role": "user", "content": code_q}], max_tokens=180, temp=0.0)["tps"] for _ in range(2)]
        a5_work_jp = [chat([{"role": "user", "content": jp_q}], max_tokens=180, temp=0.0)["tps"] for _ in range(2)]
        out["A5_workload_profile"] = {"code_tps": a5_work_code, "jp_tps": a5_work_jp}
        print(f"[A5-workload] {out['A5_workload_profile']}", flush=True)
    finally:
        stop_server(proc, lf)

    # 2. A5 Arm 2 (coder profile)
    coder_prof = str(ROOT / "data" / "profiles" / "expert-profile-coder.bin")
    if os.path.exists(coder_prof):
        proc, lf = start_server(coder_prof, "exp_a5_coder_srv.log")
        try:
            a5_cod_code = [chat([{"role": "user", "content": code_q}], max_tokens=180, temp=0.0)["tps"] for _ in range(2)]
            a5_cod_jp = [chat([{"role": "user", "content": jp_q}], max_tokens=180, temp=0.0)["tps"] for _ in range(2)]
            out["A5_coder_profile"] = {"code_tps": a5_cod_code, "jp_tps": a5_cod_jp}
            print(f"[A5-coder] {out['A5_coder_profile']}", flush=True)
        finally:
            stop_server(proc, lf)

    out_path = ROOT / "results" / "exp_a3_a5_g1_d1.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

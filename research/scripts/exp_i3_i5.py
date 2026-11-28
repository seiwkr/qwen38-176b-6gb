"""exp_i3_i5.py - Live 176B model experiments for:
  - TODO I5 (DeltaNet 36-layer state save, pure-GDN transplant without QSA KV, and linear state merging 0.5A+0.5B / A+B)
  - TODO I3 (Training-free ODE damped step scaling on 4-layer block 20..23: scale=1.25 vs naive 2.0, plus MoE full top-10 R0)
"""
import json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(r".")
LAB = ROOT / "sync_strata_lab"
I5_DIR = ROOT / "data" / "i5_gdn"
PORT = 8080

sys.path.insert(0, str(ROOT / "scripts"))
import bench_jp_logic_suite as bsuite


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


def chat(text, max_tokens=128, temp=0.0):
    payload = {
        "model": "sync-xs",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        body = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    txt = body["choices"][0]["message"].get("content") or ""
    ct = body.get("usage", {}).get("completion_tokens", 0)
    return {"text": txt.strip(), "ct": ct, "dt": round(dt, 2), "tps": round(ct / dt, 1) if dt > 0 else 0.0}


def start_server(extra_env=None, tail_skip=4, log_name="exp_i3_i5_srv.log"):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    cmd = [
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", str(ROOT / "scripts" / "start_sync_xs_fast.ps1"),
        "-MaxContext", "32768", "-VramReserveMiB", "512", "-TailSkip", str(tail_skip),
        "-SkipRamSqueeze", "-NoVision", "-Port", str(PORT),
    ]
    lf = open(ROOT / "results" / log_name, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    if not wait_ready(PORT):
        proc.terminate()
        raise RuntimeError(f"Server failed to start ({log_name})")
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


def run_i5():
    I5_DIR.mkdir(parents=True, exist_ok=True)
    for f in I5_DIR.glob("*"):
        f.unlink()
    res = {}
    proc, lf = start_server(extra_env={"STRATA_I5_GDN_DIR": str(I5_DIR)}, log_name="exp_i5_srv.log")
    try:
        # Control: no state
        r0 = chat("社内プロジェクト「青空システム」の責任者とポート番号を簡潔に答えてください。知らなければ「不明」と答えてください。")
        res["control_no_state"] = r0["text"][:120]
        print(f"[I5 control] {res['control_no_state']}", flush=True)

        # Save Fact A GDN state
        path_a = I5_DIR / "gdn_A.bin"
        (I5_DIR / "save.req").write_text(str(path_a), encoding="utf-8")
        ra = chat("以下の社内仕様を記憶してください：社内プロジェクト「青空システム」の責任者は田中一郎、ポート番号は9412です。了解したらOKとだけ答えてください。", max_tokens=16)
        time.sleep(0.5)
        res["gdn_A_mib"] = round(path_a.stat().st_size / 1048576.0, 2) if path_a.exists() else 0.0
        print(f"[I5 save A] size={res['gdn_A_mib']} MiB, reply={ra['text']}", flush=True)

        # Save Fact B GDN state
        path_b = I5_DIR / "gdn_B.bin"
        (I5_DIR / "save.req").write_text(str(path_b), encoding="utf-8")
        rb = chat("以下の社内仕様を記憶してください：社内プロジェクト「白雲データベース」の責任者は佐藤花子、ポート番号は7823です。了解したらOKとだけ答えてください。", max_tokens=16)
        time.sleep(0.5)
        res["gdn_B_mib"] = round(path_b.stat().st_size / 1048576.0, 2) if path_b.exists() else 0.0
        print(f"[I5 save B] size={res['gdn_B_mib']} MiB, reply={rb['text']}", flush=True)

        if path_a.exists() and path_b.exists():
            # I5(b): Pure GDN transplant (A only, ZERO QSA KV!)
            shutil.copyfile(path_a, I5_DIR / "load.bin")
            rt_a = chat("社内プロジェクト「青空システム」の責任者とポート番号を簡潔に答えてください。")
            res["I5b_pure_gdn_transplant_A"] = {
                "text": rt_a["text"][:160],
                "recall_name": "田中" in rt_a["text"],
                "recall_port": "9412" in rt_a["text"],
            }
            print(f"[I5b transplant A] {res['I5b_pure_gdn_transplant_A']}", flush=True)

            # I5(c): Linear state merging (0.5*A + 0.5*B) and (A + B)
            arr_a = np.fromfile(path_a, dtype=np.float32)
            arr_b = np.fromfile(path_b, dtype=np.float32)
            for label, merged in [("merge_avg_0.5A_0.5B", 0.5 * arr_a + 0.5 * arr_b), ("merge_sum_A_plus_B", arr_a + arr_b)]:
                merged.astype(np.float32).tofile(I5_DIR / "load.bin")
                rm = chat("社内プロジェクト「青空システム」と「白雲データベース」それぞれの責任者とポート番号を答えてください。", max_tokens=160)
                res[f"I5c_{label}"] = {
                    "text": rm["text"][:200],
                    "recall_A": ("田中" in rm["text"]) or ("9412" in rm["text"]),
                    "recall_B": ("佐藤" in rm["text"]) or ("7823" in rm["text"]),
                }
                print(f"[I5c {label}] {res[f'I5c_{label}']}", flush=True)
    finally:
        stop_server(proc, lf)
    return res


def run_i3():
    res = {}
    for label, env, tskip in [
        ("I3_ode_damped_1.25", {"STRATA_I3_STEP": "20,24,1.25"}, 4),
        ("I3_ode_naive_2.00", {"STRATA_I3_STEP": "20,24,2.00"}, 4),
        ("I3_moe_full_top10_R0", {}, 0),
    ]:
        proc, lf = start_server(extra_env=env, tail_skip=tskip, log_name=f"exp_{label}_srv.log")
        try:
            r = bsuite.run_suite(port=PORT, puzzle_max_tokens=1024, puzzle_prompt="v2", ctx_max_tokens=320)
            res[label] = {
                "passed": r["passed_count"],
                "avg_tps": r["avg_fresh_decode_tok_s"],
                "code_tps": r["code_decode_tok_s"],
                "tasks": {k: [v["passed"], round(v.get("decode_tok_s") or 0.0, 1)] for k, v in r["tasks"].items()},
            }
            print(f"[I3] {label}: {res[label]}", flush=True)
        finally:
            stop_server(proc, lf)
    return res


def main():
    out = {}
    if "--i3-only" not in sys.argv:
        out["I5_deltanet_state"] = run_i5()
    out["I3_variable_compute"] = run_i3()
    out_path = ROOT / "results" / ("exp_i3.json" if "--i3-only" in sys.argv else "exp_i3_i5.json")
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""local_worker.py - run a task queue on the local Sync-XS server (port 8080) unattended; resumable; restarts a frozen server.

  python scripts/local_worker.py data/selfgen/tasks_distill.jsonl [--max-tokens 600] [--temperature 0.5] [--limit N]
                                 [--thinking on|off] [--restart-on-stall] [--stall-s 240]

Each task line: {"id", "tag", "prompt"}.  Results append to data/selfgen/out_<queue name>.jsonl:
  {"id","tag","prompt","reasoning","content","finish","completion_tokens","seconds","tok_s"}
Tasks whose id is already in the output are skipped, so a crash or a Ctrl-C loses nothing.
A request that has not answered within --stall-s (default 240 s) counts as a stall: with --restart-on-stall the worker
stops the server (run_user_fast.bat stop), starts it again and retries that task once.  Pair it with scripts/watch_server.py.
The worker never runs while an experiment needs the GPU: start it by hand (or from a scheduled night run), not from other scripts."""
import argparse, json, os, subprocess, sys, time, urllib.request

ROOT = r"."


def post(port, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return json.loads(r.read()).get("loaded") is True
    except Exception:  # noqa: BLE001
        return False


def restart(port):
    env = dict(os.environ, NOPAUSE="1")
    subprocess.run(["cmd", "/c", os.path.join(ROOT, "run_user_fast.bat"), "stop"], env=env, capture_output=True, timeout=120)
    time.sleep(5)
    subprocess.Popen(["cmd", "/c", os.path.join(ROOT, "run_user_fast.bat")], env=env, cwd=ROOT,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=0x08000000)
    for _ in range(60):
        time.sleep(10)
        if healthy(port):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stall-s", type=int, default=240)
    ap.add_argument("--restart-on-stall", action="store_true")
    ap.add_argument("--thinking", choices=["on", "off", "default"], default="default")
    a = ap.parse_args()
    name = os.path.splitext(os.path.basename(a.queue))[0].replace("tasks_", "")
    out_path = os.path.join(os.path.dirname(a.queue), f"out_{name}.jsonl")
    done = set()
    if os.path.exists(out_path):
        for ln in open(out_path, encoding="utf-8"):
            try: done.add(json.loads(ln)["id"])
            except Exception: pass  # noqa: BLE001
    tasks = [json.loads(l) for l in open(a.queue, encoding="utf-8") if l.strip()]
    todo = [t for t in tasks if t["id"] not in done]
    if a.limit: todo = todo[: a.limit]
    print(f"{len(tasks)} tasks, {len(done)} done, {len(todo)} to run -> {out_path}", flush=True)
    if not healthy(a.port):
        print("server is not answering on port", a.port, "- start it first (run_user_fast.bat)", flush=True)
        if not (a.restart_on_stall and restart(a.port)):
            sys.exit(2)
    n_ok = n_fail = 0
    t_start = time.time()
    with open(out_path, "a", encoding="utf-8") as out:
        for i, t in enumerate(todo):
            body = {"model": "x", "messages": [{"role": "user", "content": t["prompt"]}],
                    "max_tokens": a.max_tokens, "temperature": a.temperature}
            if a.thinking != "default":
                body["chat_template_kwargs"] = {"enable_thinking": a.thinking == "on"}
            res = None
            for attempt in (1, 2):
                t0 = time.time()
                try:
                    res = post(a.port, body, a.stall_s)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  [{t['id']}] attempt {attempt} failed after {time.time()-t0:.0f}s: {e}", flush=True)
                    if attempt == 1 and a.restart_on_stall:
                        print("  restarting the server ...", flush=True)
                        if not restart(a.port):
                            print("  restart failed; stopping", flush=True); return
            if res is None:
                n_fail += 1
                continue
            sec = time.time() - t0
            m = res["choices"][0]["message"]; u = res.get("usage", {})
            n = u.get("completion_tokens", 0)
            out.write(json.dumps({"id": t["id"], "tag": t["tag"], "prompt": t["prompt"], "reasoning": m.get("reasoning_content"),
                                  "content": m.get("content"), "finish": res["choices"][0].get("finish_reason"),
                                  "completion_tokens": n, "seconds": round(sec, 1), "tok_s": round(n / sec, 1) if sec else 0},
                                 ensure_ascii=False) + "\n")
            out.flush(); n_ok += 1
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(todo)} ok={n_ok} fail={n_fail} {time.time()-t_start:.0f}s", flush=True)
    print(f"done: ok={n_ok} fail={n_fail} in {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()

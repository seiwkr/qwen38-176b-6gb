"""Prefill speed vs prompt length (research note 9-33; SWE-bench-style long prompts).
Sends prompts made of real source text of several sizes (distinct text each time, so the prompt cache cannot help),
max_tokens=1, and reports the server's timings (prompt_n, prompt_ms, prompt_per_second)."""
import glob, json, sys, time, urllib.request, random
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
files = sorted(glob.glob(r".\engine_src\src\**\*.cpp", recursive=True))
random.shuffle(files)
def make(chars):
    out = []; n = 0
    for f in files:
        try: t = open(f, encoding="utf-8", errors="ignore").read()
        except Exception: continue
        s = random.randint(0, max(0, len(t) - 4000)); piece = t[s:s + 6000]
        out.append(f"// file: {f[-40:]}\n{piece}"); n += len(piece)
        if n >= chars: break
    return "\n\n".join(out)[:chars]
sizes = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1500,4000,12000,24000").split(",")]   # characters; ~3 chars/token for code
for ch in sizes:
    p = make(ch) + "\n\n上のコードの要点を1行で。"
    b = {"model": "x", "messages": [{"role": "user", "content": p}], "max_tokens": 1, "temperature": 0,
         "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(b).encode(),
                   {"Content-Type": "application/json"}), timeout=1800).read())
    tm = d["timings"]
    print(f"chars={ch:6d} prompt_n={tm['prompt_n']:5d} cache_n={tm.get('cache_n',0):4d} {tm['prompt_ms']/1000:6.1f}s  -> {tm['prompt_per_second']:6.1f} tok/s  (wall {time.time()-t0:.1f}s)", flush=True)

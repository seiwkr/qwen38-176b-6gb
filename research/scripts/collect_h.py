"""collect_h.py - drive the no-speculation server (STRATA_DUMP_H set) one request at a time and record which dump rows each request produced.
Output: data/hdump/meta.jsonl  {id, kind, start_row, end_row, text, finish, tokens}.  The dump file is data/hdump/h1.bin (record = 4+12+5120 = 5136 bytes)."""
import json, os, sys, time, urllib.request, subprocess
ROOT = r"."; D = os.path.join(ROOT, "data", "hdump"); os.makedirs(D, exist_ok=True)
H = os.path.join(D, os.environ.get("CH_DUMP", "h1.bin")); REC = 4 + 12 + 2560 * 2
def rows(): return (os.path.getsize(H) if os.path.exists(H) else 0) // REC
TEMP = float(os.environ.get("CH_TEMP", "0")); TOPP = float(os.environ.get("CH_TOPP", "1"))
def ask(prompt, think, mt):
    b = {"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "temperature": TEMP, "top_p": TOPP,
         "chat_template_kwargs": {"enable_thinking": think}}
    return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(b).encode(),
                      {"Content-Type": "application/json"}), timeout=900).read())
tasks = []
if len(sys.argv) > 2 and sys.argv[2] == "edit":
    for ln in list(open(os.path.join(ROOT, "data", "selfgen", "tasks_edit.jsonl"), encoding="utf-8"))[:int(sys.argv[1])]:
        t = json.loads(ln); tasks.append((t["id"], t["tag"], t["prompt"], True, int(os.environ.get("CH_MAXTOK", "2500"))))
else:
  for ln in list(open(os.path.join(ROOT, "data", "selfgen", "tasks_distill.jsonl"), encoding="utf-8"))[:int(sys.argv[1]) if len(sys.argv) > 1 else 40]:
    t = json.loads(ln); tasks.append((t["id"], t["tag"], t["prompt"], False, 300))
  for ln in list(open(os.path.join(ROOT, "data", "selfgen", "tasks_think.jsonl"), encoding="utf-8"))[:8]:
    t = json.loads(ln); tasks.append((t["id"], t["tag"], t["prompt"], True, 700))
out = open(os.path.join(D, "meta_edit.jsonl" if len(sys.argv) > 2 and sys.argv[2] == "edit" else "meta.jsonl"), "a", encoding="utf-8")
for tid, tag, prompt, think, mt in tasks:
    r0 = rows(); d = ask(prompt, think, mt); time.sleep(0.5); r1 = rows()
    m = d["choices"][0]["message"]
    out.write(json.dumps({"id": tid, "kind": tag, "think": think, "start_row": r0, "end_row": r1, "tokens": d["usage"]["completion_tokens"],
                          "finish": d["choices"][0]["finish_reason"], "reasoning": m.get("reasoning_content"), "text": m.get("content")}, ensure_ascii=False) + "\n")
    out.flush(); print(tid, r1 - r0, d["usage"]["completion_tokens"], d["choices"][0]["finish_reason"], flush=True)

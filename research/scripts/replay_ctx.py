import json, sys, urllib.request
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
msgs = json.load(open(r".\results\ctx_turn2_messages.json", encoding="utf-8"))
need = ['7','audit-immutable-jp','429','Retry-After']
for i in range(n):
    p = {"messages": msgs, "temperature": 0.0, "max_tokens": 160, "chat_template_kwargs": {"enable_thinking": False}}
    rq = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(p).encode(), {"Content-Type":"application/json"})
    r = json.load(urllib.request.urlopen(rq, timeout=900)); c = r["choices"][0]; t = c["message"]["content"]
    print(i, c["finish_reason"], r["usage"]["completion_tokens"], all(k in t for k in need), repr(t[-30:]), flush=True)

"""loop_rate.py - how often does the output degenerate into a loop, per sampling setting (research note 9-35).
A request 'loops' when its last 400 characters contain a 40-character span that also occurs >= 2 more times earlier in the output."""
import json, sys, urllib.request, time
ROOT = r"."
tasks = [json.loads(l) for l in open(ROOT + r"\data\selfgen\tasks_think.jsonl", encoding="utf-8")][:8]
tasks += [json.loads(l) for l in open(ROOT + r"\data\selfgen\tasks_distill.jsonl", encoding="utf-8")][:8]
SETTINGS = {"T0": {"temperature": 0}, "T0.6/p0.95": {"temperature": 0.6, "top_p": 0.95},
            "T0.6/p0.95+pres0.5": {"temperature": 0.6, "top_p": 0.95, "presence_penalty": 0.5},
            "T1.0/p0.95": {"temperature": 1.0, "top_p": 0.95}}
def loops(text):
    if not text or len(text) < 500: return False
    tail = text[-400:]; span = tail[-40:]
    return text[:-40].count(span) >= 2
for name, s in SETTINGS.items():
    n_loop = n_len = n = 0; toks = 0; t0 = time.time()
    for t in tasks:
        think = t["tag"].startswith("think")
        b = {"model": "x", "messages": [{"role": "user", "content": t["prompt"]}], "max_tokens": 700 if think else 400,
             "chat_template_kwargs": {"enable_thinking": think}, **s}
        d = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(b).encode(),
                       {"Content-Type": "application/json"}), timeout=900).read())
        m = d["choices"][0]["message"]; txt = (m.get("reasoning_content") or "") + (m.get("content") or "")
        n += 1; n_loop += loops(txt); n_len += d["choices"][0]["finish_reason"] == "length"; toks += d["usage"]["completion_tokens"]
    print(f"{name:22s} loops {n_loop}/{n}  hit max_tokens {n_len}/{n}  mean tokens {toks/n:.0f}  ({time.time()-t0:.0f}s)", flush=True)

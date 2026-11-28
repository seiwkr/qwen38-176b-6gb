#!/usr/bin/env python3
"""chat_breakdown.py - X1: 通常チャット（日本語の説明・質問・要約）で、窓あたりトークン数と時間内訳を取る。
サーバー(8080)に5問投げ、engine.log の 'decode timing' 行を集計して results/chat_breakdown.jsonl に追記する。"""
import json, re, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "sync_strata_lab" / "sync_xs_8080.engine.log"
OUT = ROOT / "results" / "chat_breakdown.jsonl"
PROMPTS = [
 "TCP と UDP の違いを、初心者向けに日本語で 300 字くらいで説明してください。",
 "江戸時代に鎖国政策がとられた理由を、三つの観点から説明してください。",
 "次の文章を 3 行で要約してください。『分散ストレージはデータを複数のノードに複製して保持する。ノードが故障しても他のノードから復元でき、可用性が高い。一方で、複製の整合性維持にはコストがかかり、書き込み遅延が増える。』",
 "朝に飲むコーヒーと緑茶の、体への影響の違いを教えてください。",
 "リモートワークのメリットとデメリットを、箇条書きで五つずつ挙げてください。",
]
def ask(p):
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
        data=json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":400,"temperature":0.0,
                         "chat_template_kwargs":{"enable_thinking":False}}).encode(),
        headers={"Content-Type":"application/json"})
    t=time.time()
    d=json.loads(urllib.request.urlopen(req,timeout=900).read())
    return d["usage"]["completion_tokens"], time.time()-t
PAT = re.compile(r'(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = adapt wait ([\d.]+) \+ verify ([\d.]+) \(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+) \[plan ([\d.]+) actq ([\d.]+) jobs ([\d.]+) CPU ([\d.]+)\] \+ stage ([\d.]+)\) \+ commit/emit ([\d.]+) \+ draft ([\d.]+)')
KEYS="win T tokwin ms adapt verify gpuwait host plan actq jobs cpu stage commit draft".split()
rows=[]
for p in PROMPTS:
    start = LOG.stat().st_size
    n, dt = ask(p)
    time.sleep(1.5)
    with open(LOG,"rb") as f: f.seek(start); txt=f.read().decode("utf-8","replace")
    ms=[dict(zip(KEYS,map(float,m.groups()))) for m in PAT.finditer(txt)]
    w=sum(m["win"] for m in ms) or 1
    avg={k:round(sum(m[k]*m["win"] for m in ms)/w,2) for k in KEYS[1:]}
    r={"prompt":p[:20],"tokens":n,"tok_s":round(n/dt,1),"windows":w,**avg}
    rows.append(r); print(json.dumps(r,ensure_ascii=False))
OUT.parent.mkdir(exist_ok=True)
with open(OUT,"a",encoding="utf-8") as f:
    f.write(json.dumps({"ts":time.strftime("%F %T"),"rows":rows},ensure_ascii=False)+"\n")

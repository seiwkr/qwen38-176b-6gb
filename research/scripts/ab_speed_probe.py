# one condition: warm pass (discarded), then a measured pass; prints one line
import json,sys,time,urllib.request,subprocess,re,threading
import os
LOG=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','sync_strata_lab','sync_xs_8080.engine.log')
P=['日本の四季の特徴を詳しく説明して','光合成の仕組みを高校生向けに説明して','Pythonで二分探索木のクラスを書いて','江戸時代の経済について論じて','TCPとUDPの違いを説明して','クイックソートをPythonで実装し計算量を説明して']
def ask(p):
    b=dict(model='qwen3.8-flash-next-sync-xs',messages=[{'role':'user','content':p}],max_tokens=350,reasoning_effort='none',temperature=0)
    r=urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json','Authorization':'Bearer local'})
    j=json.load(urllib.request.urlopen(r,timeout=300)); return j['usage']['completion_tokens']
for p in P: ask(p)
off=len(open(LOG,'rb').read())
d=subprocess.Popen(['nvidia-smi','dmon','-s','ut','-d','1'],stdout=subprocess.PIPE,text=True)
t=time.time(); n=sum(ask(p) for p in P); dt=time.time()-t; d.terminate()
rx=[int(l.split()[7]) for l in d.stdout.read().splitlines() if l.strip().startswith('0')]
txt=open(LOG,'rb').read()[off:].decode('utf8','replace')
w=re.findall(r'decode timing: (\d+) windows, avg T [\d.]+, ([\d.]+) tokens/window, ([\d.]+) ms/window.*?GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+).*?CPU ([\d.]+)\] \+ stage ([\d.]+).*?draft ([\d.]+).*?CPU experts ([\d.]+).*?VRAM hits ([\d.]+), PCIe ([\d.]+)',txt)
W=sum(int(x[0]) for x in w) or 1
m=[sum(int(x[0])*float(x[k]) for x in w)/W for k in range(1,11)]
lag=re.findall(r'CPU rows ([\d.]+).*?PCIe share ([\d.]+)',txt)
print(f'gen {n/dt:.1f} t/s(e2e) | decode {m[0]/m[1]*1000:.1f} t/s tok/win {m[0]:.2f} ms/win {m[1]:.1f} reach {m[2]:.1f} host {m[3]:.1f} cpu {m[4]:.1f} stage {m[5]:.1f} draft {m[6]:.1f} | per layer cpu {m[7]:.2f} vram {m[8]:.2f} pcie {m[9]:.2f} | lag cpu/pcie {lag[-1] if lag else None} | rxpci avg {sum(rx)/max(1,len(rx)):.0f} max {max(rx or [0])}')

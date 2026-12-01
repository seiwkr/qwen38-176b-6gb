import json,re,sys,time,subprocess,tempfile,os,urllib.request
out=sys.argv[1]; efforts=sys.argv[2].split(','); n=int(sys.argv[3])
P={'prime':'Pythonで素数判定をする関数 is_prime(n) を書いて',
 'prime_s':'素数判定のコードを書いて',
 'wash':'洗車したい、ガソリンスタンドまで50m何だけど車で行ったほうがいいかな、歩いていったほうがいいかな'}
T='''
for n in list(range(-3,500))+[7919,7921,104729,1000003,999999]:
    e = n>1 and all(n%i for i in range(2,int(n**.5)+1))
    assert bool(is_prime(n))==e,n
'''
def ask(p,e):
    b=dict(model='qwen3.8-flash-next-sync-xs',messages=[{'role':'user','content':p}],max_tokens=2048,reasoning_effort=e)
    r=urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json','Authorization':'Bearer local'})
    t=time.time(); j=json.load(urllib.request.urlopen(r,timeout=600)); return j,time.time()-t
def judge(k,txt):
    if k=='wash':
        t=txt[-400:]+txt[:200]
        c=bool(re.search(r'車で(行|い|向|移動)',txt)); w=bool(re.search(r'歩(いて|き|く)[^。\n]{0,20}(おすすめ|べき|良い|いい|十分|正解)',txt))
        return 'car' if c and not w else 'walk' if w and not c else 'mixed'
    bl=re.findall(r'```(?:python|py)?\n(.*?)```',txt,re.S)
    if not bl: return 'nocode'
    res='fail'
    for b in bl[:1]:
        m=re.search(r'def (\w*prime\w*)\(',b,re.I)
        if not m: continue
        src=re.sub(r'\ninput\(.*','',b)+f'\nis_prime={m[1]}\n'+T
        f=tempfile.mktemp('.py'); open(f,'w',encoding='utf8').write('import builtins\nbuiltins.input=lambda *a:"7"\n'+src)
        try:
            if subprocess.run([sys.executable,'-I',f],capture_output=True,timeout=20).returncode==0: res='PASS'
        except Exception: pass
        os.remove(f)
    return res
with open(out,'a',encoding='utf8') as F:
  for e in efforts:
    for k,p in P.items():
      for i in range(n):
        try:
            j,dt=ask(p,e); m=j['choices'][0]; txt=m['message'].get('content') or ''; u=j['usage']['completion_tokens']
            v=judge(k,txt); F.write(json.dumps(dict(e=e,k=k,v=v,fin=m['finish_reason'],tok=u,dt=dt,txt=txt,think=m['message'].get('reasoning_content') or ''),ensure_ascii=False)+'\n'); F.flush()
            print(e,k,v,m['finish_reason'],u,(txt[:60]+' ~ '+txt[-60:]).replace(chr(10),' ') if k=='wash' else '',flush=True)
        except Exception as x: print(e,k,'ERR',str(x)[:100],flush=True)

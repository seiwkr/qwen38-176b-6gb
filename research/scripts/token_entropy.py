"""Entropy and top-1 probability of the model's own generated tokens (research note 9-31; TODO D2 step 1).
How much of a reasoning / answer stream is 'free' (low entropy)?  Uses the server's OpenAI logprobs (top_logprobs=20: a lower
bound of the true entropy, the missing tail mass is added as one bucket)."""
import json, math, sys, urllib.request
PORT = 8080
PROMPTS = [
 ("math", "次の問題を、考える過程を書きながら解いてください。ある店で、定価の2割引きで売ると原価の1割5分の利益が出ます。定価で売ると原価の何割の利益ですか。"),
 ("logic", "A, B, C の3人のうち1人だけが本当のことを言っています。Aは「Bは嘘つき」、Bは「Cは嘘つき」、Cは「AもBも嘘つき」と言いました。誰が本当のことを言っていますか。順に考えて答えてください。"),
 ("code", "Pythonで、文字列のリストを受け取り、アナグラムごとにグループ化して返す関数を書き、計算量を説明してください。"),
 ("jp", "リモートワークのメリットとデメリットを、段落ごとに整理して説明してください。"),
 ("plan", "小さな研究チームが、新しい実験装置の導入を3か月で終えるための計画を、手順と注意点つきで書いてください。"),
]
def ask(text):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": text}], "max_tokens": 700,
                       "temperature": 0.5, "logprobs": True, "top_logprobs": 20}).encode()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
                               {"Content-Type": "application/json"}), timeout=600)
    return json.loads(r.read())["choices"][0]
allH = []
for name, p in PROMPTS:
    ch = ask(p)
    lp = (ch.get("logprobs") or {}).get("content") or []
    H = []; P1 = []
    for t in lp:
        ps = [math.exp(x["logprob"]) for x in t["top_logprobs"]]
        rest = max(0.0, 1 - sum(ps))
        h = -sum(q * math.log(q) for q in ps if q > 0) + (rest * math.log(1 / max(rest, 1e-9)) if rest > 1e-6 else 0)
        H.append(h); P1.append(max(ps))
    n = len(H)
    if n == 0: print(name, "no logprobs"); continue
    allH += list(zip(H, P1))
    f = lambda c: sum(1 for x in P1 if x >= c) / n
    print(f"{name:6s} n={n:4d} meanH={sum(H)/n:.3f} nats  top1>=0.9: {f(0.9):.2f}  >=0.99: {f(0.99):.2f}  top1<0.5: {1-f(0.5):.2f}")
n = len(allH)
if n:
    print(f"ALL    n={n} meanH={sum(h for h,_ in allH)/n:.3f}  top1>=0.9: {sum(1 for _,p in allH if p>=0.9)/n:.2f}  >=0.99: {sum(1 for _,p in allH if p>=0.99)/n:.2f}")
    # expected number of consecutive tokens a perfect-argmax drafter gets right (greedy acceptance) = 1/(1-mean top1)
    m = sum(p for _, p in allH) / n
    print(f"mean top1 prob = {m:.3f}  -> beta ceiling of an oracle argmax drafter (sampling) ~ {m:.3f}")

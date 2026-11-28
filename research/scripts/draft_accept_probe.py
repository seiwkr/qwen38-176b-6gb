"""Draft acceptance per draft token, from the server's own timings (draft_n, draft_n_accepted) - research note 9-32."""
import json, urllib.request, statistics as st, sys
P = [("write", "リモートワークのメリットとデメリットを、段落ごとに整理して説明してください。"),
     ("math", "(37 + 18) × 4 − 37÷2 を、途中式を示して計算してください。"),
     ("code", "Pythonで、文字列のリストを受け取り、アナグラムごとにグループ化して返す関数を書いてください。"),
     ("logic", "A, B, C の3人のうち1人だけが本当のことを言っています。Aは「Bは嘘つき」、Bは「Cは嘘つき」、Cは「AもBも嘘つき」と言いました。誰が本当のことを言っていますか。"),
     ("plan", "小さな研究チームが、新しい実験装置の導入を3か月で終えるための計画を書いてください。")]
def ask(t, temp, think):
    b = {"model": "x", "messages": [{"role": "user", "content": t}], "max_tokens": 400, "temperature": temp,
         "chat_template_kwargs": {"enable_thinking": think}}
    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(b).encode(),
                               {"Content-Type": "application/json"}), timeout=600)
    return json.loads(r.read())
for temp in (0.0, 0.5):
    tot_n = tot_a = tot_t = 0; ms = []
    for name, p in P:
        d = ask(p, temp, False); tm = d["timings"]; n = d["usage"]["completion_tokens"]
        dn, da = tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)
        tot_n += dn; tot_a += da; tot_t += n; ms.append(tm["predicted_per_second"])
        print(f"T={temp} {name:6s} tokens={n:4d} drafts={dn:4d} accepted={da:4d} rate={da/max(dn,1):.2f} tok/s={tm['predicted_per_second']:.1f}")
    print(f"T={temp} ALL drafts={tot_n} accepted={tot_a} acceptance per draft token={tot_a/max(tot_n,1):.3f}  drafts per output token={tot_n/max(tot_t,1):.2f}  mean tok/s={st.mean(ms):.1f}", flush=True)
